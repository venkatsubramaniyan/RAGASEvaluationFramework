import argparse
import hashlib
import logging
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from pydantic import ValidationError

from config.comparison_schemas import JudgeComparisonConfig
from config.schemas import MetricName
from evaluation.schemas import EvaluationSample
from utils.checkpoint import atomic_json
from utils.config_loader import load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.dataset_provenance import provenance_identity, read_provenance
from utils.logger import setup_logging
from utils.scoring_artifacts import (
    ScoringArtifacts,
    read_scoring_artifacts,
    safe_telemetry_totals,
)


logger = logging.getLogger(__name__)
METRICS: tuple[MetricName, ...] = (
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
)
TOTAL_FIELDS = (
    "logical_llm_calls",
    "embedding_calls",
    "http_attempts",
    "http_retries",
    "structured_output_retries",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "reasoning_tokens",
    "known_cost_usd",
    "cost_usd",
    "cost_complete",
    "usage_complete",
    "rate_limiter_wait_seconds",
    "cached_input_complete",
    "reasoning_complete",
    "http_duration_seconds",
)


def _read_dataset(config: JudgeComparisonConfig):
    path = resolve_path(config.dataset_path)
    original = path.read_bytes()
    try:
        samples = load_jsonl(path, EvaluationSample)
    except (OSError, ValueError, ValidationError):
        raise ValueError("The captured development dataset is invalid") from None
    if path.read_bytes() != original:
        raise ValueError("The captured dataset changed while it was being read")
    dataset_hash = hashlib.sha256(original).hexdigest()
    ids = [sample.test_id for sample in samples]
    if (
        len(samples) != config.expected_sample_count
        or len(set(ids)) != len(ids)
        or any(sample.split != config.dataset_split for sample in samples)
    ):
        raise ValueError("The captured dataset does not match the development scope")
    provenance = read_provenance(path, dataset_hash, samples)
    if provenance is None or provenance.generation_run_id != config.generation_run_id:
        raise ValueError("The captured dataset lacks matching verified provenance")
    return samples, dataset_hash, provenance, provenance_identity(provenance)


def _valid_score(value, *, optional: bool = True) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Scoring artifact contains an invalid metric score")
    score = float(value)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Scoring artifact contains an invalid metric score")
    return score


def _run_summary(artifacts: ScoringArtifacts, run_id: str, expected_ids: list[str],
                 dataset_hash: str, provenance, expected_model: str) -> dict:
    manifest = artifacts.manifest
    if (
        manifest.get("input_dataset_hash") != dataset_hash
        or manifest.get("sample_ids") != expected_ids
        or manifest.get("splits") != ["development"]
        or manifest.get("metrics") != list(METRICS)
    ):
        raise ValueError("Scoring manifest does not match the captured dataset and metric set")
    models = manifest.get("models")
    if not isinstance(models, dict) or not isinstance(models.get("judge"), str):
        raise ValueError("Scoring manifest does not identify its judge model")
    judge_model = models["judge"]
    if judge_model != expected_model:
        raise ValueError("Scoring run uses an unexpected judge model")

    provenance_info = manifest.get("dataset_provenance")
    if not isinstance(provenance_info, dict) or (
        provenance_info.get("generation_run_id") != provenance.generation_run_id
        or provenance_info.get("index_fingerprint") != provenance.index.index_fingerprint
        or provenance_info.get("provenance_sha256") != provenance_identity(provenance)
    ):
        raise ValueError("Scoring run provenance does not match the captured dataset")

    summary = artifacts.summary
    if summary is not None:
        if (
            summary.get("dataset_hash") != dataset_hash
            or summary.get("total_samples") != len(expected_ids)
            or summary.get("metrics") != list(METRICS)
            or summary.get("judge_model") != judge_model
        ):
            raise ValueError("Scoring summary does not match its manifest")
        summary_provenance = summary.get("dataset_provenance")
        summary_index = (
            summary_provenance.get("index")
            if isinstance(summary_provenance, dict) else None
        )
        if (
            not isinstance(summary_index, dict)
            or summary_provenance.get("generation_run_id") != provenance.generation_run_id
            or summary_index.get("index_fingerprint") != provenance.index.index_fingerprint
        ):
            raise ValueError("Scoring summary provenance does not match the dataset")
        status_value = summary.get("status")
        status = (
            status_value if isinstance(status_value, str) and status_value in {
                "running", "completed", "failed", "cancelled", "interrupted",
            } else "unknown"
        )
        duration_value = summary.get("duration_seconds")
        duration = (
            duration_value if isinstance(duration_value, (int, float))
            and not isinstance(duration_value, bool)
            and math.isfinite(duration_value)
            and duration_value >= 0 else None
        )
    else:
        status = "unknown"
        duration = None

    known_records = {}
    completed_seen = set()
    for record in artifacts.records:
        sample_id = record.get("test_id")
        if not isinstance(sample_id, str) or sample_id not in expected_ids:
            raise ValueError("Scoring results contain an unexpected sample ID")
        status_value = record.get("status")
        if not isinstance(status_value, str) or status_value not in {"completed", "failed"}:
            raise ValueError("Scoring results contain an unknown sample status")
        if sample_id in completed_seen:
            raise ValueError("Scoring results contain a repeated completed sample")
        if status_value == "completed":
            scores = record.get("scores")
            if not isinstance(scores, dict) or set(scores) != set(METRICS):
                raise ValueError("Completed scoring result has missing or unexpected metrics")
            for value in scores.values():
                _valid_score(value, optional=False)
            completed_seen.add(sample_id)
        elif record.get("scores") != {}:
            raise ValueError("Failed scoring result contains metric scores")
        known_records[sample_id] = record

    completed_ids = {
        sample_id for sample_id, record in known_records.items()
        if record["status"] == "completed"
    }
    latest_failed_count = sum(
        record["status"] == "failed" for record in known_records.values()
    )
    aggregate_scores = {}
    summary_consistent = False
    summary_aggregates = summary.get("aggregate_scores") if summary is not None else None
    if isinstance(summary_aggregates, dict) and set(summary_aggregates) == set(METRICS):
        summary_consistent = (
            summary.get("evaluated_samples") == len(completed_ids)
            and summary.get("failed_samples") == latest_failed_count
            and isinstance(summary.get("status"), str)
            and summary.get("status") in {"completed", "failed", "interrupted"}
        )
    for metric in METRICS:
        scores = [
            _valid_score(record["scores"][metric], optional=False)
            for record in known_records.values()
            if record["status"] == "completed"
        ]
        aggregate_scores[metric] = fmean(scores) if scores else None
        if summary_consistent:
            summary_score = _valid_score(summary_aggregates[metric])
            if (
                summary_score is None and aggregate_scores[metric] is not None
                or summary_score is not None and aggregate_scores[metric] is None
                or summary_score is not None and aggregate_scores[metric] is not None
                and not math.isclose(
                    summary_score, aggregate_scores[metric],
                    rel_tol=1e-12, abs_tol=1e-12,
                )
            ):
                summary_consistent = False

    telemetry = artifacts.telemetry
    telemetry_totals = telemetry.get("totals") if isinstance(telemetry, dict) else None
    safe_totals = safe_telemetry_totals(telemetry_totals, TOTAL_FIELDS)
    metric_usage = {}
    metric_values = telemetry.get("metrics") if isinstance(telemetry, dict) else None
    for metric in METRICS:
        item = metric_values.get(metric) if isinstance(metric_values, dict) else None
        totals = item.get("totals") if isinstance(item, dict) else None
        executions = item.get("executions") if isinstance(item, dict) else None
        metric_duration = None
        if isinstance(executions, list) and executions:
            durations = [
                execution.get("duration_seconds")
                for execution in executions if isinstance(execution, dict)
            ]
            if len(durations) == len(executions) and all(
                isinstance(duration, (int, float))
                and not isinstance(duration, bool)
                and math.isfinite(duration)
                and duration >= 0
                for duration in durations
            ):
                metric_duration = sum(durations)
        executions_valid = isinstance(executions, list) and all(
            isinstance(execution, dict) for execution in executions
        )
        metric_usage[metric] = {
            "totals": safe_telemetry_totals(totals, TOTAL_FIELDS),
            "duration_seconds": metric_duration,
            "execution_count": len(executions) if executions_valid else None,
            "failed_executions": (
                sum(
                    execution.get("status") != "completed"
                    for execution in executions
                )
                if executions_valid else None
            ),
        }

    total = len(expected_ids)
    failed_count = sum(record.get("status") == "failed" for record in known_records.values())
    missing_count = total - len(known_records)
    incomplete_count = total - len(completed_ids)
    return {
        "run_id": run_id,
        "model": judge_model,
        "status": status,
        "duration_seconds": duration,
        "total_samples": total,
        "completed_samples": len(completed_ids),
        "failed_samples": failed_count,
        "missing_samples": missing_count,
        "failure_rate": failed_count / total,
        "incomplete_rate": incomplete_count / total,
        "aggregate_scores": aggregate_scores,
        "summary_status": (
            "consistent" if summary_consistent
            else artifacts.summary_status if summary is None
            else "inconsistent"
        ),
        "telemetry_status": artifacts.telemetry_status,
        "history_complete": (
            telemetry.get("history_complete")
            if isinstance(telemetry, dict)
            and isinstance(telemetry.get("history_complete"), bool) else None
        ),
        "usage_complete": (
            safe_totals.get("usage_complete") if safe_totals is not None else None
        ),
        "cost_complete": (
            safe_totals.get("cost_complete") if safe_totals is not None else None
        ),
        "totals": safe_totals,
        "metric_usage": metric_usage,
        "results_status": artifacts.results_status,
        "records": known_records,
    }


def build_judge_comparison(config: JudgeComparisonConfig) -> dict:
    if config.gpt4o_run_id == config.gpt5_run_id:
        raise ValueError("Judge comparison requires two independent scoring run IDs")
    samples, dataset_hash, provenance, provenance_hash = _read_dataset(config)
    sample_ids = [sample.test_id for sample in samples]

    gpt4o_artifacts = read_scoring_artifacts(
        config.gpt4o_run_id, config.results_directory
    )
    gpt5_artifacts = read_scoring_artifacts(
        config.gpt5_run_id, config.results_directory
    )
    gpt4o = _run_summary(
        gpt4o_artifacts, config.gpt4o_run_id, sample_ids, dataset_hash, provenance,
        config.gpt4o_model,
    )
    gpt5 = _run_summary(
        gpt5_artifacts, config.gpt5_run_id, sample_ids, dataset_hash, provenance,
        config.gpt5_model,
    )

    per_sample = []
    paired: dict[str, dict[str, list[float]]] = {metric: {"gpt4o": [], "gpt5": []}
                                                   for metric in METRICS}
    for sample in samples:
        left = gpt4o["records"].get(sample.test_id)
        right = gpt5["records"].get(sample.test_id)
        metric_differences = {}
        for metric in METRICS:
            left_score = (
                _valid_score(left.get("scores", {}).get(metric))
                if left and left.get("status") == "completed" else None
            )
            right_score = (
                _valid_score(right.get("scores", {}).get(metric))
                if right and right.get("status") == "completed" else None
            )
            if left_score is not None and right_score is not None:
                paired[metric]["gpt4o"].append(left_score)
                paired[metric]["gpt5"].append(right_score)
            metric_differences[metric] = {
                "gpt4o_score": left_score,
                "gpt5_score": right_score,
                "delta_gpt5_minus_gpt4o": (
                    right_score - left_score
                    if left_score is not None and right_score is not None else None
                ),
            }
        per_sample.append({
            "sample_id": sample.test_id,
            "category": sample.category,
            "severity": sample.severity,
            "gpt4o_status": left.get("status", "missing") if left else "missing",
            "gpt5_status": right.get("status", "missing") if right else "missing",
            "metrics": metric_differences,
        })

    aggregate_differences = {}
    for metric in METRICS:
        left_scores = paired[metric]["gpt4o"]
        right_scores = paired[metric]["gpt5"]
        paired_count = len(left_scores)
        left_mean = fmean(left_scores) if paired_count else None
        right_mean = fmean(right_scores) if paired_count else None
        complete_pair = paired_count == config.expected_sample_count
        aggregate_differences[metric] = {
            "gpt4o_run_aggregate": gpt4o["aggregate_scores"][metric],
            "gpt5_run_aggregate": gpt5["aggregate_scores"][metric],
            "paired_gpt4o_mean": left_mean,
            "paired_gpt5_mean": right_mean,
            "paired_sample_count": paired_count,
            "delta_gpt5_minus_gpt4o": (
                right_mean - left_mean if complete_pair else None
            ),
            "delta_status": "comparable" if complete_pair else "incomplete_pair_coverage",
        }

    complete = all(
        run["status"] == "completed"
        and run["summary_status"] == "consistent"
        and run["completed_samples"] == config.expected_sample_count
        and run["failed_samples"] == 0
        and run["missing_samples"] == 0
        and run["results_status"] == "available"
        for run in (gpt4o, gpt5)
    )
    gpt4o.pop("records")
    gpt5.pop("records")
    return {
        "schema_version": 1,
        "artifact_type": "judge_comparison",
        "comparison_id": f"{config.gpt4o_run_id}_vs_{config.gpt5_run_id}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "comparison_status": "complete" if complete else "incomplete",
        "dataset": {
            "path": config.dataset_path,
            "sha256": dataset_hash,
            "split": config.dataset_split,
            "sample_count": config.expected_sample_count,
            "generation_run_id": provenance.generation_run_id,
            "index_fingerprint": provenance.index.index_fingerprint,
            "provenance_sha256": provenance_hash,
        },
        "metric_order": list(METRICS),
        "metric_duration_scope": (
            "Sum of recorded per-metric execution durations; concurrent samples "
            "can make this exceed run wall-clock duration."
        ),
        "judges": {"gpt4o": gpt4o, "gpt5": gpt5},
        "aggregate_differences": aggregate_differences,
        "per_sample": per_sample,
        "interpretation": {
            "delta_definition": "GPT-5 score minus GPT-4o score for the same sample and metric.",
            "meaning": (
                "A score difference measures judge disagreement on fixed generated answers "
                "and retrieved contexts; it is not a RAG quality regression."
            ),
            "winner": None,
        },
    }


def write_judge_comparison(config: JudgeComparisonConfig) -> Path:
    result = build_judge_comparison(config)
    output = resolve_path(config.output_path)
    if output.exists():
        raise FileExistsError("Judge comparison output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare fixed-dataset judge runs")
    parser.add_argument("--config", default="config/judge-comparison-r5-development.yaml")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        config = load_config(args.config, JudgeComparisonConfig)
        output = write_judge_comparison(config)
    except (OSError, ValueError, ValidationError) as exc:
        logger.error(
            "Judge comparison could not be completed (%s)",
            type(exc).__name__,
        )
        return 1
    logger.info("Judge comparison written: %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
