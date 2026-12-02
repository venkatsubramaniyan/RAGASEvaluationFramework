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

from config.quality_gate_schemas import (
    QUALITY_METRICS,
    QualityGateConfig,
    ThresholdLevelConfig,
)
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


def _read_dataset(config: QualityGateConfig):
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
    return samples, dataset_hash, provenance


def _score(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Scoring artifact contains an invalid metric score")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("Scoring artifact contains an invalid metric score")
    return result


def _latest_records(artifacts: ScoringArtifacts, samples: list[EvaluationSample]) -> dict:
    samples_by_id = {sample.test_id: sample for sample in samples}
    latest = {}
    completed_seen = set()
    for record in artifacts.records:
        sample_id = record.get("test_id")
        if not isinstance(sample_id, str) or sample_id not in samples_by_id:
            raise ValueError("Scoring results contain an unexpected sample ID")
        sample = samples_by_id[sample_id]
        if any(record.get(field) != getattr(sample, field)
               for field in ("category", "scenario_type", "severity")):
            raise ValueError("Scoring result metadata does not match the captured dataset")
        status = record.get("status")
        if not isinstance(status, str) or status not in {"completed", "failed"}:
            raise ValueError("Scoring results contain an unknown sample status")
        if sample_id in completed_seen:
            raise ValueError("Scoring results contain a repeated completed sample")
        if status == "completed":
            scores = record.get("scores")
            if not isinstance(scores, dict) or set(scores) != set(QUALITY_METRICS):
                raise ValueError("Completed scoring result has missing or unexpected metrics")
            for value in scores.values():
                _score(value)
            completed_seen.add(sample_id)
        elif record.get("scores") != {}:
            raise ValueError("Failed scoring result contains metric scores")
        latest[sample_id] = record
    return latest


def _validate_artifacts(run_id: str, config: QualityGateConfig, samples: list,
                        dataset_hash: str, provenance) -> tuple[ScoringArtifacts, dict, bool]:
    artifacts = read_scoring_artifacts(run_id, config.results_directory)
    manifest = artifacts.manifest
    sample_ids = [sample.test_id for sample in samples]
    if (
        manifest.get("input_dataset_hash") != dataset_hash
        or manifest.get("sample_ids") != sample_ids
        or manifest.get("splits") != ["development"]
        or manifest.get("metrics") != list(QUALITY_METRICS)
    ):
        raise ValueError("Scoring manifest does not match the captured dataset and metric set")
    models = manifest.get("models")
    if not isinstance(models, dict) or not isinstance(models.get("judge"), str):
        raise ValueError("Scoring manifest does not identify its judge model")
    lineage = manifest.get("dataset_provenance")
    if not isinstance(lineage, dict) or (
        lineage.get("generation_run_id") != provenance.generation_run_id
        or lineage.get("index_fingerprint") != provenance.index.index_fingerprint
        or lineage.get("provenance_sha256") != provenance_identity(provenance)
    ):
        raise ValueError("Scoring run provenance does not match the captured dataset")
    summary = artifacts.summary
    if summary is not None:
        summary_provenance = summary.get("dataset_provenance")
        summary_index = (
            summary_provenance.get("index")
            if isinstance(summary_provenance, dict) else None
        )
        if (
            summary.get("dataset_hash") != dataset_hash
            or summary.get("total_samples") != len(samples)
            or summary.get("metrics") != list(QUALITY_METRICS)
            or summary.get("judge_model") != models["judge"]
            or not isinstance(summary_index, dict)
            or summary_provenance.get("generation_run_id") != provenance.generation_run_id
            or summary_index.get("index_fingerprint") != provenance.index.index_fingerprint
        ):
            raise ValueError("Scoring summary does not match the captured dataset")
    records = _latest_records(artifacts, samples)
    completed = [
        record for record in records.values() if record.get("status") == "completed"
    ]
    failed = [
        record for record in records.values() if record.get("status") == "failed"
    ]
    summary_consistent = bool(
        summary is not None
        and summary.get("status") == "completed"
        and summary.get("evaluated_samples") == len(completed) == len(samples)
        and summary.get("failed_samples") == len(failed) == 0
        and artifacts.results_status == "available"
    )
    if summary_consistent:
        expected_aggregates = summary.get("aggregate_scores")
        summary_consistent = (
            isinstance(expected_aggregates, dict)
            and set(expected_aggregates) == set(QUALITY_METRICS)
        )
        if summary_consistent:
            for metric in QUALITY_METRICS:
                aggregate = _score(expected_aggregates[metric])
                actual = fmean(record["scores"][metric] for record in completed)
                if aggregate is None or not math.isclose(
                    aggregate, actual, rel_tol=1e-12, abs_tol=1e-12
                ):
                    summary_consistent = False
                    break
    return artifacts, records, summary_consistent


def _metric_results(scores: dict, level: ThresholdLevelConfig) -> dict:
    outcomes = {}
    for metric in QUALITY_METRICS:
        score = scores.get(metric)
        threshold = level.minimum_scores[metric]
        outcomes[metric] = {
            "score": score,
            "minimum_score": threshold,
            "status": (
                "not_evaluated" if score is None
                else "pass" if score >= threshold
                else "fail"
            ),
            "rationale": level.rationales[metric],
        }
    return outcomes


def _overall_status(metrics: dict) -> str:
    statuses = [item["status"] for item in metrics.values()]
    if "fail" in statuses:
        return "fail"
    if "not_evaluated" in statuses:
        return "incomplete"
    return "pass"


def _category_breakdown(samples: list[dict], status_field: str) -> dict:
    grouped = {}
    for sample in samples:
        category = sample["category"]
        counts = grouped.setdefault(
            category, {"sample_count": 0, "passed_samples": 0,
                       "failed_samples": 0, "incomplete_samples": 0}
        )
        counts["sample_count"] += 1
        status = sample[status_field]
        if status == "pass":
            counts["passed_samples"] += 1
        elif status == "fail":
            counts["failed_samples"] += 1
        else:
            counts["incomplete_samples"] += 1
    return grouped


def _sample_result(sample: EvaluationSample, record: dict | None,
                   config: QualityGateConfig) -> dict:
    scores = (
        record.get("scores", {})
        if record is not None and record.get("status") == "completed"
        else {}
    )
    normalized_scores = {metric: _score(scores.get(metric)) for metric in QUALITY_METRICS}
    sample_metrics = _metric_results(normalized_scores, config.sample)
    critical_metrics = _metric_results(normalized_scores, config.critical)
    business_checks = {
        check: {
            "metric": metric,
            "score": normalized_scores[metric],
            "minimum_score": config.critical.minimum_scores[metric],
            "status": (
                "not_evaluated" if normalized_scores[metric] is None
                else "pass" if normalized_scores[metric] >= config.critical.minimum_scores[metric]
                else "fail"
            ),
        }
        for check, metric in config.critical.business_checks.items()
    }
    return {
        "sample_id": sample.test_id,
        "category": sample.category,
        "scenario_type": sample.scenario_type,
        "severity": sample.severity,
        "evaluation_status": record.get("status", "missing") if record else "missing",
        "sample_gate_status": _overall_status(sample_metrics),
        "sample_metrics": sample_metrics,
        "critical_gate_status": _overall_status(critical_metrics),
        "critical_metrics": critical_metrics,
        "business_checks": business_checks,
    }


def _telemetry_completeness(artifacts: ScoringArtifacts) -> dict:
    telemetry = artifacts.telemetry
    totals = telemetry.get("totals") if isinstance(telemetry, dict) else None
    fields = (
        "logical_llm_calls", "embedding_calls", "http_attempts", "http_retries",
        "input_tokens", "output_tokens", "total_tokens", "known_cost_usd",
        "cost_usd", "usage_complete", "cost_complete",
    )
    safe_totals = safe_telemetry_totals(totals, fields)
    return {
        "artifact_status": artifacts.telemetry_status,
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
    }


def _safe_model_name(value) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._/-]{1,100}", value):
        return None
    normalized = value.casefold()
    if normalized.startswith(("sk-", "sk_", "key-", "api-key-", "api_key-", "bearer-")):
        return None
    if any(term in normalized for term in ("secret", "credential", "password", "key-")):
        return None
    return value


def build_quality_gate_result(config: QualityGateConfig, run_id: str) -> dict:
    samples, dataset_hash, provenance = _read_dataset(config)
    artifacts, records, summary_consistent = _validate_artifacts(
        run_id, config, samples, dataset_hash, provenance
    )
    scoring_complete = (
        summary_consistent
        and artifacts.results_status == "available"
        and len(records) == len(samples)
        and all(record.get("status") == "completed" for record in records.values())
    )
    sample_results = [
        _sample_result(sample, records.get(sample.test_id), config)
        for sample in samples
    ]

    sample_statuses = [item["sample_gate_status"] for item in sample_results]
    sample_level = {
        "status": (
            "fail" if "fail" in sample_statuses
            else "incomplete" if any(status != "pass" for status in sample_statuses)
            else "pass"
        ),
        "sample_count": len(sample_results),
        "passed_samples": sample_statuses.count("pass"),
        "failed_samples": sample_statuses.count("fail"),
        "incomplete_samples": sample_statuses.count("incomplete"),
        "by_category": _category_breakdown(sample_results, "sample_gate_status"),
        "samples": sample_results,
    }

    aggregate_metrics = {}
    for metric in QUALITY_METRICS:
        observed = [
            item["sample_metrics"][metric]["score"]
            for item in sample_results
            if item["sample_metrics"][metric]["score"] is not None
        ]
        complete = scoring_complete and len(observed) == len(samples) and all(
            item["evaluation_status"] == "completed" for item in sample_results
        )
        score = fmean(observed) if complete else None
        aggregate_metrics[metric] = _metric_results(
            {metric: score}, config.aggregate
        )[metric]
        aggregate_metrics[metric]["observed_sample_count"] = len(observed)

    aggregate_statuses = [item["status"] for item in aggregate_metrics.values()]
    aggregate_level_status = (
        "fail" if "fail" in aggregate_statuses
        else "incomplete" if not scoring_complete or any(
            status == "not_evaluated" for status in aggregate_statuses
        )
        else "pass"
    )
    aggregate_level = {
        "status": aggregate_level_status,
        "sample_count": len(samples),
        "metrics": aggregate_metrics,
    }

    critical_samples = [
        item for item in sample_results
        if item["severity"].casefold() in {
            value.casefold() for value in config.critical.severity_values
        }
    ]
    critical_statuses = [item["critical_gate_status"] for item in critical_samples]
    critical_level = {
        "status": (
            "incomplete" if not critical_samples
            else "fail" if "fail" in critical_statuses
            else "incomplete" if any(status != "pass" for status in critical_statuses)
            else "pass"
        ),
        "sample_count": len(critical_samples),
        "passed_samples": critical_statuses.count("pass"),
        "failed_samples": critical_statuses.count("fail"),
        "incomplete_samples": critical_statuses.count("incomplete"),
        "severity_values": config.critical.severity_values,
        "by_category": _category_breakdown(
            critical_samples, "critical_gate_status"
        ),
        "business_checks": config.critical.business_checks,
        "samples": critical_samples,
    }

    levels = (sample_level, aggregate_level, critical_level)
    if any(level["status"] == "fail" for level in levels):
        overall_status = "fail"
    elif any(level["status"] != "pass" for level in levels):
        overall_status = "incomplete"
    elif not scoring_complete:
        overall_status = "incomplete"
    else:
        overall_status = "pass"

    summary = artifacts.summary or {}
    models = artifacts.manifest.get("models")
    summary_status = summary.get("status")
    if not isinstance(summary_status, str) or summary_status not in {
        "running", "completed", "failed", "cancelled", "interrupted",
    }:
        summary_status = "unknown"
    completed_samples = summary.get("evaluated_samples")
    if not isinstance(completed_samples, int) or isinstance(completed_samples, bool) or completed_samples < 0:
        completed_samples = None
    failed_samples = summary.get("failed_samples")
    if not isinstance(failed_samples, int) or isinstance(failed_samples, bool) or failed_samples < 0:
        failed_samples = None
    duration = summary.get("duration_seconds")
    if (
        not isinstance(duration, (int, float))
        or isinstance(duration, bool)
        or not math.isfinite(duration)
        or duration < 0
    ):
        duration = None
    return {
        "schema_version": 1,
        "artifact_type": "quality_gate_result",
        "proposal_id": config.proposal_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "metric_order": list(QUALITY_METRICS),
        "dataset": {
            "sha256": dataset_hash,
            "split": config.dataset_split,
            "sample_count": len(samples),
            "generation_run_id": provenance.generation_run_id,
            "index_fingerprint": provenance.index.index_fingerprint,
            "provenance_sha256": provenance_identity(provenance),
        },
        "run": {
            "run_id": run_id,
            "model": _safe_model_name(models.get("judge")) if isinstance(models, dict) else None,
            "status": summary_status,
            "completed_samples": completed_samples,
            "failed_samples": failed_samples,
            "duration_seconds": duration,
            "results_status": artifacts.results_status,
            "summary_status": (
                "consistent" if summary_consistent
                else artifacts.summary_status if summary is None
                else "inconsistent"
            ),
            "validation_status": "complete" if scoring_complete else "incomplete",
        },
        "thresholds": {
            "status": config.status,
            "approval": config.approval.model_dump(mode="json"),
            "enforcement_enabled": config.enforcement_enabled,
            "sample": config.sample.model_dump(mode="json"),
            "aggregate": config.aggregate.model_dump(mode="json"),
            "critical": config.critical.model_dump(mode="json"),
        },
        "levels": {
            "sample": sample_level,
            "aggregate": aggregate_level,
            "critical": critical_level,
        },
        "telemetry_completeness": _telemetry_completeness(artifacts),
        "enforcement": {
            "enabled": config.enforcement_enabled,
            "approved": config.approval.approved,
            "status": (
                overall_status if config.enforcement_enabled else "not_enforced"
            ),
            "would_pass": (
                overall_status == "pass" if overall_status != "incomplete" else None
            ),
        },
    }


def write_quality_gate_result(config: QualityGateConfig, run_id: str) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Invalid scoring run ID")
    result = build_quality_gate_result(config, run_id)
    output_directory = resolve_path(config.output_directory)
    output = output_directory / f"{run_id}_{config.proposal_id}.json"
    if output.exists():
        raise FileExistsError("Quality gate result already exists")
    output_directory.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate configured quality gates")
    parser.add_argument("--config", default="config/quality-gates-r5-development.yaml")
    parser.add_argument("--run-id", required=True, help="Scoring run to evaluate")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        config = load_config(args.config, QualityGateConfig)
        output = write_quality_gate_result(config, args.run_id)
    except (OSError, ValueError, ValidationError) as exc:
        logger.error(
            "Quality gate evaluation could not be completed (%s)",
            type(exc).__name__,
        )
        return 1
    logger.info("Quality gate result written: %s", output)
    if config.enforcement_enabled and result_status(output) != "pass":
        return 1
    return 0


def result_status(path: Path) -> str:
    import json

    result = json.loads(path.read_text(encoding="utf-8"))
    return result["overall_status"]


if __name__ == "__main__":
    sys.exit(main())
