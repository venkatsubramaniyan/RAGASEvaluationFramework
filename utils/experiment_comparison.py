import argparse
import hashlib
import json
import logging
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import fmean

from pydantic import ValidationError

from config.experiment_comparison_schemas import ExperimentComparisonConfig
from config.schemas import DatasetConfig, EvaluationConfig, MetricName, RAGConfig
from evaluation.schemas import EvaluationSample, GoldenSample
from utils.checkpoint import atomic_json
from utils.config_loader import load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.dataset_provenance import (
    DatasetProvenance,
    provenance_identity,
    read_provenance,
)
from utils.index_manifest import IndexManifest, validate_index
from utils.logger import setup_logging
from utils.scoring_artifacts import (
    ScoringArtifacts,
    read_scoring_artifacts,
    safe_telemetry_totals,
)
from utils.validate_development_run import (
    EXPECTED_EMBEDDING_MODEL,
    EXPECTED_GENERATION_MODEL,
    validate_generation_artifacts,
)


logger = logging.getLogger(__name__)
METRICS: tuple[MetricName, ...] = (
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
)
TELEMETRY_FIELDS = (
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
    "usage_complete",
    "cost_complete",
    "rate_limiter_wait_seconds",
    "cached_input_complete",
    "reasoning_complete",
    "http_duration_seconds",
)
GOLDEN_FIELDS = set(GoldenSample.model_fields)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _config_identity(config: ExperimentComparisonConfig) -> dict:
    baseline = load_config(
        config.baseline_evaluation_config_path, EvaluationConfig
    )
    experiment = load_config(
        config.experiment_evaluation_config_path, EvaluationConfig
    )
    baseline_rag = load_config(baseline.rag_config_path, RAGConfig)
    experiment_rag = load_config(experiment.rag_config_path, RAGConfig)

    _require(
        config.expected_sample_count == 35,
        "Experiment comparisons must use all 35 development samples",
    )
    _require(
        config.expected_generation_model == EXPECTED_GENERATION_MODEL
        and config.expected_embedding_model == EXPECTED_EMBEDDING_MODEL
        and config.expected_judge_model == "gpt-4o",
        "Experiment models differ from the approved Requirement 5 models",
    )
    _require(
        baseline.dataset_config_path == experiment.dataset_config_path,
        "Baseline and experiment must use the same golden dataset configuration",
    )
    dataset_config = load_config(baseline.dataset_config_path, DatasetConfig)
    development = dataset_config.datasets.get(config.dataset_split)
    _require(
        development is not None
        and development.expected_count == config.expected_sample_count,
        "Development dataset configuration does not match the experiment scope",
    )
    _require(
        baseline.generation.split == experiment.generation.split == config.dataset_split
        and baseline.generation.sample_limit is None
        and experiment.generation.sample_limit is None
        and baseline.generation.concurrency == experiment.generation.concurrency,
        "Generation scope or concurrency differs between runs",
    )
    _require(
        baseline.generation.run_id == config.baseline_generation_run_id
        and experiment.generation.run_id == config.experiment_generation_run_id,
        "Generation run IDs do not match the comparison identity",
    )
    _require(
        baseline.generation.run_id != experiment.generation.run_id,
        "Baseline and experiment generation runs require unique IDs",
    )
    _require(
        baseline.scoring.run_id == config.baseline_scoring_run_id
        and experiment.scoring.run_id == config.experiment_scoring_run_id,
        "Scoring run IDs do not match the comparison identity",
    )
    _require(
        baseline.scoring.run_id != experiment.scoring.run_id
        and baseline.scoring.input_path
        != experiment.scoring.input_path,
        "Baseline and experiment scoring runs require separate artifacts",
    )
    _require(
        resolve_path(baseline.scoring.input_path)
        == resolve_path(baseline.generation.output_directory)
        / f"{baseline.generation.run_id}.jsonl"
        and resolve_path(experiment.scoring.input_path)
        == resolve_path(experiment.generation.output_directory)
        / f"{experiment.generation.run_id}.jsonl",
        "Scoring inputs must point to their corresponding generated datasets",
    )
    _require(
        baseline.generation.output_directory
        == experiment.generation.output_directory
        and baseline.scoring.output_directory
        == experiment.scoring.output_directory,
        "Baseline and experiment output directories must match",
    )
    baseline_scoring = baseline.scoring.model_dump(exclude={"run_id", "input_path", "resume"})
    experiment_scoring = experiment.scoring.model_dump(
        exclude={"run_id", "input_path", "resume"}
    )
    _require(
        baseline_scoring == experiment_scoring
        and baseline.scoring.metrics == list(METRICS),
        "Scoring configuration or metric set differs between runs",
    )

    baseline_rag_data = baseline_rag.model_dump(mode="json")
    experiment_rag_data = experiment_rag.model_dump(mode="json")
    if config.experiment_type == "chunking":
        _require(
            baseline_rag.chunking.chunk_size == 500
            and baseline_rag.chunking.chunk_overlap == 100
            and baseline_rag.retrieval.top_k == 3
            and experiment_rag.chunking.chunk_size == 1000
            and experiment_rag.chunking.chunk_overlap == 100
            and experiment_rag.retrieval.top_k == 3,
            "Chunking experiment must change only chunk size from 500 to 1000",
        )
        _require(
            baseline_rag.vector_store.persist_directory
            != experiment_rag.vector_store.persist_directory
            and baseline_rag.vector_store.collection_name
            != experiment_rag.vector_store.collection_name,
            "Chunking experiment requires an isolated index and collection",
        )
        for value in (baseline_rag_data, experiment_rag_data):
            value["chunking"].pop("chunk_size")
            value["vector_store"].pop("persist_directory")
            value["vector_store"].pop("collection_name")
    else:
        _require(
            baseline_rag.chunking.chunk_size == 500
            and baseline_rag.chunking.chunk_overlap == 100
            and baseline_rag.retrieval.top_k == 3
            and experiment_rag.chunking == baseline_rag.chunking
            and experiment_rag.retrieval.top_k == 5,
            "Retrieval experiment must change only Top K from 3 to 5",
        )
        _require(
            experiment_rag.vector_store == baseline_rag.vector_store,
            "Top K experiment must reuse the verified baseline index",
        )
        baseline_rag_data["retrieval"].pop("top_k")
        experiment_rag_data["retrieval"].pop("top_k")
    _require(
        baseline_rag_data == experiment_rag_data,
        "RAG configurations differ outside the approved independent variable",
    )

    baseline_prompt = resolve_path(baseline_rag.generation.prompt_path).read_text(
        encoding="utf-8"
    ).strip()
    experiment_prompt = resolve_path(experiment_rag.generation.prompt_path).read_text(
        encoding="utf-8"
    ).strip()
    _require(
        baseline_prompt == experiment_prompt,
        "Generation prompt differs between baseline and experiment",
    )

    return {
        "baseline_evaluation": baseline,
        "experiment_evaluation": experiment,
        "baseline_rag": baseline_rag,
        "experiment_rag": experiment_rag,
        "dataset_config": dataset_config,
        "prompt_sha256": hashlib.sha256(
            baseline_prompt.encode("utf-8")
        ).hexdigest(),
        "index_strategy": (
            "new_isolated_index"
            if config.experiment_type == "chunking"
            else "reuse_verified_baseline_index"
        ),
    }


def validate_experiment_configuration(
    config: ExperimentComparisonConfig,
) -> dict:
    identity = _config_identity(config)
    return {
        "experiment_id": config.experiment_id,
        "experiment_type": config.experiment_type,
        "index_strategy": identity["index_strategy"],
        "generation_run_id": identity["experiment_evaluation"].generation.run_id,
        "scoring_run_id": identity["experiment_evaluation"].scoring.run_id,
        "metrics": list(METRICS),
        "prompt_sha256": identity["prompt_sha256"],
    }


def _read_stable_samples(path: Path, schema):
    original = path.read_bytes()
    try:
        samples = load_jsonl(path, schema)
    except (OSError, ValueError, ValidationError):
        raise ValueError("A required development dataset is invalid") from None
    if path.read_bytes() != original:
        raise ValueError("A development dataset changed while being read")
    return hashlib.sha256(original).hexdigest(), samples


def _load_generated_run(
    evaluation: EvaluationConfig,
    rag_config: RAGConfig,
    source_path: Path,
    source_samples: list[GoldenSample],
    expected_count: int,
    generation_model: str,
    embedding_model: str,
) -> dict:
    index, index_sources = validate_index(rag_config, embedding_model)
    generated_path = resolve_path(evaluation.generation.output_directory) / (
        f"{evaluation.generation.run_id}.jsonl"
    )
    dataset_hash, samples = _read_stable_samples(generated_path, EvaluationSample)
    validation = validate_generation_artifacts(
        evaluation.generation.model_copy(update={"resume": False}),
        load_config(evaluation.dataset_config_path, DatasetConfig).datasets[
            evaluation.generation.split
        ],
        rag_config,
        source_path,
        generated_path,
        generation_model,
        embedding_model,
        index,
        index_sources,
    )
    _require(
        len(samples) == expected_count
        and len({sample.test_id for sample in samples}) == expected_count
        and [sample.test_id for sample in samples]
        == [sample.test_id for sample in source_samples],
        "Generated dataset does not preserve the complete ordered development set",
    )
    provenance = read_provenance(generated_path, dataset_hash, samples)
    if provenance is None:
        raise ValueError("Generated dataset provenance is missing")
    _require(
        provenance.generation_run_id == evaluation.generation.run_id
        and provenance.index.index_fingerprint == index.index_fingerprint
        and validation["dataset_sha256"] == dataset_hash
        and validation["index_fingerprint"] == index.index_fingerprint
        and validation["sample_count"] == expected_count,
        "Generated dataset provenance does not match the validated index",
    )
    return {
        "path": generated_path,
        "hash": dataset_hash,
        "samples": samples,
        "provenance": provenance,
        "index": index,
        "index_sources": index_sources,
        "validation": validation,
    }


def _load_telemetry(
    path: Path,
    events_path: Path,
    run_id: str,
    pipeline: str,
) -> dict:
    if not path.is_file():
        return {
            "artifact_status": "missing",
            "status": "unknown",
            "history_complete": None,
            "totals": None,
            "execution_duration_seconds": None,
            "sample_latency_seconds": None,
        }
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        value = None
    if not isinstance(value, dict) or (
        value.get("schema_version") != 1
        or value.get("run_id") != run_id
        or value.get("pipeline") != pipeline
    ):
        return {
            "artifact_status": "invalid",
            "status": "unknown",
            "history_complete": None,
            "totals": None,
            "execution_duration_seconds": None,
            "sample_latency_seconds": None,
        }

    totals = safe_telemetry_totals(value.get("totals"), TELEMETRY_FIELDS)
    metric_usage = _metric_telemetry_summary(value.get("metrics"))
    execution_times: dict[str, dict[str, datetime]] = {}
    sample_durations: list[float] = []
    events_valid = events_path.is_file()
    if events_valid:
        try:
            for line in events_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict) or (
                    event.get("run_id") != run_id
                    or event.get("pipeline") != pipeline
                ):
                    events_valid = False
                    break
                name = event.get("event")
                execution_id = event.get("execution_id")
                if name in {"execution_started", "execution_finished"}:
                    timestamp = event.get("timestamp")
                    if not isinstance(timestamp, str) or not isinstance(execution_id, str):
                        events_valid = False
                        break
                    try:
                        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                    except ValueError:
                        events_valid = False
                        break
                    execution_times.setdefault(execution_id, {})[
                        "start" if name == "execution_started" else "finish"
                    ] = parsed
                elif name == "sample":
                    duration = event.get("duration_seconds")
                    if (
                        isinstance(duration, (int, float))
                        and not isinstance(duration, bool)
                        and math.isfinite(duration)
                        and duration >= 0
                    ):
                        sample_durations.append(float(duration))
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            events_valid = False

    completed_durations = [
        (times["finish"] - times["start"]).total_seconds()
        for times in execution_times.values()
        if "start" in times and "finish" in times
        and times["finish"] >= times["start"]
    ]
    history_complete = value.get("history_complete")
    if history_complete is True and (
        not events_valid
        or value.get("status") == "completed" and not completed_durations
    ):
        history_complete = False
    return {
        "artifact_status": "available",
        "status": value.get("status")
        if value.get("status") in {"running", "completed", "failed", "interrupted"}
        else "unknown",
        "history_complete": history_complete
        if isinstance(history_complete, bool) else None,
        "totals": totals,
        "metric_usage": metric_usage,
        "execution_duration_seconds": (
            sum(completed_durations)
            if events_valid and completed_durations else None
        ),
        "sample_latency_seconds": _latency_summary(sample_durations),
        "events_status": "available" if events_valid else "missing_or_invalid",
    }


def _metric_telemetry_summary(value: object) -> dict[str, dict]:
    if not isinstance(value, dict):
        return {}
    summary = {}
    for metric in METRICS:
        item = value.get(metric)
        if not isinstance(item, dict):
            continue
        executions = item.get("executions")
        executions = executions if isinstance(executions, list) else []
        durations = [
            float(execution["duration_seconds"])
            for execution in executions
            if isinstance(execution, dict)
            and isinstance(execution.get("duration_seconds"), (int, float))
            and not isinstance(execution.get("duration_seconds"), bool)
            and math.isfinite(execution["duration_seconds"])
            and execution["duration_seconds"] >= 0
        ]
        summary[metric] = {
            "totals": safe_telemetry_totals(item.get("totals"), TELEMETRY_FIELDS),
            "execution_count": len(executions),
            "failed_executions": sum(
                isinstance(execution, dict) and execution.get("status") != "completed"
                for execution in executions
            ),
            "duration_seconds": (
                sum(durations) if len(durations) == len(executions) else None
            ),
        }
    return summary


def _latency_summary(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    percentile = lambda fraction: ordered[
        max(0, math.ceil(fraction * len(ordered)) - 1)
    ]
    return {
        "sample_count": len(ordered),
        "mean": fmean(ordered),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "maximum": ordered[-1],
    }


def _score_run(
    run_id: str,
    results_directory: str,
    dataset_hash: str,
    samples: list[EvaluationSample],
    provenance,
    expected_model: str,
    expected_embedding_model: str,
) -> dict:
    expected_ids = [sample.test_id for sample in samples]
    manifest_path = resolve_path(results_directory) / f"{run_id}.manifest.json"
    if not manifest_path.is_file():
        artifacts = ScoringArtifacts(
            {}, None, "missing", [], "missing", None, "missing"
        )
    else:
        artifacts = read_scoring_artifacts(run_id, results_directory)

    manifest = artifacts.manifest
    records_by_id = {}
    completed_seen = set()
    if manifest:
        _require(
            manifest.get("input_dataset_hash") == dataset_hash
            and manifest.get("sample_ids") == expected_ids
            and manifest.get("splits") == ["development"]
            and manifest.get("metrics") == list(METRICS),
            "Scoring manifest does not match the generated development dataset",
        )
        models = manifest.get("models")
        _require(
            isinstance(models, dict)
            and models.get("judge") == expected_model
            and models.get("embedding") == expected_embedding_model,
            "Scoring run used an unexpected judge or embedding model",
        )
        lineage = manifest.get("dataset_provenance")
        _require(
            isinstance(lineage, dict)
            and lineage.get("generation_run_id") == provenance.generation_run_id
            and lineage.get("index_fingerprint") == provenance.index.index_fingerprint
            and lineage.get("provenance_sha256") == provenance_identity(provenance),
            "Scoring manifest provenance does not match its generated dataset",
        )
        _require(
            manifest.get("judge_max_completion_tokens") is None,
            "GPT-4o scoring parameters differ from the Requirement 5 baseline",
        )
        for record in artifacts.records:
            sample_id = record.get("test_id")
            _require(
                isinstance(sample_id, str) and sample_id in expected_ids,
                "Scoring results contain an unexpected sample ID",
            )
            sample = samples[expected_ids.index(sample_id)]
            _require(
                all(
                    record.get(field) == getattr(sample, field)
                    for field in ("category", "scenario_type", "severity")
                ),
                "Scoring result metadata does not match the dataset",
            )
            status = record.get("status")
            _require(
                status in {"completed", "failed"},
                "Scoring results contain an unknown sample status",
            )
            if status == "completed":
                scores = record.get("scores")
                _require(
                    isinstance(scores, dict) and set(scores) == set(METRICS),
                    "Completed scoring result has missing or unexpected metrics",
                )
                _validate_scores(scores)
                _require(
                    sample_id not in completed_seen,
                    "Scoring results contain duplicate completed sample records",
                )
                completed_seen.add(sample_id)
                records_by_id[sample_id] = record
            else:
                _require(
                    record.get("scores") == {},
                    "Failed scoring record must not contain metric scores",
                )
                if sample_id not in records_by_id:
                    records_by_id[sample_id] = record

    completed_ids = {
        sample_id for sample_id, record in records_by_id.items()
        if record.get("status") == "completed"
    }
    failed_count = sum(
        record.get("status") == "failed" for record in records_by_id.values()
    )
    missing_count = len(expected_ids) - len(records_by_id)
    computed_aggregates = {
        metric: (
            fmean(record["scores"][metric] for record in records_by_id.values()
                  if record.get("status") == "completed")
            if completed_ids else None
        )
        for metric in METRICS
    }
    summary = artifacts.summary
    summary_consistent = False
    summary_status = "missing" if summary is None else "inconsistent"
    duration = None
    if isinstance(summary, dict):
        summary_status_value = summary.get("status")
        duration_value = summary.get("duration_seconds")
        duration = (
            float(duration_value)
            if isinstance(duration_value, (int, float))
            and not isinstance(duration_value, bool)
            and math.isfinite(duration_value)
            and duration_value >= 0
            else None
        )
        aggregates = summary.get("aggregate_scores")
        try:
            summary_provenance = DatasetProvenance.model_validate(
                summary.get("dataset_provenance")
            )
        except ValidationError:
            summary_provenance = None
        summary_consistent = (
            summary.get("run_id") == run_id
            and summary.get("dataset_hash") == dataset_hash
            and summary.get("total_samples") == len(expected_ids)
            and summary.get("metrics") == list(METRICS)
            and summary.get("judge_model") == expected_model
            and summary.get("evaluated_samples") == len(completed_ids)
            and summary.get("failed_samples") == failed_count
            and summary_provenance is not None
            and provenance_identity(summary_provenance)
            == provenance_identity(provenance)
            and isinstance(aggregates, dict)
            and set(aggregates) == set(METRICS)
        )
        if summary_consistent:
            for metric in METRICS:
                aggregate = aggregates[metric]
                _validate_optional_score(aggregate)
                if aggregate is None or computed_aggregates[metric] is None or not math.isclose(
                    aggregate, computed_aggregates[metric], rel_tol=1e-12, abs_tol=1e-12
                ):
                    summary_consistent = False
                    break
        if summary_consistent and summary_status_value == "completed":
            summary_status = "consistent"

    complete = (
        manifest
        and artifacts.results_status == "available"
        and summary_consistent
        and summary_status == "consistent"
        and len(completed_ids) == len(expected_ids)
        and failed_count == 0
        and missing_count == 0
    )
    telemetry_path = resolve_path(results_directory) / (
        f"{run_id}.telemetry.summary.json"
    )
    events_path = resolve_path(results_directory) / f"{run_id}.telemetry.jsonl"
    telemetry = _load_telemetry(
        telemetry_path, events_path, run_id, "evaluation_scoring"
    )
    if isinstance(summary, dict):
        telemetry["sample_latency_seconds"] = _latency_summary([
            float(record["duration_seconds"])
            for record in artifacts.records
            if isinstance(record.get("duration_seconds"), (int, float))
            and not isinstance(record.get("duration_seconds"), bool)
            and math.isfinite(record["duration_seconds"])
            and record["duration_seconds"] >= 0
        ])
    return {
        "run_id": run_id,
        "model": expected_model if manifest else None,
        "status": summary.get("status", "unknown") if summary else "unknown",
        "complete": bool(complete),
        "summary_status": summary_status,
        "results_status": artifacts.results_status,
        "completed_samples": len(completed_ids),
        "failed_samples": failed_count,
        "missing_samples": missing_count,
        "duration_seconds": duration,
        "aggregate_scores": computed_aggregates,
        "scores_by_id": {
            sample_id: record["scores"]
            for sample_id, record in records_by_id.items()
            if record.get("status") == "completed"
        },
        "telemetry": telemetry,
    }


def _validate_scores(scores: dict) -> None:
    for value in scores.values():
        _validate_optional_score(value, optional=False)


def _validate_optional_score(value, *, optional: bool = True) -> None:
    if value is None and optional:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("Scoring artifact contains an invalid metric score")


def _sample_score_change(
    sample: EvaluationSample,
    baseline_scores: dict | None,
    experiment_scores: dict | None,
) -> dict:
    metrics = {}
    for metric in METRICS:
        left = baseline_scores.get(metric) if baseline_scores else None
        right = experiment_scores.get(metric) if experiment_scores else None
        if left is None or right is None:
            delta, status = None, "not_evaluated"
        else:
            delta = right - left
            status = (
                "improved" if delta > 0
                else "regressed" if delta < 0
                else "unchanged"
            )
        metrics[metric] = {
            "baseline_score": left,
            "experiment_score": right,
            "delta": delta,
            "status": status,
        }
    improved = [metric for metric, item in metrics.items() if item["status"] == "improved"]
    regressed = [metric for metric, item in metrics.items() if item["status"] == "regressed"]
    return {
        "sample_id": sample.test_id,
        "category": sample.category,
        "scenario_type": sample.scenario_type,
        "severity": sample.severity,
        "baseline_scored": baseline_scores is not None,
        "experiment_scored": experiment_scores is not None,
        "metrics": metrics,
        "improved_metrics": improved,
        "regressed_metrics": regressed,
        "critical_improved": sample.severity.casefold() == "critical" and bool(improved),
        "critical_regressed": sample.severity.casefold() == "critical" and bool(regressed),
        "baseline_response_sha256": hashlib.sha256(
            sample.response.encode("utf-8")
        ).hexdigest(),
    }


def _compare_samples(
    baseline_samples: list[EvaluationSample],
    experiment_samples: list[EvaluationSample],
    baseline_scores: dict[str, dict],
    experiment_scores: dict[str, dict],
) -> list[dict]:
    baseline_ids = [sample.test_id for sample in baseline_samples]
    experiment_ids = [sample.test_id for sample in experiment_samples]
    _require(
        baseline_ids == experiment_ids,
        "Baseline and experiment sample IDs or ordering differ",
    )
    rows = []
    for baseline, experiment in zip(baseline_samples, experiment_samples):
        _require(
            baseline.model_dump(include=GOLDEN_FIELDS)
            == experiment.model_dump(include=GOLDEN_FIELDS),
            "A generated sample's original golden fields changed",
        )
        row = _sample_score_change(
            baseline,
            baseline_scores.get(baseline.test_id),
            experiment_scores.get(experiment.test_id),
        )
        baseline_context_counts = Counter(baseline.retrieved_contexts)
        experiment_context_counts = Counter(experiment.retrieved_contexts)
        added_contexts = list(
            (experiment_context_counts - baseline_context_counts).elements()
        )
        removed_contexts = list(
            (baseline_context_counts - experiment_context_counts).elements()
        )
        baseline_chunks = set(baseline.retrieved_chunk_ids)
        experiment_chunks = set(experiment.retrieved_chunk_ids)
        row.update({
            "response_changed": baseline.response != experiment.response,
            "baseline_response_sha256": hashlib.sha256(
                baseline.response.encode("utf-8")
            ).hexdigest(),
            "experiment_response_sha256": hashlib.sha256(
                experiment.response.encode("utf-8")
            ).hexdigest(),
            "response_length_chars_delta": (
                len(experiment.response) - len(baseline.response)
            ),
            "retrieved_contexts_changed": (
                baseline.retrieved_contexts != experiment.retrieved_contexts
            ),
            "baseline_context_count": len(baseline.retrieved_contexts),
            "experiment_context_count": len(experiment.retrieved_contexts),
            "retrieved_context_count_delta": (
                len(experiment.retrieved_contexts) - len(baseline.retrieved_contexts)
            ),
            "added_context_sha256": sorted({
                hashlib.sha256(text.encode("utf-8")).hexdigest()
                for text in added_contexts
            }),
            "removed_context_sha256": sorted({
                hashlib.sha256(text.encode("utf-8")).hexdigest()
                for text in removed_contexts
            }),
            "added_chunk_ids": sorted(experiment_chunks - baseline_chunks),
            "removed_chunk_ids": sorted(baseline_chunks - experiment_chunks),
            "evidence_assessment": "insufficient_evidence",
        })
        rows.append(row)
    return rows


def _metric_summary(rows: list[dict], *, expected_count: int) -> dict:
    result = {}
    for metric in METRICS:
        pairs = [
            row["metrics"][metric]
            for row in rows
            if row["metrics"][metric]["delta"] is not None
        ]
        result[metric] = {
            "paired_sample_count": len(pairs),
            "baseline_paired_mean": (
                fmean(item["baseline_score"] for item in pairs) if pairs else None
            ),
            "experiment_paired_mean": (
                fmean(item["experiment_score"] for item in pairs) if pairs else None
            ),
            "mean_delta": (
                fmean(item["delta"] for item in pairs)
                if len(pairs) == expected_count
                else None
            ),
            "improvements": sum(item["status"] == "improved" for item in pairs),
            "regressions": sum(item["status"] == "regressed" for item in pairs),
            "unchanged": sum(item["status"] == "unchanged" for item in pairs),
            "delta_status": (
                "comparable" if len(pairs) == expected_count
                else "incomplete_pair_coverage"
            ),
        }
    return result


def _telemetry_for_generation(dataset_path: Path, run_id: str) -> dict:
    return _load_telemetry(
        dataset_path.with_name(dataset_path.stem + ".telemetry.summary.json"),
        dataset_path.with_name(dataset_path.stem + ".telemetry.jsonl"),
        run_id,
        "dataset_generation",
    )


def _telemetry_for_ingestion(root: Path, index: IndexManifest) -> dict:
    run_id = index.ingestion_run_id
    directory = root / "logs" / "telemetry"
    return _load_telemetry(
        directory / f"ingestion-{run_id}.summary.json",
        directory / f"ingestion-{run_id}.jsonl",
        run_id,
        "ingestion",
    )


def _cost_amount(telemetry: dict) -> Decimal | None:
    totals = telemetry.get("totals")
    if not isinstance(totals, dict) or totals.get("cost_complete") is not True:
        return None
    amount = totals.get("cost_usd")
    if amount is None:
        return None
    try:
        parsed = Decimal(amount)
    except (InvalidOperation, TypeError, ValueError):
        return None
    return parsed if parsed.is_finite() and parsed >= 0 else None


def _cost_comparison(
    baseline_index_telemetry: dict,
    baseline_generation: dict,
    baseline_scoring: dict,
    experiment_index_telemetry: dict,
    experiment_generation: dict,
    experiment_scoring: dict,
    index_reused: bool,
) -> dict:
    components = {
        "baseline": {
            "index_ingestion": baseline_index_telemetry,
            "generation": baseline_generation,
            "evaluation": baseline_scoring["telemetry"],
        },
        "experiment": {
            "index_ingestion": experiment_index_telemetry,
            "generation": experiment_generation,
            "evaluation": experiment_scoring["telemetry"],
        },
    }
    costs = {}
    for label, entries in components.items():
        amounts = {name: _cost_amount(telemetry) for name, telemetry in entries.items()}
        full = (
            sum(amounts.values(), Decimal(0))
            if all(value is not None for value in amounts.values())
            else None
        )
        costs[label] = {
            name: {
                "cost_usd": str(amount) if amount is not None else None,
                "cost_complete": amount is not None,
            }
            for name, amount in amounts.items()
        }
        costs[label]["end_to_end_cost_usd"] = str(full) if full is not None else None
        costs[label]["end_to_end_cost_complete"] = full is not None

    experiment_new_index_cost = (
        Decimal(0) if index_reused
        else _cost_amount(experiment_index_telemetry)
    )
    experiment_generation_cost = _cost_amount(experiment_generation)
    experiment_evaluation_cost = _cost_amount(experiment_scoring["telemetry"])
    incremental_amounts = (
        experiment_new_index_cost,
        experiment_generation_cost,
        experiment_evaluation_cost,
    )
    incremental = (
        sum(incremental_amounts, Decimal(0))
        if all(value is not None for value in incremental_amounts)
        else None
    )
    costs["experiment"]["incremental_index_cost_usd"] = (
        str(experiment_new_index_cost)
        if experiment_new_index_cost is not None else None
    )
    costs["experiment"]["index_reused"] = index_reused
    costs["experiment"]["incremental_cost_usd"] = (
        str(incremental) if incremental is not None else None
    )
    costs["experiment"]["incremental_cost_complete"] = incremental is not None
    return costs


def _resource_comparison(
    baseline_index: dict,
    baseline_generation: dict,
    baseline_scoring: dict,
    experiment_index: dict,
    experiment_generation: dict,
    experiment_scoring: dict,
    index_reused: bool,
) -> dict:
    def components(index: dict, generation: dict, scoring: dict, reused: bool) -> dict:
        return {
            "index_ingestion": {
                **index,
                "historical_only": reused,
                "incremental_usage_excluded": reused,
            },
            "generation": generation,
            "evaluation": scoring["telemetry"],
        }

    return {
        "baseline": components(
            baseline_index, baseline_generation, baseline_scoring, False
        ),
        "experiment": components(
            experiment_index, experiment_generation, experiment_scoring, index_reused
        ),
    }


def _index_summary(index: IndexManifest, rag_config: RAGConfig) -> dict:
    return {
        "collection_name": index.collection_name,
        "collection_id": index.collection_id,
        "persist_directory": rag_config.vector_store.persist_directory,
        "index_fingerprint": index.index_fingerprint,
        "indexed_content_sha256": index.indexed_content_sha256,
        "indexed_chunk_count": index.indexed_chunk_count,
        "source_documents": [
            item.model_dump(mode="json") for item in index.source_documents
        ],
        "embedding_model": index.embedding_model,
        "embedding_dimensions": index.embedding_dimensions,
        "chunking": index.chunking.model_dump(mode="json"),
        "distance_metric": index.distance_metric,
        "ingestion_run_id": index.ingestion_run_id,
        "retrieval_top_k": rag_config.retrieval.top_k,
    }


def build_experiment_comparison(config: ExperimentComparisonConfig) -> dict:
    identity = _config_identity(config)
    baseline_evaluation = identity["baseline_evaluation"]
    experiment_evaluation = identity["experiment_evaluation"]
    baseline_rag = identity["baseline_rag"]
    experiment_rag = identity["experiment_rag"]
    dataset_config = identity["dataset_config"]
    dataset_settings = dataset_config.datasets[config.dataset_split]
    source_path = resolve_path(dataset_settings.path)
    source_hash, source_samples = _read_stable_samples(source_path, GoldenSample)
    _require(
        len(source_samples) == config.expected_sample_count
        and len({sample.test_id for sample in source_samples})
        == config.expected_sample_count
        and all(sample.split == config.dataset_split for sample in source_samples),
        "Golden dataset is not the expected complete development split",
    )

    baseline = _load_generated_run(
        baseline_evaluation,
        baseline_rag,
        source_path,
        source_samples,
        config.expected_sample_count,
        config.expected_generation_model,
        config.expected_embedding_model,
    )
    experiment = _load_generated_run(
        experiment_evaluation,
        experiment_rag,
        source_path,
        source_samples,
        config.expected_sample_count,
        config.expected_generation_model,
        config.expected_embedding_model,
    )

    baseline_index = baseline["index"]
    experiment_index = experiment["index"]
    index_reused = (
        baseline_index.index_fingerprint == experiment_index.index_fingerprint
        and baseline_index.collection_id == experiment_index.collection_id
    )
    if config.experiment_type == "retrieval":
        _require(
            index_reused,
            "Top K experiment did not reuse the verified baseline index",
        )
    else:
        _require(
            not index_reused
            and baseline_index.collection_name != experiment_index.collection_name,
            "Chunking experiment did not use an isolated index",
        )

    baseline_scoring = _score_run(
        config.baseline_scoring_run_id,
        baseline_evaluation.scoring.output_directory,
        baseline["hash"],
        baseline["samples"],
        baseline["provenance"],
        config.expected_judge_model,
        config.expected_embedding_model,
    )
    experiment_scoring = _score_run(
        config.experiment_scoring_run_id,
        experiment_evaluation.scoring.output_directory,
        experiment["hash"],
        experiment["samples"],
        experiment["provenance"],
        config.expected_judge_model,
        config.expected_embedding_model,
    )
    per_sample = _compare_samples(
        baseline["samples"],
        experiment["samples"],
        baseline_scoring["scores_by_id"],
        experiment_scoring["scores_by_id"],
    )
    aggregate = _metric_summary(per_sample, expected_count=config.expected_sample_count)
    critical_rows = [
        row for row in per_sample
        if row["severity"].casefold() == "critical"
    ]
    critical_aggregate = _metric_summary(
        critical_rows, expected_count=len(critical_rows)
    )

    root = resolve_path("")
    baseline_generation_telemetry = _telemetry_for_generation(
        baseline["path"], baseline_evaluation.generation.run_id
    )
    experiment_generation_telemetry = _telemetry_for_generation(
        experiment["path"], experiment_evaluation.generation.run_id
    )
    baseline_index_telemetry = _telemetry_for_ingestion(root, baseline_index)
    experiment_index_telemetry = _telemetry_for_ingestion(root, experiment_index)
    baseline_generation = {
        "run_id": baseline_evaluation.generation.run_id,
        "dataset_hash": baseline["hash"],
        "sample_count": len(baseline["samples"]),
        "provenance_sha256": provenance_identity(baseline["provenance"]),
        "index_fingerprint": baseline_index.index_fingerprint,
        "telemetry": baseline_generation_telemetry,
    }
    experiment_generation = {
        "run_id": experiment_evaluation.generation.run_id,
        "dataset_hash": experiment["hash"],
        "sample_count": len(experiment["samples"]),
        "provenance_sha256": provenance_identity(experiment["provenance"]),
        "index_fingerprint": experiment_index.index_fingerprint,
        "telemetry": experiment_generation_telemetry,
    }

    both_scoring_complete = (
        baseline_scoring["complete"] and experiment_scoring["complete"]
    )
    return {
        "schema_version": 1,
        "artifact_type": "experiment_comparison",
        "experiment_id": config.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "comparison_status": "complete" if both_scoring_complete else "incomplete",
        "experiment_type": config.experiment_type,
        "dataset": {
            "split": config.dataset_split,
            "sample_count": config.expected_sample_count,
            "golden_dataset_sha256": source_hash,
            "baseline_dataset_sha256": baseline["hash"],
            "experiment_dataset_sha256": experiment["hash"],
            "paired_sample_count": sum(
                row["baseline_scored"] and row["experiment_scored"]
                for row in per_sample
            ),
        },
        "metric_order": list(METRICS),
        "configuration": {
            "baseline": {
                "chunking": baseline_rag.chunking.model_dump(mode="json"),
                "retrieval_top_k": baseline_rag.retrieval.top_k,
                "generation_max_output_tokens": baseline_rag.generation.max_output_tokens,
                "generation_prompt_sha256": identity["prompt_sha256"],
            },
            "experiment": {
                "chunking": experiment_rag.chunking.model_dump(mode="json"),
                "retrieval_top_k": experiment_rag.retrieval.top_k,
                "generation_max_output_tokens": experiment_rag.generation.max_output_tokens,
                "generation_prompt_sha256": identity["prompt_sha256"],
            },
        },
        "index_strategy": (
            "reuse_verified_baseline_index" if index_reused
            else "new_isolated_index"
        ),
        "indexes": {
            "baseline": _index_summary(baseline_index, baseline_rag),
            "experiment": _index_summary(experiment_index, experiment_rag),
        },
        "runs": {
            "baseline_generation": baseline_generation,
            "experiment_generation": experiment_generation,
            "baseline_scoring": {
                key: value for key, value in baseline_scoring.items()
                if key != "scores_by_id"
            },
            "experiment_scoring": {
                key: value for key, value in experiment_scoring.items()
                if key != "scores_by_id"
            },
        },
        "aggregate_metrics": aggregate,
        "critical_scenarios": {
            "sample_count": len(critical_rows),
            "regressed_sample_ids": [
                row["sample_id"] for row in critical_rows
                if row["critical_regressed"]
            ],
            "improved_sample_ids": [
                row["sample_id"] for row in critical_rows
                if row["critical_improved"]
            ],
            "mixed_change_sample_ids": [
                row["sample_id"] for row in critical_rows
                if row["critical_improved"] and row["critical_regressed"]
            ],
            "metrics": critical_aggregate,
        },
        "per_sample": per_sample,
        "resources": _resource_comparison(
            baseline_index_telemetry,
            baseline_generation_telemetry,
            baseline_scoring,
            experiment_index_telemetry,
            experiment_generation_telemetry,
            experiment_scoring,
            index_reused,
        ),
        "costs": _cost_comparison(
            baseline_index_telemetry,
            baseline_generation_telemetry,
            baseline_scoring,
            experiment_index_telemetry,
            experiment_generation_telemetry,
            experiment_scoring,
            index_reused,
        ),
        "interpretation": {
            "automatic_quality_verdict": None,
            "evidence_assessment": "insufficient_evidence",
            "note": (
                "Score, answer-hash, and retrieved-chunk changes are signals, not "
                "proof of answer-quality improvement. Manually review the original "
                "question, reference, generated answer, and retrieved clauses. "
                "No judge or metric variability can be estimated without repeat runs."
            ),
            "review_categories": [
                "genuine_answer_quality_improvement",
                "potential_retrieval_improvement",
                "metric_or_judge_variability",
                "insufficient_evidence",
            ],
        },
    }


def write_experiment_comparison(config: ExperimentComparisonConfig) -> Path:
    result = build_experiment_comparison(config)
    output = resolve_path(config.output_path)
    if output.exists():
        raise FileExistsError("Experiment comparison output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare a development RAG experiment with the verified baseline"
    )
    parser.add_argument(
        "--config",
        default="config/experiment-comparison-r8-chunk-1000.yaml",
    )
    args = parser.parse_args(argv)
    setup_logging()
    try:
        config = load_config(args.config, ExperimentComparisonConfig)
        output = write_experiment_comparison(config)
    except (OSError, ValueError, ValidationError) as exc:
        logger.error(
            "Experiment comparison could not be completed (%s)",
            type(exc).__name__,
        )
        return 1
    logger.info("Experiment comparison written: %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
