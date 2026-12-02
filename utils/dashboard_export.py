"""Export local RAG evaluation artifacts into a versioned dashboard snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)
SCHEMA_VERSION = 1
TELEMETRY_FIELDS = {
    "event_id", "event", "timestamp", "pipeline", "run_id", "execution_id",
    "sample_id", "sample_attempt_id", "metric", "status", "resumed", "score",
    "component", "operation", "endpoint", "model", "logical_call_id",
    "sdk_request_id", "sdk_retry_index", "http_attempt_id", "status_code",
    "failure", "duration_seconds", "rate_limiter_wait_seconds",
    "provider_request_id", "usage", "cost", "pricing_id",
}
ALLOWED_METRICS = {
    "context_precision", "context_recall", "faithfulness",
    "answer_relevancy", "answer_correctness",
}
SAFE_FAILURES = {
    "authentication", "rate_limit", "server_error", "http_error", "cancelled",
    "timeout", "network_error", "request_error",
}
QUALITY_METRIC_ORDER = [
    "context_precision", "context_recall", "faithfulness",
    "answer_relevancy", "answer_correctness",
]
TOTAL_FIELDS = {
    "logical_llm_calls", "embedding_calls", "http_attempts", "http_retries",
    "structured_output_retries", "input_tokens", "output_tokens", "total_tokens",
    "cached_input_tokens", "reasoning_tokens", "usage_complete",
    "cached_input_complete", "reasoning_complete", "known_cost_usd", "cost_usd",
    "cost_complete", "http_duration_seconds", "rate_limiter_wait_seconds",
}
EXPECTED_TELEMETRY_KEYS = {
    "schema_version", "pipeline", "run_id", "status", "history_complete",
    "totals", "models", "samples", "metrics", "components", "executions",
    "logical_calls", "http_attempts",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_hash(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return _sha256(encoded)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return "<outside-project>"


def _diagnostic(
    diagnostics: list[dict[str, str]], root: Path, path: Path, code: str, message: str
) -> None:
    diagnostics.append({
        "severity": "warning",
        "code": code,
        "path": _relative(path, root),
        "message": message,
    })


def _read_json(
    path: Path, root: Path, diagnostics: list[dict[str, str]]
) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _diagnostic(diagnostics, root, path, "missing_artifact", "Artifact is unavailable.")
        return None
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        _diagnostic(diagnostics, root, path, "malformed_json", "Artifact is not valid JSON.")
        return None
    if not isinstance(value, dict):
        _diagnostic(diagnostics, root, path, "incompatible_artifact", "Expected a JSON object.")
        return None
    return value


def _read_jsonl(
    path: Path, root: Path, diagnostics: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], bool]:
    try:
        lines = path.read_bytes().splitlines()
    except OSError:
        _diagnostic(diagnostics, root, path, "unreadable_artifact", "Artifact could not be read.")
        return [], False
    rows: list[dict[str, Any]] = []
    complete = True
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeError, ValueError):
            complete = False
            _diagnostic(
                diagnostics, root, path, "malformed_jsonl",
                f"Malformed JSONL record at line {line_number}; valid records were retained.",
            )
            continue
        if not isinstance(row, dict):
            complete = False
            _diagnostic(
                diagnostics, root, path, "incompatible_jsonl",
                f"Expected an object at line {line_number}.",
            )
            continue
        rows.append(row)
    return rows, complete


def _safe_telemetry_event(event: dict[str, Any]) -> dict[str, Any]:
    safe = {key: value for key, value in event.items() if key in TELEMETRY_FIELDS}
    if not isinstance(safe.get("event"), str) or safe.get("event") not in {
        "execution_started", "execution_finished", "history_incomplete", "sample", "metric",
        "http_attempt", "logical_call_started", "logical_call_finished",
    }:
        safe["event"] = "unknown"
    for key in (
        "event_id", "run_id", "execution_id", "sample_id", "sample_attempt_id",
        "metric", "component", "operation", "endpoint", "model",
        "logical_call_id", "sdk_request_id", "http_attempt_id",
    ):
        value = safe.get(key)
        if value is not None:
            safe[key] = _safe_identifier(value)
    if not isinstance(safe.get("status"), str) or safe.get("status") not in {
        "running", "completed", "failed", "cancelled", "interrupted", "unfinished", "unknown",
    }:
        safe["status"] = None
    if not isinstance(safe.get("endpoint"), str) or safe.get("endpoint") not in {
        "/embeddings", "/responses", "/chat/completions",
    }:
        safe["endpoint"] = None
    timestamp = safe.get("timestamp")
    if timestamp is not None:
        try:
            datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except (AttributeError, TypeError, ValueError):
            safe["timestamp"] = None
    for key in ("duration_seconds", "rate_limiter_wait_seconds"):
        value = safe.get(key)
        if value is not None and (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            safe[key] = None
    for key in ("sdk_retry_index", "status_code"):
        value = safe.get(key)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 0
        ):
            safe[key] = None
    if "resumed" in safe and not isinstance(safe["resumed"], bool):
        safe["resumed"] = None
    pricing_id = safe.get("pricing_id")
    if pricing_id is not None and (
        not isinstance(pricing_id, str) or not re.fullmatch(r"[a-f0-9]{64}", pricing_id)
    ):
        safe["pricing_id"] = None
    usage = safe.get("usage")
    if isinstance(usage, dict):
        safe["usage"] = {
            key: value for key, value in usage.items()
            if key in {
                "input_tokens", "output_tokens", "total_tokens",
                "cached_input_tokens", "reasoning_tokens",
            } and (value is None or (
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
            ))
        }
    elif usage is not None:
        safe["usage"] = None
    cost = safe.get("cost")
    if cost is not None:
        try:
            parsed_cost = Decimal(cost)
            if not parsed_cost.is_finite() or parsed_cost < 0:
                safe["cost"] = None
        except (InvalidOperation, TypeError):
            safe["cost"] = None
    score = safe.get("score")
    if score is not None and (
        not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score)
    ):
        safe["score"] = None
    if not isinstance(safe.get("failure"), str) or safe.get("failure") not in SAFE_FAILURES:
        safe["failure"] = None
    request_id = safe.get("provider_request_id")
    if not isinstance(request_id, str) or not re.fullmatch(r"req_[a-f0-9]{32}", request_id):
        safe["provider_request_id"] = None
    return safe


def _safe_totals(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    safe: dict[str, Any] = {}
    for key, item in value.items():
        if key not in TOTAL_FIELDS:
            continue
        if key in {"usage_complete", "cached_input_complete", "reasoning_complete", "cost_complete"}:
            if isinstance(item, bool):
                safe[key] = item
        elif key in {"known_cost_usd", "cost_usd"}:
            if item is None:
                safe[key] = None
            else:
                try:
                    amount = Decimal(item)
                    if amount.is_finite() and amount >= 0:
                        safe[key] = str(amount)
                except (InvalidOperation, TypeError, ValueError):
                    safe[key] = None
        elif key in {"http_duration_seconds", "rate_limiter_wait_seconds"}:
            if item is None or (
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(item)
                and item >= 0
            ):
                safe[key] = item
        elif item is None or (isinstance(item, int) and not isinstance(item, bool) and item >= 0):
            safe[key] = item
    return safe


def _safe_identifier(value: Any) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._:/-]{1,160}", value):
        return None
    normalized = value.casefold()
    if normalized.startswith(("sk-", "sk_", "key-", "api-key-", "api_key-", "bearer-")):
        return None
    if any(secret_word in normalized for secret_word in ("password", "credential", "secret")):
        return None
    return value


def _safe_index(index: dict[str, Any]) -> dict[str, Any]:
    chunking = index.get("chunking")
    safe_chunking = {
        key: chunking.get(key) for key in ("chunk_size", "chunk_overlap", "encoding")
    } if isinstance(chunking, dict) else None
    documents = index.get("source_documents")
    safe_documents = [
        {
            "name": item.get("name", "").replace("\\", "/").rsplit("/", 1)[-1],
            "sha256": item.get("sha256"),
        }
        for item in documents
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ] if isinstance(documents, list) else []
    return {
        key: index.get(key) for key in (
            "schema_version", "collection_name", "collection_id", "embedding_model",
            "embedding_dimensions", "distance_metric", "indexed_chunk_count",
            "indexed_content_sha256", "index_fingerprint", "created_at",
            "ingestion_run_id",
        )
    } | {"source_documents": safe_documents, "chunking": safe_chunking}


def _safe_provenance(value: dict[str, Any]) -> dict[str, Any]:
    retrieved = value.get("retrieved_chunks", {})
    return {
        "schema_version": value.get("schema_version"),
        "dataset_sha256": value.get("dataset_sha256"),
        "generation_run_id": value.get("generation_run_id"),
        "index": _safe_index(value["index"]),
        "retrieved_chunks": {
            chunk_id: {
                "document": source.get("document", "").replace("\\", "/").rsplit("/", 1)[-1],
                "page_number": source.get("page_number"),
            }
            for chunk_id, source in retrieved.items()
            if isinstance(chunk_id, str) and isinstance(source, dict)
            and isinstance(source.get("document"), str)
            and isinstance(source.get("page_number"), int)
            and not isinstance(source.get("page_number"), bool)
            and source["page_number"] > 0
        },
    }


def _safe_manifest(value: dict[str, Any]) -> dict[str, Any]:
    pipeline = value.get("pipeline")
    common = {
        key: value.get(key) for key in (
            "schema_version", "run_id", "pipeline", "input_dataset_hash",
            "sample_ids", "splits", "split", "metrics",
        ) if key in value
    }
    if pipeline == "dataset_generation":
        models = value.get("models")
        rag = value.get("rag")
        if isinstance(models, dict):
            common["models"] = {
                key: models.get(key) for key in ("embedding", "generation") if key in models
            }
        if isinstance(rag, dict):
            chunking = rag.get("chunking")
            retrieval = rag.get("retrieval")
            vector = rag.get("vector_collection")
            common["rag"] = {
                "chunking": {
                    key: chunking.get(key)
                    for key in ("chunk_size", "chunk_overlap", "encoding")
                } if isinstance(chunking, dict) else None,
                "retrieval": {
                    "top_k": retrieval.get("top_k"),
                } if isinstance(retrieval, dict) else None,
                "vector_collection": {
                    key: vector.get(key)
                    for key in ("collection_name", "distance_metric", "index_fingerprint")
                } if isinstance(vector, dict) else None,
            }
    elif pipeline == "evaluation_scoring":
        models = value.get("models")
        if isinstance(models, dict):
            common["models"] = {
                key: models.get(key) for key in ("judge", "embedding") if key in models
            }
        provenance = value.get("dataset_provenance")
        if isinstance(provenance, dict):
            common["dataset_provenance"] = {
                key: provenance.get(key)
                for key in ("generation_run_id", "index_fingerprint", "provenance_sha256")
            }
    return common


def _safe_telemetry_summary(value: dict[str, Any]) -> dict[str, Any]:
    safe = {
        key: value.get(key) for key in (
            "schema_version", "pipeline", "run_id", "execution_id", "status",
            "currency", "pricing_id", "history_complete",
        )
    }
    if not isinstance(safe.get("pipeline"), str) or safe.get("pipeline") not in {
        "ingestion", "dataset_generation", "evaluation_scoring",
    }:
        safe["pipeline"] = None
    for key in ("run_id", "execution_id"):
        safe[key] = _safe_identifier(safe.get(key))
    if not isinstance(safe.get("status"), str) or safe.get("status") not in {
        "running", "completed", "failed", "cancelled", "interrupted", "unknown",
    }:
        safe["status"] = None
    if safe.get("currency") != "USD":
        safe["currency"] = None
    if not isinstance(safe.get("history_complete"), bool):
        safe["history_complete"] = False
    safe["totals"] = _safe_totals(value.get("totals"))
    if safe.get("pricing_id") is not None and not re.fullmatch(
        r"[a-f0-9]{64}", str(safe["pricing_id"])
    ):
        safe["pricing_id"] = None
    for key in ("models", "components"):
        group = value.get(key)
        safe[key] = {}
        if isinstance(group, dict):
            for name, totals in group.items():
                safe_name = _safe_identifier(name)
                if key == "models" and safe_name is not None:
                    safe_name = (
                        safe_name if not safe_name.casefold().startswith(
                            ("sk-", "sk_", "key-", "api-key-", "api_key-", "bearer-")
                        ) else None
                    )
                if safe_name is not None:
                    safe[key][safe_name] = _safe_totals(totals)
    metrics = value.get("metrics")
    safe["metrics"] = {}
    if isinstance(metrics, dict):
        for name, item in metrics.items():
            if name not in ALLOWED_METRICS or not isinstance(item, dict):
                continue
            executions = item.get("executions", [])
            executions = executions if isinstance(executions, list) else []
            safe["metrics"][name] = {
                "totals": _safe_totals(item.get("totals")),
                "executions": [
                    _safe_telemetry_event(row) | {"totals": _safe_totals(row.get("totals"))}
                    for row in executions if isinstance(row, dict)
                ],
            }
    samples = value.get("samples")
    safe["samples"] = {}
    if isinstance(samples, dict):
        for sample_id, item in samples.items():
            safe_sample_id = _safe_identifier(sample_id)
            if safe_sample_id is None or not isinstance(item, dict):
                continue
            executions = item.get("executions", [])
            executions = executions if isinstance(executions, list) else []
            sample_metrics = item.get("metrics")
            sample_metrics = sample_metrics if isinstance(sample_metrics, dict) else {}
            sample_components = item.get("components")
            sample_components = sample_components if isinstance(sample_components, dict) else {}
            safe_sample: dict[str, Any] = {
                "totals": _safe_totals(item.get("totals")),
                "executions": [
                    _safe_telemetry_event(row) | {"totals": _safe_totals(row.get("totals"))}
                    for row in executions if isinstance(row, dict)
                ],
                "metrics": {},
                "components": {},
            }
            for metric, metric_item in sample_metrics.items():
                if metric in ALLOWED_METRICS and isinstance(metric_item, dict):
                    metric_executions = metric_item.get("executions", [])
                    metric_executions = metric_executions if isinstance(metric_executions, list) else []
                    safe_sample["metrics"][metric] = {
                        "totals": _safe_totals(metric_item.get("totals")),
                        "executions": [
                            _safe_telemetry_event(row)
                            for row in metric_executions if isinstance(row, dict)
                        ],
                    }
            for component, totals in sample_components.items():
                safe_component = _safe_identifier(component)
                if safe_component is not None:
                    safe_sample["components"][safe_component] = _safe_totals(totals)
            safe["samples"][safe_sample_id] = safe_sample
    executions = value.get("executions")
    safe["executions"] = {}
    if isinstance(executions, dict):
        for execution_id, item in executions.items():
            safe_execution_id = _safe_identifier(execution_id)
            if safe_execution_id is not None and isinstance(item, dict):
                resumed = item.get("resumed")
                status = item.get("status")
                safe["executions"][safe_execution_id] = {
                    "started_at": item.get("started_at") if isinstance(item.get("started_at"), str) else None,
                    "resumed": resumed if isinstance(resumed, bool) else None,
                    "status": status if isinstance(status, str) and status in {
                        "running", "completed", "failed", "cancelled", "interrupted", "unfinished", "unknown",
                    } else None,
                    "totals": _safe_totals(item.get("totals")),
                }
    calls = value.get("logical_calls")
    safe["logical_calls"] = {
        safe_call_id: [
            safe_attempt_id for item in attempt_ids
            if (safe_attempt_id := _safe_identifier(item)) is not None
        ]
        for call_id, attempt_ids in calls.items()
        if (safe_call_id := _safe_identifier(call_id)) is not None and isinstance(attempt_ids, list)
    } if isinstance(calls, dict) else {}
    attempts = value.get("http_attempts", [])
    safe["http_attempts"] = [
        _safe_telemetry_event(item)
        for item in attempts if isinstance(item, dict)
    ] if isinstance(attempts, list) else []
    return safe


def _safe_score_summary(value: dict[str, Any]) -> dict[str, Any]:
    safe = {
        key: value.get(key) for key in (
            "run_id", "status", "judge_model", "embedding_model", "dataset_hash",
            "total_samples", "evaluated_samples", "failed_samples", "failed_test_ids",
            "metrics", "aggregate_scores", "aggregate_scope", "duration_seconds",
        ) if key in value
    }
    concurrency = value.get("concurrency")
    if isinstance(concurrency, dict):
        safe["concurrency"] = {
            key: concurrency.get(key) for key in (
                "sample_concurrency", "metric_concurrency", "max_concurrent_metric_tasks",
            ) if key in concurrency
        }
    safe["run_id"] = _safe_identifier(value.get("run_id"))
    status = value.get("status")
    safe["status"] = status if isinstance(status, str) and status in {
        "running", "completed", "failed", "cancelled", "interrupted", "unknown",
    } else None
    for key in ("judge_model", "embedding_model", "aggregate_scope"):
        if key in safe:
            safe[key] = _safe_identifier(safe[key])
    dataset_hash = value.get("dataset_hash")
    safe["dataset_hash"] = (
        dataset_hash if isinstance(dataset_hash, str) and re.fullmatch(r"[a-f0-9]{64}", dataset_hash)
        else None
    )
    safe["failed_test_ids"] = [
        sample_id for item in value.get("failed_test_ids", [])
        if (sample_id := _safe_identifier(item)) is not None
    ] if isinstance(value.get("failed_test_ids"), list) else []
    safe["metrics"] = [
        metric for item in value.get("metrics", [])
        if isinstance(item, str) and (metric := item) in ALLOWED_METRICS
    ] if isinstance(value.get("metrics"), list) else []
    for key in ("total_samples", "evaluated_samples", "failed_samples"):
        count = value.get(key)
        safe[key] = count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else None
    duration = value.get("duration_seconds")
    safe["duration_seconds"] = duration if (
        isinstance(duration, (int, float))
        and not isinstance(duration, bool)
        and math.isfinite(duration)
        and duration >= 0
    ) else None
    scores = value.get("aggregate_scores")
    if isinstance(scores, dict):
        safe["aggregate_scores"] = _safe_scores(scores)
    return safe


def _safe_scores(value: Any) -> dict[str, float | None]:
    if not isinstance(value, dict):
        return {}
    return {
        metric: score if (
            score is None or (
                isinstance(score, (int, float))
                and not isinstance(score, bool)
                and math.isfinite(score)
            )
        ) else None
        for metric, score in value.items()
        if metric in ALLOWED_METRICS
    }


def _safe_quality_label(value: Any) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9 ._:/-]{1,120}", value):
        return None
    normalized = value.casefold()
    if normalized.startswith(("sk-", "sk_", "key-", "api-key-", "api_key-", "bearer ")):
        return None
    if any(term in normalized for term in ("password", "credential", "secret", "api_key")):
        return None
    return value


def _choice(value: Any, allowed: set[str], default: str) -> str:
    return value if isinstance(value, str) and value in allowed else default


def _safe_gate_metrics(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        return {}
    safe = {}
    for metric in QUALITY_METRIC_ORDER:
        item = value.get(metric)
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        threshold = item.get("minimum_score")
        safe[metric] = {
            "score": _safe_quality_score(score),
            "minimum_score": _safe_quality_score(threshold),
            "status": _choice(
                item.get("status"), {"pass", "fail", "not_evaluated"}, "not_evaluated"
            ),
        }
        count = item.get("observed_sample_count")
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            safe[metric]["observed_sample_count"] = count
    return safe


def _safe_quality_score(value: Any) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    ):
        return value
    return None


def _safe_gate_samples(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    safe_samples = []
    for item in value:
        if not isinstance(item, dict):
            continue
        sample_id = _safe_identifier(item.get("sample_id"))
        if sample_id is None:
            continue
        metrics = _safe_gate_metrics(item.get("sample_metrics"))
        critical_metrics = _safe_gate_metrics(item.get("critical_metrics"))
        business_checks = {}
        checks = item.get("business_checks")
        if isinstance(checks, dict):
            for name in (
                "factual_correctness", "policy_conditions", "unsupported_answer_grounding",
            ):
                check = checks.get(name)
                if not isinstance(check, dict):
                    continue
                metric = check.get("metric")
                if not isinstance(metric, str) or metric not in ALLOWED_METRICS:
                    continue
                business_checks[name] = {
                    "metric": metric,
                    "score": _safe_quality_score(check.get("score")),
                    "minimum_score": _safe_quality_score(check.get("minimum_score")),
                    "status": _choice(
                        check.get("status"),
                        {"pass", "fail", "not_evaluated"},
                        "not_evaluated",
                    ),
                }
        safe_samples.append({
            "sample_id": sample_id,
            "category": _safe_quality_label(item.get("category")),
            "scenario_type": _safe_quality_label(item.get("scenario_type")),
            "severity": _safe_quality_label(item.get("severity")),
            "evaluation_status": _choice(
                item.get("evaluation_status"),
                {"completed", "failed", "missing"},
                "unknown",
            ),
            "sample_gate_status": _choice(
                item.get("sample_gate_status"), {"pass", "fail", "incomplete"},
                "incomplete",
            ),
            "sample_metrics": metrics,
            "critical_gate_status": _choice(
                item.get("critical_gate_status"), {"pass", "fail", "incomplete"},
                "incomplete",
            ),
            "critical_metrics": critical_metrics,
            "business_checks": business_checks,
        })
    return safe_samples


def _safe_quality_gate_result(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or (
        value.get("schema_version") != 1
        or value.get("artifact_type") != "quality_gate_result"
        or value.get("metric_order") != QUALITY_METRIC_ORDER
    ):
        return None
    dataset = value.get("dataset")
    run = value.get("run")
    levels = value.get("levels")
    thresholds = value.get("thresholds")
    if not all(isinstance(item, dict) for item in (dataset, run, levels, thresholds)):
        return None
    dataset_hash = dataset.get("sha256")
    fingerprint = dataset.get("index_fingerprint")
    provenance_hash = dataset.get("provenance_sha256")
    if any(
        not isinstance(item, str) or not re.fullmatch(r"[a-f0-9]{64}", item)
        for item in (dataset_hash, fingerprint, provenance_hash)
    ):
        return None
    if dataset.get("split") not in {"development", "holdout"}:
        return None
    safe_levels = {}
    for name in ("sample", "aggregate", "critical"):
        level = levels.get(name)
        if not isinstance(level, dict):
            return None
        safe_levels[name] = {
            "status": _choice(
                level.get("status"), {"pass", "fail", "incomplete"}, "incomplete"
            ),
            "sample_count": level.get("sample_count")
            if isinstance(level.get("sample_count"), int)
            and not isinstance(level.get("sample_count"), bool)
            and level.get("sample_count") >= 0 else None,
        }
        for count_name in ("passed_samples", "failed_samples", "incomplete_samples"):
            count = level.get(count_name)
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                safe_levels[name][count_name] = count
        categories = level.get("by_category")
        safe_levels[name]["by_category"] = {}
        if isinstance(categories, dict):
            for category, category_counts in categories.items():
                safe_category = _safe_quality_label(category)
                if safe_category is None or not isinstance(category_counts, dict):
                    continue
                safe_levels[name]["by_category"][safe_category] = {
                    field: category_counts.get(field)
                    if isinstance(category_counts.get(field), int)
                    and not isinstance(category_counts.get(field), bool)
                    and category_counts.get(field) >= 0 else None
                    for field in (
                        "sample_count", "passed_samples",
                        "failed_samples", "incomplete_samples",
                    )
                }
        if name == "aggregate":
            safe_levels[name]["metrics"] = _safe_gate_metrics(level.get("metrics"))
        else:
            safe_levels[name]["samples"] = _safe_gate_samples(level.get("samples"))
        if name == "critical":
            safe_levels[name]["severity_values"] = [
                label for item in level.get("severity_values", [])
                if (label := _safe_quality_label(item)) is not None
            ] if isinstance(level.get("severity_values"), list) else []
    telemetry = value.get("telemetry_completeness")
    telemetry = telemetry if isinstance(telemetry, dict) else {}
    telemetry_totals = _safe_totals(telemetry.get("totals"))
    run_id = _safe_identifier(run.get("run_id"))
    proposal_id = _safe_identifier(value.get("proposal_id"))
    if run_id is None or proposal_id is None:
        return None
    safe_run = {
        "run_id": run_id,
        "model": _safe_identifier(run.get("model")),
        "status": _choice(
            run.get("status"),
            {"completed", "failed", "interrupted", "cancelled", "unknown"},
            "unknown",
        ),
        "results_status": _choice(
            run.get("results_status"),
            {"available", "missing", "malformed", "unreadable"},
            "unknown",
        ),
        "summary_status": _choice(
            run.get("summary_status"),
            {"consistent", "missing", "invalid", "inconsistent"},
            "unknown",
        ),
        "validation_status": _choice(
            run.get("validation_status"), {"complete", "incomplete"}, "incomplete"
        ),
    }
    for field in ("completed_samples", "failed_samples"):
        count = run.get(field)
        safe_run[field] = (
            count if isinstance(count, int) and not isinstance(count, bool) and count >= 0
            else None
        )
    duration = run.get("duration_seconds")
    safe_run["duration_seconds"] = (
        duration if isinstance(duration, (int, float))
        and not isinstance(duration, bool) and math.isfinite(duration) and duration >= 0
        else None
    )
    thresholds_approval = thresholds.get("approval")
    approval = (
        thresholds_approval.get("approved")
        if isinstance(thresholds_approval, dict)
        and isinstance(thresholds_approval.get("approved"), bool)
        else False
    )
    enforcement = value.get("enforcement")
    enforcement = enforcement if isinstance(enforcement, dict) else {}
    would_pass = enforcement.get("would_pass")
    if not isinstance(would_pass, bool):
        would_pass = None
    created_at = value.get("created_at")
    if isinstance(created_at, str):
        try:
            created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00")).isoformat()
        except ValueError:
            created_at = None
    else:
        created_at = None
    return {
        "schema_version": 1,
        "artifact_type": "quality_gate_result",
        "proposal_id": proposal_id,
        "created_at": created_at,
        "overall_status": _choice(
            value.get("overall_status"), {"pass", "fail", "incomplete"}, "incomplete"
        ),
        "metric_order": QUALITY_METRIC_ORDER,
        "dataset": {
            "sha256": dataset_hash,
            "split": dataset["split"],
            "sample_count": dataset.get("sample_count")
            if isinstance(dataset.get("sample_count"), int)
            and not isinstance(dataset.get("sample_count"), bool)
            and dataset.get("sample_count") >= 0 else None,
            "generation_run_id": _safe_identifier(dataset.get("generation_run_id")),
            "index_fingerprint": fingerprint,
            "provenance_sha256": provenance_hash,
        },
        "run": safe_run,
        "thresholds": {
            "status": _choice(
                thresholds.get("status"), {"proposed", "approved"}, "proposed"
            ),
            "enforcement_enabled": thresholds.get("enforcement_enabled") is True,
            "approved": approval,
        },
        "levels": safe_levels,
        "telemetry_completeness": {
            "artifact_status": _choice(
                telemetry.get("artifact_status"),
                {"available", "missing", "invalid", "incompatible"},
                "unknown",
            ),
            "history_complete": telemetry.get("history_complete")
            if isinstance(telemetry.get("history_complete"), bool) else None,
            "usage_complete": telemetry.get("usage_complete")
            if isinstance(telemetry.get("usage_complete"), bool) else None,
            "cost_complete": telemetry.get("cost_complete")
            if isinstance(telemetry.get("cost_complete"), bool) else None,
            "totals": telemetry_totals,
        },
        "enforcement": {
            "enabled": enforcement.get("enabled") is True,
            "approved": enforcement.get("approved") is True,
            "status": _choice(
                enforcement.get("status"),
                {"pass", "fail", "incomplete", "not_enforced"},
                "not_enforced",
            ),
            "would_pass": would_pass,
        },
    }


def _safe_judge_comparison(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or (
        value.get("schema_version") != 1
        or value.get("artifact_type") != "judge_comparison"
        or value.get("metric_order") != QUALITY_METRIC_ORDER
    ):
        return None
    dataset = value.get("dataset")
    judges = value.get("judges")
    aggregates = value.get("aggregate_differences")
    samples = value.get("per_sample")
    if not all(isinstance(item, dict) for item in (dataset, judges, aggregates)):
        return None
    if not isinstance(samples, list):
        return None
    if dataset.get("split") != "development":
        return None
    safe_judges = {}
    for key in ("gpt4o", "gpt5"):
        judge = judges.get(key)
        if not isinstance(judge, dict):
            return None
        run_id = _safe_identifier(judge.get("run_id"))
        if run_id is None:
            return None
        totals = _safe_totals(judge.get("totals"))
        safe_judges[key] = {
            "run_id": run_id,
            "model": _safe_identifier(judge.get("model")),
            "status": _choice(
                judge.get("status"),
                {"completed", "failed", "interrupted", "cancelled", "unknown"},
                "unknown",
            ),
            "duration_seconds": judge.get("duration_seconds")
            if isinstance(judge.get("duration_seconds"), (int, float))
            and not isinstance(judge.get("duration_seconds"), bool)
            and math.isfinite(judge.get("duration_seconds"))
            and judge.get("duration_seconds") >= 0 else None,
            "total_samples": judge.get("total_samples")
            if isinstance(judge.get("total_samples"), int)
            and not isinstance(judge.get("total_samples"), bool)
            and judge.get("total_samples") >= 0 else None,
            "completed_samples": judge.get("completed_samples")
            if isinstance(judge.get("completed_samples"), int)
            and not isinstance(judge.get("completed_samples"), bool)
            and judge.get("completed_samples") >= 0 else None,
            "failed_samples": judge.get("failed_samples")
            if isinstance(judge.get("failed_samples"), int)
            and not isinstance(judge.get("failed_samples"), bool)
            and judge.get("failed_samples") >= 0 else None,
            "missing_samples": judge.get("missing_samples")
            if isinstance(judge.get("missing_samples"), int)
            and not isinstance(judge.get("missing_samples"), bool)
            and judge.get("missing_samples") >= 0 else None,
            "failure_rate": _safe_quality_score(judge.get("failure_rate")),
            "incomplete_rate": _safe_quality_score(judge.get("incomplete_rate")),
            "telemetry_status": _safe_identifier(judge.get("telemetry_status")),
            "summary_status": _choice(
                judge.get("summary_status"),
                {"consistent", "missing", "invalid", "inconsistent"},
                "unknown",
            ),
            "history_complete": judge.get("history_complete")
            if isinstance(judge.get("history_complete"), bool) else None,
            "usage_complete": judge.get("usage_complete")
            if isinstance(judge.get("usage_complete"), bool) else None,
            "cost_complete": judge.get("cost_complete")
            if isinstance(judge.get("cost_complete"), bool) else None,
            "totals": totals,
            "metric_usage": {},
        }
        usage = judge.get("metric_usage")
        if isinstance(usage, dict):
            for metric in QUALITY_METRIC_ORDER:
                item = usage.get(metric)
                totals = item.get("totals") if isinstance(item, dict) else None
                metric_duration = item.get("duration_seconds") if isinstance(
                    item, dict
                ) else None
                execution_count = item.get("execution_count") if isinstance(
                    item, dict
                ) else None
                failed_executions = item.get("failed_executions") if isinstance(
                    item, dict
                ) else None
                safe_judges[key]["metric_usage"][metric] = {
                    "totals": _safe_totals(totals),
                    "duration_seconds": (
                        metric_duration if isinstance(metric_duration, (int, float))
                        and not isinstance(metric_duration, bool)
                        and math.isfinite(metric_duration) and metric_duration >= 0
                        else None
                    ),
                    "execution_count": (
                        execution_count if isinstance(execution_count, int)
                        and not isinstance(execution_count, bool) and execution_count >= 0
                        else None
                    ),
                    "failed_executions": (
                        failed_executions if isinstance(failed_executions, int)
                        and not isinstance(failed_executions, bool) and failed_executions >= 0
                        else None
                    ),
                }
    safe_aggregates = {}
    for metric in QUALITY_METRIC_ORDER:
        item = aggregates.get(metric)
        if not isinstance(item, dict):
            return None
        count = item.get("paired_sample_count")
        safe_aggregates[metric] = {
            "gpt4o_run_aggregate": _safe_quality_score(item.get("gpt4o_run_aggregate")),
            "gpt5_run_aggregate": _safe_quality_score(item.get("gpt5_run_aggregate")),
            "paired_gpt4o_mean": _safe_quality_score(item.get("paired_gpt4o_mean")),
            "paired_gpt5_mean": _safe_quality_score(item.get("paired_gpt5_mean")),
            "paired_sample_count": count if isinstance(count, int)
            and not isinstance(count, bool) and count >= 0 else 0,
            "delta_gpt5_minus_gpt4o": item.get("delta_gpt5_minus_gpt4o")
            if isinstance(item.get("delta_gpt5_minus_gpt4o"), (int, float))
            and not isinstance(item.get("delta_gpt5_minus_gpt4o"), bool)
            and math.isfinite(item.get("delta_gpt5_minus_gpt4o"))
            and -1 <= item.get("delta_gpt5_minus_gpt4o") <= 1 else None,
            "delta_status": _choice(
                item.get("delta_status"),
                {"comparable", "incomplete_pair_coverage"},
                "incomplete_pair_coverage",
            ),
        }
    safe_samples = []
    for item in samples:
        if not isinstance(item, dict):
            continue
        sample_id = _safe_identifier(item.get("sample_id"))
        metrics = item.get("metrics")
        if sample_id is None or not isinstance(metrics, dict):
            continue
        safe_metrics = {}
        for metric in QUALITY_METRIC_ORDER:
            values = metrics.get(metric)
            if not isinstance(values, dict):
                continue
            delta = values.get("delta_gpt5_minus_gpt4o")
            safe_metrics[metric] = {
                "gpt4o_score": _safe_quality_score(values.get("gpt4o_score")),
                "gpt5_score": _safe_quality_score(values.get("gpt5_score")),
                "delta_gpt5_minus_gpt4o": delta if (
                    isinstance(delta, (int, float)) and not isinstance(delta, bool)
                    and math.isfinite(delta) and -1 <= delta <= 1
                ) else None,
            }
        safe_samples.append({
            "sample_id": sample_id,
            "category": _safe_quality_label(item.get("category")),
            "severity": _safe_quality_label(item.get("severity")),
            "gpt4o_status": _safe_identifier(item.get("gpt4o_status")),
            "gpt5_status": _safe_identifier(item.get("gpt5_status")),
            "metrics": safe_metrics,
        })
    hashes = (dataset.get("sha256"), dataset.get("index_fingerprint"),
              dataset.get("provenance_sha256"))
    if any(not isinstance(item, str) or not re.fullmatch(r"[a-f0-9]{64}", item)
           for item in hashes):
        return None
    return {
        "schema_version": 1,
        "artifact_type": "judge_comparison",
        "comparison_id": _safe_identifier(value.get("comparison_id")),
        "comparison_status": _choice(
            value.get("comparison_status"), {"complete", "incomplete"}, "incomplete"
        ),
        "dataset": {
            "sha256": hashes[0],
            "split": "development",
            "sample_count": dataset.get("sample_count")
            if isinstance(dataset.get("sample_count"), int)
            and not isinstance(dataset.get("sample_count"), bool)
            and dataset.get("sample_count") >= 0 else None,
            "generation_run_id": _safe_identifier(dataset.get("generation_run_id")),
            "index_fingerprint": hashes[1],
            "provenance_sha256": hashes[2],
        },
        "metric_order": QUALITY_METRIC_ORDER,
        "metric_duration_scope": (
            "Sum of recorded per-metric execution durations; concurrent samples "
            "can make this exceed run wall-clock duration."
        ),
        "judges": safe_judges,
        "aggregate_differences": safe_aggregates,
        "per_sample": safe_samples,
    }


def _safe_experiment_hash(value: Any) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) else None


def _safe_experiment_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _safe_experiment_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _safe_experiment_telemetry(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        value = {}
    latency = value.get("sample_latency_seconds")
    safe_latency = None
    if isinstance(latency, dict) and _safe_experiment_count(latency.get("sample_count")) is not None:
        safe_latency = {
            "sample_count": _safe_experiment_count(latency.get("sample_count")),
            **{
                key: _safe_experiment_number(latency.get(key))
                for key in ("mean", "p50", "p95", "maximum")
            },
        }
    metric_usage = {}
    source_metrics = value.get("metric_usage")
    if isinstance(source_metrics, dict):
        for metric in QUALITY_METRIC_ORDER:
            item = source_metrics.get(metric)
            if not isinstance(item, dict):
                continue
            execution_count = _safe_experiment_count(item.get("execution_count"))
            failed_executions = _safe_experiment_count(item.get("failed_executions"))
            if execution_count is None or failed_executions is None:
                continue
            metric_usage[metric] = {
                "totals": _safe_totals(item.get("totals")),
                "execution_count": execution_count,
                "failed_executions": failed_executions,
                "duration_seconds": _safe_experiment_number(item.get("duration_seconds")),
            }
    return {
        "artifact_status": _choice(
            value.get("artifact_status"), {"available", "missing", "invalid"}, "missing"
        ),
        "status": _choice(
            value.get("status"), {"running", "completed", "failed", "interrupted"}, "unknown"
        ),
        "history_complete": value.get("history_complete")
        if isinstance(value.get("history_complete"), bool) else None,
        "totals": _safe_totals(value.get("totals")),
        "metric_usage": metric_usage,
        "execution_duration_seconds": _safe_experiment_number(
            value.get("execution_duration_seconds")
        ),
        "sample_latency_seconds": safe_latency,
        "events_status": _choice(
            value.get("events_status"), {"available", "missing_or_invalid"}, "missing_or_invalid"
        ),
    }


def _safe_experiment_metric(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    counts = {
        key: _safe_experiment_count(value.get(key))
        for key in ("paired_sample_count", "improvements", "regressions", "unchanged")
    }
    if any(item is None for item in counts.values()):
        return None
    delta = value.get("mean_delta")
    return {
        **counts,
        "baseline_paired_mean": _safe_quality_score(value.get("baseline_paired_mean")),
        "experiment_paired_mean": _safe_quality_score(value.get("experiment_paired_mean")),
        "mean_delta": delta if (
            isinstance(delta, (int, float)) and not isinstance(delta, bool)
            and math.isfinite(delta) and -1 <= delta <= 1
        ) else None,
        "delta_status": _choice(
            value.get("delta_status"), {"comparable", "incomplete_pair_coverage"},
            "incomplete_pair_coverage",
        ),
    }


def _safe_experiment_index(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    chunking = value.get("chunking")
    fingerprint = _safe_experiment_hash(value.get("index_fingerprint"))
    content_hash = _safe_experiment_hash(value.get("indexed_content_sha256"))
    if not isinstance(chunking, dict) or fingerprint is None or content_hash is None:
        return None
    safe_chunking = {
        "chunk_size": _safe_experiment_count(chunking.get("chunk_size")),
        "chunk_overlap": _safe_experiment_count(chunking.get("chunk_overlap")),
        "encoding": _safe_quality_label(chunking.get("encoding")),
    }
    if any(item is None for item in safe_chunking.values()):
        return None
    source_documents = value.get("source_documents")
    if not isinstance(source_documents, list):
        return None
    documents = []
    for item in source_documents:
        if not isinstance(item, dict):
            continue
        name, digest = _safe_quality_label(item.get("name")), _safe_experiment_hash(item.get("sha256"))
        if name is not None and digest is not None:
            documents.append({"name": name, "sha256": digest})
    result = {
        "collection_name": _safe_identifier(value.get("collection_name")),
        "collection_id": _safe_identifier(value.get("collection_id")),
        "index_fingerprint": fingerprint,
        "indexed_content_sha256": content_hash,
        "indexed_chunk_count": _safe_experiment_count(value.get("indexed_chunk_count")),
        "source_documents": documents,
        "embedding_model": _safe_identifier(value.get("embedding_model")),
        "embedding_dimensions": _safe_experiment_count(value.get("embedding_dimensions")),
        "chunking": safe_chunking,
        "distance_metric": _safe_identifier(value.get("distance_metric")),
        "ingestion_run_id": _safe_identifier(value.get("ingestion_run_id")),
        "retrieval_top_k": _safe_experiment_count(value.get("retrieval_top_k")),
    }
    if any(
        result[key] is None
        for key in (
            "collection_name", "collection_id", "indexed_chunk_count",
            "embedding_model", "embedding_dimensions", "distance_metric",
            "ingestion_run_id", "retrieval_top_k",
        )
    ) or not result["source_documents"]:
        return None
    return result


def _safe_experiment_comparison(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict) or value.get("artifact_type") != "experiment_comparison":
        return None
    dataset, configuration = value.get("dataset"), value.get("configuration")
    runs, indexes = value.get("runs"), value.get("indexes")
    aggregate, critical = value.get("aggregate_metrics"), value.get("critical_scenarios")
    if not all(isinstance(item, dict) for item in (dataset, configuration, runs, indexes, aggregate, critical)):
        return None
    experiment_id = _safe_identifier(value.get("experiment_id"))
    hashes = [
        _safe_experiment_hash(dataset.get(key))
        for key in ("golden_dataset_sha256", "baseline_dataset_sha256", "experiment_dataset_sha256")
    ]
    experiment_type = _choice(value.get("experiment_type"), {"chunking", "retrieval"}, "")
    if experiment_id is None or any(item is None for item in hashes) or not experiment_type:
        return None
    if dataset.get("split") != "development":
        return None
    sample_count = _safe_experiment_count(dataset.get("sample_count"))
    paired_sample_count = _safe_experiment_count(dataset.get("paired_sample_count"))
    critical_sample_count = _safe_experiment_count(critical.get("sample_count"))
    index_strategy = value.get("index_strategy")
    if (
        sample_count is None
        or paired_sample_count is None
        or critical_sample_count is None
        or index_strategy not in {
            "new_isolated_index", "reuse_verified_baseline_index",
        }
    ):
        return None

    safe_configuration = {}
    for side in ("baseline", "experiment"):
        config = configuration.get(side)
        chunking = config.get("chunking") if isinstance(config, dict) else None
        if not isinstance(chunking, dict):
            return None
        safe_configuration[side] = {
            "chunking": {
                "chunk_size": _safe_experiment_count(chunking.get("chunk_size")),
                "chunk_overlap": _safe_experiment_count(chunking.get("chunk_overlap")),
                "encoding": _safe_quality_label(chunking.get("encoding")),
            },
            "retrieval_top_k": _safe_experiment_count(config.get("retrieval_top_k")),
            "generation_max_output_tokens": _safe_experiment_count(config.get("generation_max_output_tokens")),
            "generation_prompt_sha256": _safe_experiment_hash(config.get("generation_prompt_sha256")),
        }
        if (
            any(item is None for item in safe_configuration[side]["chunking"].values())
            or any(
                safe_configuration[side][key] is None
                for key in (
                    "retrieval_top_k", "generation_max_output_tokens",
                    "generation_prompt_sha256",
                )
            )
        ):
            return None

    safe_runs = {}
    for key in ("baseline_generation", "experiment_generation"):
        run = runs.get(key)
        if not isinstance(run, dict):
            return None
        run_id = _safe_identifier(run.get("run_id"))
        digest = _safe_experiment_hash(run.get("dataset_hash"))
        provenance = _safe_experiment_hash(run.get("provenance_sha256"))
        fingerprint = _safe_experiment_hash(run.get("index_fingerprint"))
        count = _safe_experiment_count(run.get("sample_count"))
        if None in (run_id, digest, provenance, fingerprint, count):
            return None
        safe_runs[key] = {
            "run_id": run_id, "dataset_hash": digest, "sample_count": count,
            "provenance_sha256": provenance, "index_fingerprint": fingerprint,
            "telemetry": _safe_experiment_telemetry(run.get("telemetry")),
        }
    for key in ("baseline_scoring", "experiment_scoring"):
        run = runs.get(key)
        run_id = _safe_identifier(run.get("run_id")) if isinstance(run, dict) else None
        if run_id is None:
            return None
        counts = {
            field: _safe_experiment_count(run.get(field))
            for field in ("completed_samples", "failed_samples", "missing_samples")
        }
        if any(item is None for item in counts.values()):
            return None
        aggregate_scores = run.get("aggregate_scores")
        aggregate_scores = aggregate_scores if isinstance(aggregate_scores, dict) else {}
        safe_runs[key] = {
            "run_id": run_id,
            "model": _safe_identifier(run.get("model")),
            "status": _choice(run.get("status"), {"running", "completed", "failed", "interrupted"}, "unknown"),
            "complete": run.get("complete") is True,
            "summary_status": _choice(run.get("summary_status"), {"consistent", "missing", "inconsistent"}, "inconsistent"),
            "results_status": _choice(run.get("results_status"), {"available", "missing", "invalid", "inconsistent"}, "invalid"),
            **counts,
            "duration_seconds": _safe_experiment_number(run.get("duration_seconds")),
            "aggregate_scores": {
                metric: _safe_quality_score(aggregate_scores.get(metric))
                for metric in QUALITY_METRIC_ORDER
            },
            "telemetry": _safe_experiment_telemetry(run.get("telemetry")),
        }

    safe_aggregate = {
        metric: _safe_experiment_metric(aggregate.get(metric))
        for metric in QUALITY_METRIC_ORDER
    }
    if any(item is None for item in safe_aggregate.values()):
        return None
    safe_critical_metrics = {
        metric: _safe_experiment_metric(
            critical.get("metrics", {}).get(metric)
            if isinstance(critical.get("metrics"), dict) else None
        )
        for metric in QUALITY_METRIC_ORDER
    }
    if any(item is None for item in safe_critical_metrics.values()):
        return None
    rows = []
    source_rows = value.get("per_sample")
    if not isinstance(source_rows, list) or len(source_rows) != sample_count:
        return None
    for item in source_rows:
        if not isinstance(item, dict):
            continue
        sample_id, source_metrics = _safe_identifier(item.get("sample_id")), item.get("metrics")
        if sample_id is None or not isinstance(source_metrics, dict):
            continue
        metrics = {}
        for metric in QUALITY_METRIC_ORDER:
            change = source_metrics.get(metric)
            if not isinstance(change, dict):
                continue
            delta = change.get("delta")
            metrics[metric] = {
                "baseline_score": _safe_quality_score(change.get("baseline_score")),
                "experiment_score": _safe_quality_score(change.get("experiment_score")),
                "delta": delta if (
                    isinstance(delta, (int, float)) and not isinstance(delta, bool)
                    and math.isfinite(delta) and -1 <= delta <= 1
                ) else None,
                "status": _choice(change.get("status"), {"improved", "regressed", "unchanged", "not_evaluated"}, "not_evaluated"),
            }
        if len(metrics) != len(QUALITY_METRIC_ORDER):
            continue
        rows.append({
            "sample_id": sample_id,
            "category": _safe_quality_label(item.get("category")),
            "scenario_type": _safe_quality_label(item.get("scenario_type")),
            "severity": _safe_quality_label(item.get("severity")),
            "baseline_scored": item.get("baseline_scored") is True,
            "experiment_scored": item.get("experiment_scored") is True,
            "metrics": metrics,
            "improved_metrics": [m for m in QUALITY_METRIC_ORDER if metrics[m]["status"] == "improved"],
            "regressed_metrics": [m for m in QUALITY_METRIC_ORDER if metrics[m]["status"] == "regressed"],
            "critical_improved": item.get("critical_improved") is True,
            "critical_regressed": item.get("critical_regressed") is True,
            "response_changed": item.get("response_changed") is True,
            "baseline_response_sha256": _safe_experiment_hash(item.get("baseline_response_sha256")),
            "experiment_response_sha256": _safe_experiment_hash(item.get("experiment_response_sha256")),
            "response_length_chars_delta": item.get("response_length_chars_delta")
            if isinstance(item.get("response_length_chars_delta"), int) and not isinstance(item.get("response_length_chars_delta"), bool) else 0,
            "retrieved_contexts_changed": item.get("retrieved_contexts_changed") is True,
            "baseline_context_count": _safe_experiment_count(item.get("baseline_context_count")) or 0,
            "experiment_context_count": _safe_experiment_count(item.get("experiment_context_count")) or 0,
            "retrieved_context_count_delta": item.get("retrieved_context_count_delta")
            if isinstance(item.get("retrieved_context_count_delta"), int) and not isinstance(item.get("retrieved_context_count_delta"), bool) else 0,
            "added_context_sha256": [h for h in item.get("added_context_sha256", []) if _safe_experiment_hash(h)]
            if isinstance(item.get("added_context_sha256"), list) else [],
            "removed_context_sha256": [h for h in item.get("removed_context_sha256", []) if _safe_experiment_hash(h)]
            if isinstance(item.get("removed_context_sha256"), list) else [],
            "added_chunk_ids": [v for x in item.get("added_chunk_ids", []) if (v := _safe_identifier(x))]
            if isinstance(item.get("added_chunk_ids"), list) else [],
            "removed_chunk_ids": [v for x in item.get("removed_chunk_ids", []) if (v := _safe_identifier(x))]
            if isinstance(item.get("removed_chunk_ids"), list) else [],
            "evidence_assessment": "insufficient_evidence",
        })
    if len(rows) != sample_count or len({row["sample_id"] for row in rows}) != sample_count:
        return None

    safe_indexes = {
        "baseline": _safe_experiment_index(indexes.get("baseline")),
        "experiment": _safe_experiment_index(indexes.get("experiment")),
    }
    if any(item is None for item in safe_indexes.values()):
        return None
    source_resources = value.get("resources")
    safe_resources = {}
    if isinstance(source_resources, dict):
        for side in ("baseline", "experiment"):
            components = source_resources.get(side)
            if not isinstance(components, dict):
                continue
            safe_resources[side] = {
                component: _safe_experiment_telemetry(components.get(component))
                for component in ("index_ingestion", "generation", "evaluation")
            }
    source_costs = value.get("costs")
    safe_costs = {}
    if isinstance(source_costs, dict):
        for side in ("baseline", "experiment"):
            source = source_costs.get(side)
            if not isinstance(source, dict):
                continue
            target = {}
            for component in ("index_ingestion", "generation", "evaluation"):
                item = source.get(component)
                if not isinstance(item, dict):
                    continue
                amount = item.get("cost_usd")
                try:
                    parsed = Decimal(amount) if amount is not None else None
                except (InvalidOperation, TypeError, ValueError):
                    parsed = None
                target[component] = {
                    "cost_usd": (
                        str(parsed) if parsed is not None and parsed.is_finite() and parsed >= 0
                        else None
                    ),
                    "cost_complete": item.get("cost_complete") is True
                    and parsed is not None and parsed.is_finite() and parsed >= 0,
                }
            for key in (
                "end_to_end_cost_usd", "incremental_index_cost_usd",
                "incremental_cost_usd",
            ):
                amount = source.get(key)
                try:
                    parsed = Decimal(amount) if amount is not None else None
                except (InvalidOperation, TypeError, ValueError):
                    parsed = None
                target[key] = (
                    str(parsed) if parsed is not None and parsed.is_finite() and parsed >= 0
                    else None
                )
            target["end_to_end_cost_complete"] = (
                source.get("end_to_end_cost_complete") is True
                and target.get("end_to_end_cost_usd") is not None
            )
            target["incremental_cost_complete"] = (
                source.get("incremental_cost_complete") is True
                and target.get("incremental_cost_usd") is not None
            )
            target["index_reused"] = source.get("index_reused") is True
            safe_costs[side] = target
    safe_critical_ids = {}
    for key in ("regressed_sample_ids", "improved_sample_ids", "mixed_change_sample_ids"):
        safe_critical_ids[key] = [
            safe_id for item in critical.get(key, [])
            if (safe_id := _safe_identifier(item)) is not None
        ] if isinstance(critical.get(key), list) else []
    created_at = value.get("created_at")
    if isinstance(created_at, str):
        try:
            datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        except ValueError:
            created_at = None
    else:
        created_at = None
    return {
        "schema_version": 1,
        "artifact_type": "experiment_comparison",
        "experiment_id": experiment_id,
        "created_at": created_at,
        "comparison_status": _choice(value.get("comparison_status"), {"complete", "incomplete"}, "incomplete"),
        "experiment_type": experiment_type,
        "dataset": {
            "split": "development",
            "sample_count": sample_count,
            "golden_dataset_sha256": hashes[0],
            "baseline_dataset_sha256": hashes[1],
            "experiment_dataset_sha256": hashes[2],
            "paired_sample_count": paired_sample_count,
        },
        "metric_order": QUALITY_METRIC_ORDER,
        "configuration": safe_configuration,
        "index_strategy": index_strategy,
        "indexes": safe_indexes,
        "runs": safe_runs,
        "aggregate_metrics": safe_aggregate,
        "critical_scenarios": {
            "sample_count": critical_sample_count,
            **safe_critical_ids,
            "metrics": safe_critical_metrics,
        },
        "per_sample": rows,
        "resources": safe_resources,
        "costs": safe_costs,
        "interpretation": {
            "automatic_quality_verdict": None,
            "evidence_assessment": "insufficient_evidence",
            "note": "Score, answer-hash, and retrieved-chunk changes are signals, not proof of answer-quality improvement. Review source evidence manually.",
            "review_categories": [
                "genuine_answer_quality_improvement", "potential_retrieval_improvement",
                "metric_or_judge_variability", "insufficient_evidence",
            ],
        },
    }


def _valid_index(index: Any) -> bool:
    if not isinstance(index, dict):
        return False
    fingerprint = index.get("index_fingerprint")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        return False
    identity = {
        key: value for key, value in index.items()
        if key not in {"index_fingerprint", "created_at", "ingestion_run_id"}
    }
    return _canonical_hash(identity) == fingerprint


def _valid_provenance(value: Any, dataset_hash: str) -> bool:
    if not isinstance(value, dict):
        return False
    return (
        value.get("schema_version") == 1
        and value.get("dataset_sha256") == dataset_hash
        and isinstance(value.get("generation_run_id"), str)
        and _valid_index(value.get("index"))
        and isinstance(value.get("retrieved_chunks"), dict)
    )


def _read_datasets(
    root: Path, diagnostics: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    datasets: list[dict[str, Any]] = []
    by_hash: dict[str, dict[str, Any]] = {}
    candidates: list[Path] = []
    for directory in (root / "data" / "evaluation_datasets", root / "data" / "golden"):
        if directory.exists():
            candidates.extend(directory.rglob("*.jsonl"))
    for path in sorted(candidates):
        if ".telemetry." in path.name or ".partial-" in path.name:
            continue
        rows, complete = _read_jsonl(path, root, diagnostics)
        if not rows and complete:
            _diagnostic(diagnostics, root, path, "empty_dataset", "Dataset contains no records.")
            continue
        try:
            dataset_hash = _sha256(path.read_bytes())
        except OSError:
            _diagnostic(diagnostics, root, path, "unreadable_artifact", "Dataset could not be hashed.")
            continue
        sidecar_path = path.with_name(path.stem + ".provenance.json")
        provenance = None
        if sidecar_path.exists():
            sidecar = _read_json(sidecar_path, root, diagnostics)
            if _valid_provenance(sidecar, dataset_hash):
                provenance = sidecar
            else:
                _diagnostic(
                    diagnostics, root, sidecar_path, "invalid_provenance",
                    "Provenance is malformed, incompatible, or does not match the dataset hash.",
                )
        dataset = {
            "sha256": dataset_hash,
            "path": _relative(path, root),
            "complete": complete,
            "sample_count": len(rows),
            "samples": [_safe_dataset_row(row) for row in rows],
            "provenance": _safe_provenance(provenance) if provenance else None,
            "provenance_status": "verified" if provenance else "unknown",
        }
        datasets.append(dataset)
        by_hash.setdefault(dataset_hash, dataset)
    return datasets, by_hash


def _safe_dataset_row(row: dict[str, Any]) -> dict[str, Any]:
    text_fields = (
        "test_id", "user_input", "reference", "category", "scenario_type",
        "severity", "split", "response",
    )
    safe = {
        key: row.get(key) for key in text_fields
        if isinstance(row.get(key), str)
    }
    for key in ("reference_contexts", "retrieved_contexts"):
        value = row.get(key)
        if isinstance(value, list):
            safe[key] = [item for item in value if isinstance(item, str)]
    retrieved_ids = row.get("retrieved_chunk_ids")
    if isinstance(retrieved_ids, list):
        safe["retrieved_chunk_ids"] = [
            item for item in retrieved_ids
            if isinstance(item, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", item)
        ]
    source = row.get("source")
    if isinstance(source, dict):
        document = source.get("document")
        pages = source.get("pages")
        safe["source"] = {
            "document": document.replace("\\", "/").rsplit("/", 1)[-1]
            if isinstance(document, str) else None,
            "uin": source.get("uin") if isinstance(source.get("uin"), str) else None,
            "pages": [
                page for page in pages
                if isinstance(page, int) and not isinstance(page, bool) and page > 0
            ] if isinstance(pages, list) else [],
            "clauses": source.get("clauses") if isinstance(source.get("clauses"), str) else None,
        }
    return safe


def _telemetry_events(
    roots: list[Path], root: Path, diagnostics: list[dict[str, str]]
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], dict[tuple[str, str], bool]]:
    event_files: set[Path] = set()
    for directory in roots:
        if directory.exists():
            event_files.update(directory.rglob("*.telemetry.jsonl"))
    log_dir = root / "logs" / "telemetry"
    if log_dir.exists():
        event_files.update(log_dir.glob("*.jsonl"))
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    completeness: dict[tuple[str, str], bool] = {}
    for path in sorted(event_files):
        records, complete = _read_jsonl(path, root, diagnostics)
        run_keys = {
            (record.get("pipeline"), record.get("run_id"))
            for record in records
            if isinstance(record.get("pipeline"), str) and isinstance(record.get("run_id"), str)
        }
        if len(run_keys) != 1:
            if records:
                _diagnostic(
                    diagnostics, root, path, "incompatible_telemetry",
                    "Telemetry file contains no single identifiable pipeline/run pair.",
                )
            continue
        key = next(iter(run_keys))
        grouped[key] = [_safe_telemetry_event(record) for record in records]
        completeness[key] = complete
    return grouped, completeness


def _logical_calls(
    summary: dict[str, Any], events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    attempts = summary.get("http_attempts", [])
    attempts = attempts if isinstance(attempts, list) else []
    starts: dict[str, dict[str, Any]] = {}
    finishes: dict[str, dict[str, Any]] = {}
    for event in events:
        call_id = event.get("logical_call_id")
        if not isinstance(call_id, str):
            continue
        if event.get("event") == "logical_call_started":
            starts[call_id] = event
        elif event.get("event") == "logical_call_finished":
            finishes[call_id] = event
    references = summary.get("logical_calls", {})
    ids = set(starts) | set(finishes)
    if isinstance(references, dict):
        ids.update(call_id for call_id in references if isinstance(call_id, str))
    ids.update(
        attempt.get("logical_call_id") for attempt in attempts
        if isinstance(attempt, dict) and isinstance(attempt.get("logical_call_id"), str)
    )
    result = []
    for call_id in sorted(ids):
        call_attempts = [
            attempt for attempt in attempts
            if isinstance(attempt, dict) and attempt.get("logical_call_id") == call_id
        ]
        start = starts.get(call_id, {})
        finish = finishes.get(call_id, {})
        identity = {**start, **finish}
        status = identity.get("status")
        if not isinstance(status, str):
            status = "unknown"
        result.append({
            "logical_call_id": call_id,
            "sample_id": identity.get("sample_id") or next(
                (item.get("sample_id") for item in call_attempts if item.get("sample_id")), None
            ),
            "metric": identity.get("metric") or next(
                (item.get("metric") for item in call_attempts if item.get("metric")), None
            ),
            "component": identity.get("component") or next(
                (item.get("component") for item in call_attempts if item.get("component")), None
            ),
            "operation": identity.get("operation") or next(
                (item.get("operation") for item in call_attempts if item.get("operation")), None
            ),
            "model": next(
                (item.get("model") for item in call_attempts if item.get("model")), None
            ),
            "endpoint": next(
                (item.get("endpoint") for item in call_attempts if item.get("endpoint")), None
            ),
            "status": status,
            "duration_seconds": identity.get("duration_seconds"),
            "http_attempt_count": len(call_attempts),
            "http_attempts": [item.get("http_attempt_id") for item in call_attempts],
            "input_tokens": (
                sum(item["usage"]["input_tokens"] for item in call_attempts)
                if call_attempts and all(isinstance(item.get("usage"), dict) for item in call_attempts)
                else None
            ),
            "output_tokens": (
                sum(item["usage"]["output_tokens"] for item in call_attempts)
                if call_attempts and all(isinstance(item.get("usage"), dict) for item in call_attempts)
                else None
            ),
            "total_tokens": (
                sum(item["usage"]["total_tokens"] for item in call_attempts)
                if call_attempts and all(isinstance(item.get("usage"), dict) for item in call_attempts)
                else None
            ),
            "cost_usd": _sum_costs(call_attempts),
        })
    return result


def _sum_costs(attempts: list[dict[str, Any]]) -> str | None:
    values = [item.get("cost") for item in attempts]
    if not values or any(not isinstance(value, str) for value in values):
        return None
    try:
        return str(sum((Decimal(value) for value in values), Decimal(0)))
    except InvalidOperation:
        return None


def _read_pricing(root: Path, diagnostics: list[dict[str, str]]) -> dict[str, Any] | None:
    path = root / "config" / "model_pricing.yaml"
    try:
        import yaml

        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _diagnostic(diagnostics, root, path, "missing_pricing", "Configured pricing is unavailable.")
        return None
    except Exception:
        _diagnostic(diagnostics, root, path, "invalid_pricing", "Configured pricing could not be read.")
        return None
    if not isinstance(value, dict) or not isinstance(value.get("models"), dict):
        _diagnostic(diagnostics, root, path, "invalid_pricing", "Pricing schema is incompatible.")
        return None
    models = {}
    price_keys = {"input_per_million", "cached_input_per_million", "output_per_million"}
    for model, rates in value["models"].items():
        if isinstance(model, str) and isinstance(rates, dict):
            models[model] = {key: rate for key, rate in rates.items() if key in price_keys}
    return {
        "version": value.get("version"),
        "currency": value.get("currency"),
        "models": models,
    }


def _sample_records(
    dataset: dict[str, Any] | None,
    score_rows: list[dict[str, Any]],
    telemetry: dict[str, Any],
    calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dataset_rows = {
        row.get("test_id"): row for row in (dataset or {}).get("samples", [])
        if isinstance(row.get("test_id"), str)
    }
    score_by_id = {
        row.get("test_id"): row for row in score_rows if isinstance(row.get("test_id"), str)
    }
    telemetry_samples = telemetry.get("samples", {})
    if not isinstance(telemetry_samples, dict):
        telemetry_samples = {}
    ids = sorted(set(dataset_rows) | set(score_by_id) | set(telemetry_samples))
    provenance = (dataset or {}).get("provenance")
    retrieved_sources = (
        provenance.get("retrieved_chunks", {})
        if isinstance(provenance, dict) and isinstance(provenance.get("retrieved_chunks"), dict)
        else {}
    )
    result = []
    for sample_id in ids:
        source_row = dataset_rows.get(sample_id, {})
        score_row = score_by_id.get(sample_id, {})
        sample_telemetry = telemetry_samples.get(sample_id, {})
        metric_telemetry = sample_telemetry.get("metrics", {}) if isinstance(
            sample_telemetry, dict
        ) else {}
        scores = _safe_scores(score_row.get("scores"))
        metric_details = {}
        for metric in sorted(set(scores) | set(metric_telemetry)):
            detail = metric_telemetry.get(metric, {})
            executions = detail.get("executions", []) if isinstance(detail, dict) else []
            latest = executions[-1] if executions else {}
            metric_details[metric] = {
                "score": scores.get(metric),
                "status": latest.get("status"),
                "duration_seconds": latest.get("duration_seconds"),
                "totals": detail.get("totals") if isinstance(detail, dict) else None,
                "logical_calls": [
                    call for call in calls
                    if call.get("sample_id") == sample_id and call.get("metric") == metric
                ],
            }
        retrieved_ids = source_row.get("retrieved_chunk_ids", [])
        retrieved_texts = source_row.get("retrieved_contexts", [])
        if not isinstance(retrieved_ids, list):
            retrieved_ids = []
        if not isinstance(retrieved_texts, list):
            retrieved_texts = []
        retrieved = []
        for index, chunk_id in enumerate(retrieved_ids):
            retrieved.append({
                "chunk_id": chunk_id,
                "text": retrieved_texts[index] if index < len(retrieved_texts) else None,
                "source": retrieved_sources.get(chunk_id),
            })
        result.append({
            "sample_id": sample_id,
            "status": score_row.get("status") or next(
                (
                    execution.get("status")
                    for execution in sample_telemetry.get("executions", [])
                    if isinstance(execution, dict)
                ),
                "not_evaluated" if source_row else "unknown",
            ),
            "category": source_row.get("category") or score_row.get("category"),
            "scenario_type": source_row.get("scenario_type") or score_row.get("scenario_type"),
            "severity": source_row.get("severity") or score_row.get("severity"),
            "user_input": source_row.get("user_input"),
            "reference": source_row.get("reference"),
            "response": source_row.get("response"),
            "reference_contexts": source_row.get("reference_contexts"),
            "source": source_row.get("source"),
            "retrieved_contexts": retrieved,
            "scores": scores,
            "duration_seconds": score_row.get("duration_seconds"),
            "totals": (
                sample_telemetry.get("totals")
                if isinstance(sample_telemetry, dict) else None
            ),
            "metrics": metric_details,
            "dataset_joined": bool(source_row),
        })
    return result


def build_dashboard_data(repo_root: Path) -> dict[str, Any]:
    """Build a versioned, sanitized snapshot from local execution artifacts."""
    root = repo_root.resolve()
    diagnostics: list[dict[str, str]] = []
    datasets, datasets_by_hash = _read_datasets(root, diagnostics)
    telemetry_events, event_completeness = _telemetry_events(
        [
            root / "data" / "evaluation_datasets",
            root / "reports" / "metrics",
        ],
        root,
        diagnostics,
    )
    runs: dict[tuple[str, str], dict[str, Any]] = {}

    def get_run(pipeline: str, run_id: str) -> dict[str, Any]:
        return runs.setdefault((pipeline, run_id), {
            "run_id": run_id,
            "pipeline": pipeline,
            "status": "unknown",
            "manifest": None,
            "summary": None,
            "telemetry": None,
            "telemetry_events": [],
            "samples": [],
            "linked_runs": {},
        })

    summary_paths = []
    for directory in (
        root / "logs" / "telemetry",
        root / "data" / "evaluation_datasets",
        root / "reports" / "metrics",
    ):
        if directory.exists():
            summary_paths.extend(directory.rglob("*.telemetry.summary.json"))
    ingestion_dir = root / "logs" / "telemetry"
    if ingestion_dir.exists():
        summary_paths.extend(ingestion_dir.glob("*.summary.json"))
    telemetry_summary_paths: dict[tuple[str, str], Path] = {}
    for path in sorted(set(summary_paths)):
        value = _read_json(path, root, diagnostics)
        if value is None:
            continue
        required = EXPECTED_TELEMETRY_KEYS
        pipeline, run_id = value.get("pipeline"), value.get("run_id")
        if not required.issubset(value) or not isinstance(pipeline, str) or not isinstance(run_id, str):
            _diagnostic(
                diagnostics, root, path, "incompatible_telemetry",
                "Telemetry summary has an unsupported schema.",
            )
            continue
        if value.get("schema_version") != 1:
            _diagnostic(
                diagnostics, root, path, "incompatible_schema",
                "Telemetry summary schema version is unsupported.",
            )
            continue
        run = get_run(pipeline, run_id)
        run["telemetry"] = _safe_telemetry_summary(value)
        run["status"] = run["telemetry"].get("status") or "unknown"
        telemetry_summary_paths[(pipeline, run_id)] = path
        run["artifact_paths"] = {
            **run.get("artifact_paths", {}),
            "telemetry_summary": _relative(path, root),
        }

    manifest_paths = []
    for directory in (root / "data" / "evaluation_datasets", root / "reports" / "metrics"):
        if directory.exists():
            manifest_paths.extend(directory.rglob("*.manifest.json"))
    for path in sorted(set(manifest_paths)):
        if ".telemetry." in path.name:
            continue
        value = _read_json(path, root, diagnostics)
        if value is None:
            continue
        pipeline, run_id = value.get("pipeline"), value.get("run_id")
        if pipeline not in {"dataset_generation", "evaluation_scoring"}:
            continue
        if not isinstance(run_id, str) or value.get("schema_version") != 1:
            _diagnostic(
                diagnostics, root, path, "incompatible_manifest",
                "Execution manifest has an unsupported schema.",
            )
            continue
        run = get_run(pipeline, run_id)
        run["manifest"] = _safe_manifest(value)
        run["artifact_paths"] = {
            **run.get("artifact_paths", {}),
            "manifest": _relative(path, root),
        }

    scoring_summaries: dict[str, dict[str, Any]] = {}
    score_paths = []
    score_summary_paths = []
    score_dir = root / "reports" / "metrics"
    if score_dir.exists():
        score_summary_paths = [
            path for path in score_dir.rglob("*_summary.json")
            if ".telemetry." not in path.name
        ]
        score_paths = [
            path for path in score_dir.rglob("*.jsonl")
            if ".telemetry." not in path.name and ".partial-" not in path.name
        ]
    for path in sorted(score_summary_paths):
        value = _read_json(path, root, diagnostics)
        if value is None:
            continue
        run_id = value.get("run_id")
        if not isinstance(run_id, str):
            _diagnostic(
                diagnostics, root, path, "incompatible_summary",
                "Scoring summary does not contain a run identifier.",
            )
            continue
        scoring_summaries[run_id] = value
        run = get_run("evaluation_scoring", run_id)
        run["summary"] = _safe_score_summary(value)
        run["status"] = run["summary"].get("status") or run["status"]
        run["artifact_paths"] = {
            **run.get("artifact_paths", {}),
            "scoring_summary": _relative(path, root),
        }

    index_manifests: dict[str, dict[str, Any]] = {}
    index_dir = root / "data"
    if index_dir.exists():
        for path in sorted(index_dir.rglob("index_manifests/*.json")):
            value = _read_json(path, root, diagnostics)
            if value is None:
                continue
            if not _valid_index(value):
                _diagnostic(
                    diagnostics, root, path, "invalid_index_manifest",
                    "Index manifest fingerprint is invalid.",
                )
                continue
            index_manifests[value["index_fingerprint"]] = _safe_index(value)

    score_rows_by_run: dict[str, list[dict[str, Any]]] = {}
    for key, run_obj in list(runs.items()):
        pipeline, run_id = key
        if pipeline != "evaluation_scoring":
            continue
        summary = scoring_summaries.get(run_id, {})
        manifest = run_obj.get("manifest")
        expected_hash = (
            manifest.get("input_dataset_hash") if isinstance(manifest, dict)
            else summary.get("dataset_hash")
        )
        dataset = datasets_by_hash.get(expected_hash) if isinstance(expected_hash, str) else None
        if dataset and isinstance(summary.get("dataset_hash"), str) and (
            summary["dataset_hash"] != dataset["sha256"]
        ):
            _diagnostic(
                diagnostics, root, Path(dataset["path"]), "dataset_hash_mismatch",
                "Scoring summary and dataset hashes do not match.",
            )
            dataset = None
        run_obj["dataset_hash"] = expected_hash
        run_obj["dataset_path"] = dataset["path"] if dataset else None
        run_obj["dataset_provenance"] = dataset.get("provenance") if dataset else None
        if dataset is None:
            run_obj["dataset_provenance_status"] = "unknown"
            diagnostics.append({
                "severity": "warning", "code": "dataset_unavailable", "path": "",
                "message": f"Dataset content could not be joined to scoring run {run_id} by hash.",
            })
        else:
            run_obj["dataset_provenance_status"] = dataset["provenance_status"]
        manifest_ids = set(manifest.get("sample_ids", [])) if isinstance(manifest, dict) else set()
        candidates = [path for path in score_paths if path.stem == run_id]
        score_rows: list[dict[str, Any]] = []
        if len(candidates) == 1:
            rows, complete = _read_jsonl(candidates[0], root, diagnostics)
            ids = [row.get("test_id") for row in rows]
            if len(ids) != len(set(ids)) or (manifest_ids and not set(ids).issubset(manifest_ids)):
                _diagnostic(
                    diagnostics, root, candidates[0], "scoring_rows_mismatch",
                    "Scoring rows contain duplicate or unexpected sample identifiers.",
                )
            else:
                score_rows = rows
                if not complete:
                    run_obj["status"] = "incomplete"
            run_obj["artifact_paths"] = {
                **run_obj.get("artifact_paths", {}),
                "scoring_results": _relative(candidates[0], root),
            }
        elif candidates:
            _diagnostic(
                diagnostics, root, candidates[0], "ambiguous_scoring_rows",
                "Multiple scoring result files matched this run; rows were not joined.",
            )
        else:
            diagnostics.append({
                "severity": "warning", "code": "missing_scoring_rows", "path": "",
                "message": f"Scoring result rows are unavailable for run {run_id}.",
            })
        score_rows_by_run[run_id] = score_rows
        run_obj["scores"] = _safe_scores(summary.get("aggregate_scores"))
        run_obj["duration_seconds"] = summary.get("duration_seconds")
        run_obj["sample_ids"] = sorted(manifest_ids or {
            row.get("test_id") for row in score_rows if isinstance(row.get("test_id"), str)
        })

    for (pipeline, run_id), events in telemetry_events.items():
        run = get_run(pipeline, run_id)
        run["telemetry_events"] = events
        if not event_completeness.get((pipeline, run_id), False):
            run["event_history_complete"] = False
            if isinstance(run.get("telemetry"), dict):
                run["telemetry"]["history_complete"] = False
        else:
            run["event_history_complete"] = True
        if run.get("telemetry") is None:
            diagnostics.append({
                "severity": "warning",
                "code": "missing_telemetry_summary",
                "path": "",
                "message": f"Telemetry summary is unavailable for {pipeline} run {run_id}.",
            })

    for key, summary_path in telemetry_summary_paths.items():
        if key in telemetry_events:
            continue
        pipeline, run_id = key
        run = get_run(pipeline, run_id)
        run["event_history_complete"] = False
        if isinstance(run.get("telemetry"), dict):
            run["telemetry"]["history_complete"] = False
        event_name = summary_path.name.replace(".summary.json", ".jsonl")
        expected_event_path = summary_path.with_name(event_name)
        _diagnostic(
            diagnostics, root, expected_event_path, "missing_telemetry_events",
            "Telemetry event history is unavailable; aggregate summary retained as recorded.",
        )

    for dataset in datasets:
        provenance = dataset.get("provenance")
        if not provenance:
            continue
        generation_run_id = provenance["generation_run_id"]
        generation = get_run("dataset_generation", generation_run_id)
        generation["dataset_hash"] = dataset["sha256"]
        generation["dataset_path"] = dataset["path"]
        generation["dataset_provenance"] = provenance
        generation["dataset_provenance_status"] = "verified"
        generation["index"] = provenance["index"]
        generation["linked_runs"] = {
            "generation": generation_run_id,
            "ingestion": provenance["index"].get("ingestion_run_id"),
        }
        generation["sample_ids"] = sorted(
            row["test_id"] for row in dataset["samples"] if isinstance(row.get("test_id"), str)
        )
        generation_manifest = generation.get("manifest")
        source_hash = (
            generation_manifest.get("input_dataset_hash")
            if isinstance(generation_manifest, dict) else None
        )
        source_dataset = datasets_by_hash.get(source_hash) if isinstance(source_hash, str) else None
        generation["source_dataset_hash"] = source_hash
        generation["source_dataset_path"] = source_dataset["path"] if source_dataset else None

    for (pipeline, run_id), run in list(runs.items()):
        if pipeline not in {"dataset_generation", "evaluation_scoring"}:
            continue
        telemetry = run.get("telemetry") or {}
        events = run.get("telemetry_events", [])
        calls = _logical_calls(telemetry, events)
        run["logical_calls"] = calls
        if pipeline == "evaluation_scoring":
            run["samples"] = _sample_records(
                datasets_by_hash.get(run.get("dataset_hash")),
                score_rows_by_run.get(run_id, []),
                telemetry,
                calls,
            )
        else:
            dataset = next(
                (item for item in datasets if item.get("sha256") == run.get("dataset_hash")),
                None,
            )
            run["samples"] = _sample_records(dataset, [], telemetry, calls)

    for (pipeline, run_id), run in list(runs.items()):
        if pipeline != "evaluation_scoring":
            continue
        provenance = run.get("dataset_provenance")
        index = provenance.get("index") if isinstance(provenance, dict) else None
        if not _valid_index(index):
            run["index"] = None
            run["dataset_provenance_status"] = "unknown"
            run["linked_runs"] = {"generation": None, "ingestion": None}
            continue
        run["index"] = index
        generation_id = provenance.get("generation_run_id")
        ingestion_id = index.get("ingestion_run_id")
        run["linked_runs"] = {
            "generation": generation_id,
            "ingestion": ingestion_id,
        }
        ingestion = runs.get(("ingestion", ingestion_id))
        generation = runs.get(("dataset_generation", generation_id))
        end_to_end = [run]
        if generation:
            end_to_end.append(generation)
        if ingestion:
            end_to_end.append(ingestion)
        all_costs_complete = all(
            isinstance(item.get("telemetry"), dict)
            and item["telemetry"].get("totals", {}).get("cost_complete") is True
            for item in end_to_end
        )
        try:
            end_cost = str(sum(
                (
                    Decimal(item["telemetry"]["totals"]["cost_usd"])
                    for item in end_to_end
                ),
                Decimal(0),
            )) if all_costs_complete else None
        except (InvalidOperation, KeyError, TypeError):
            end_cost = None
            all_costs_complete = False
        run["cost_scope"] = {
            "evaluation_cost_usd": run.get("telemetry", {}).get("totals", {}).get("cost_usd"),
            "end_to_end_cost_usd": end_cost,
            "end_to_end_cost_complete": all_costs_complete,
            "linked_cost_run_ids": [item["run_id"] for item in end_to_end],
        }

    known_quality_artifacts = []
    quality_results = []
    quality_dir = root / "quality_gates"
    if quality_dir.exists():
        for path in sorted(quality_dir.rglob("*.json")):
            if not path.is_file():
                continue
            known_quality_artifacts.append(_relative(path, root))
            raw = _read_json(path, root, diagnostics)
            if raw is None:
                continue
            projected = _safe_quality_gate_result(raw)
            if projected is None:
                _diagnostic(
                    diagnostics, root, path, "incompatible_quality_gate",
                    "Quality-gate artifact is not a supported safe result.",
                )
                continue
            projected["artifact_path"] = _relative(path, root)
            quality_results.append(projected)

    judge_comparisons = []
    comparison_dir = root / "reports" / "metrics" / "judge_comparisons"
    if comparison_dir.exists():
        for path in sorted(comparison_dir.rglob("*.json")):
            if not path.is_file():
                continue
            raw = _read_json(path, root, diagnostics)
            if raw is None:
                continue
            projected = _safe_judge_comparison(raw)
            if projected is None:
                _diagnostic(
                    diagnostics, root, path, "incompatible_judge_comparison",
                    "Judge-comparison artifact is not a supported safe result.",
                )
                continue
            projected["artifact_path"] = _relative(path, root)
            judge_comparisons.append(projected)
    experiment_comparisons = []
    experiment_comparison_dir = root / "reports" / "metrics" / "experiment_comparisons"
    if experiment_comparison_dir.exists():
        for path in sorted(experiment_comparison_dir.rglob("*.json")):
            if not path.is_file():
                continue
            raw = _read_json(path, root, diagnostics)
            if raw is None:
                continue
            projected = _safe_experiment_comparison(raw)
            if projected is None:
                _diagnostic(
                    diagnostics, root, path, "incompatible_experiment_comparison",
                    "Experiment-comparison artifact is not a supported safe result.",
                )
                continue
            projected["artifact_path"] = _relative(path, root)
            experiment_comparisons.append(projected)
    data = {
        "schema_version": SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "pricing": _read_pricing(root, diagnostics),
        "datasets": datasets,
        "index_manifests": list(index_manifests.values()),
        "runs": sorted(
            runs.values(),
            key=lambda item: (item["pipeline"], item["run_id"]),
        ),
        "quality_gates": {
            "configured": bool(known_quality_artifacts),
            "artifacts": known_quality_artifacts,
            "results": quality_results,
        },
        "judge_comparisons": judge_comparisons,
        "experiment_comparisons": experiment_comparisons,
        "diagnostics": diagnostics,
    }
    return data


def export_dashboard_data(repo_root: Path, output_path: Path) -> dict[str, Any]:
    data = build_dashboard_data(repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    logger.info("Exported dashboard schema v%d", SCHEMA_VERSION)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "dashboard" / "public" / "data"
        / "dashboard.v1.json",
    )
    arguments = parser.parse_args()
    data = export_dashboard_data(arguments.repo, arguments.output)
    print(
        f"Exported {len(data['runs'])} runs and {len(data['datasets'])} datasets "
        f"to {arguments.output}"
    )
    if data["diagnostics"]:
        print(f"Artifact diagnostics: {len(data['diagnostics'])} warning(s)")


if __name__ == "__main__":
    main()
