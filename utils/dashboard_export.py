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
    quality_dir = root / "quality_gates"
    if quality_dir.exists():
        known_quality_artifacts = [
            _relative(path, root) for path in quality_dir.rglob("*.json")
            if path.is_file()
        ]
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
        },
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
