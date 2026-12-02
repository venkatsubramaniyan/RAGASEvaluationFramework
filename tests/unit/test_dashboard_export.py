import hashlib
import json
from pathlib import Path

from utils.dashboard_export import build_dashboard_data, export_dashboard_data


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def _digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _totals(cost: str | None, *, complete: bool = True) -> dict:
    return {
        "logical_llm_calls": 1,
        "embedding_calls": 0,
        "http_attempts": 1,
        "http_retries": 0,
        "structured_output_retries": 0,
        "input_tokens": 10,
        "output_tokens": 2,
        "total_tokens": 12,
        "cached_input_tokens": 0,
        "reasoning_tokens": 0,
        "usage_complete": complete,
        "cached_input_complete": complete,
        "reasoning_complete": complete,
        "known_cost_usd": cost or "0",
        "cost_usd": cost,
        "cost_complete": cost is not None,
        "http_duration_seconds": 0.2,
        "rate_limiter_wait_seconds": 0.01,
    }


def _seed_artifacts(
    root: Path, *, evaluation_cost: str | None = "0.30", history_complete: bool = True,
) -> tuple[str, str]:
    dataset_dir = root / "data" / "evaluation_datasets"
    records_path = dataset_dir / "generation" / "gen-1.jsonl"
    record = {
        "test_id": "sample-1",
        "user_input": "Question?",
        "reference": "Expected answer",
        "reference_contexts": ["Reference context"],
        "source": {"document": "policy.pdf", "pages": [2]},
        "category": "coverage",
        "scenario_type": "direct",
        "severity": "high",
        "split": "development",
        "response": "Generated answer",
        "retrieved_contexts": ["Retrieved context"],
        "retrieved_chunk_ids": ["chunk-1"],
    }
    _write_jsonl(records_path, [record])
    dataset_hash = hashlib.sha256(records_path.read_bytes()).hexdigest()
    source_path = dataset_dir / "input" / "source.jsonl"
    _write_jsonl(source_path, [{
        "test_id": "input-sample",
        "user_input": "Source question",
        "reference": "Source answer",
    }])
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    index = {
        "schema_version": 1,
        "collection_name": "collection-1",
        "collection_id": "collection-id-1",
        "source_documents": [{"name": "policy.pdf", "sha256": "a" * 64}],
        "embedding_model": "text-embedding-3-small",
        "embedding_dimensions": 1536,
        "chunking": {"chunk_size": 500, "chunk_overlap": 50, "encoding": "cl100k_base"},
        "distance_metric": "cosine",
        "indexed_chunk_count": 1,
        "indexed_content_sha256": "b" * 64,
        "created_at": "2026-01-01T00:00:00Z",
        "ingestion_run_id": "ingest-1",
    }
    index["index_fingerprint"] = _digest({
        key: value for key, value in index.items()
        if key not in {"created_at", "ingestion_run_id", "index_fingerprint"}
    })
    provenance = {
        "schema_version": 1,
        "dataset_sha256": dataset_hash,
        "generation_run_id": "gen-1",
        "index": index,
        "retrieved_chunks": {"chunk-1": {"document": "policy.pdf", "page_number": 2}},
    }
    _write_json(records_path.with_name("gen-1.provenance.json"), provenance)
    _write_json(
        records_path.with_name("gen-1.manifest.json"),
        {
            "schema_version": 1,
            "run_id": "gen-1",
            "pipeline": "dataset_generation",
            "input_dataset_hash": source_hash,
            "sample_ids": ["sample-1"],
            "split": "development",
            "models": {"embedding": "text-embedding-3-small", "generation": "gpt-4o-mini"},
            "rag": {
                "chunking": index["chunking"],
                "retrieval": {"top_k": 3},
                "vector_collection": {
                    "collection_name": "collection-1",
                    "distance_metric": "cosine",
                    "index_fingerprint": index["index_fingerprint"],
                    "persist_directory": "C:\\private\\path",
                },
                "prompt_hash": "not-needed",
            },
        },
    )
    index_path = (
        root / "data" / "vector_store" / "index_manifests" / "index.json"
    )
    _write_json(index_path, index)
    score_dir = root / "reports" / "metrics" / "score"
    _write_json(
        score_dir / "score-1.manifest.json",
        {
            "schema_version": 1,
            "run_id": "score-1",
            "pipeline": "evaluation_scoring",
            "input_dataset_hash": dataset_hash,
            "sample_ids": ["sample-1"],
            "models": {"judge": "gpt-4o", "embedding": "text-embedding-3-small"},
            "metrics": ["faithfulness"],
            "dataset_provenance": {
                "generation_run_id": "gen-1",
                "index_fingerprint": index["index_fingerprint"],
                "provenance_sha256": "d" * 64,
            },
        },
    )
    _write_json(
        score_dir / "score-1_summary.json",
        {
            "run_id": "score-1",
            "status": "completed",
            "judge_model": "gpt-4o",
            "embedding_model": "text-embedding-3-small",
            "dataset_hash": dataset_hash,
            "total_samples": 1,
            "evaluated_samples": 1,
            "failed_samples": 0,
            "failed_test_ids": [],
            "metrics": ["faithfulness"],
            "aggregate_scores": {"faithfulness": 0.8},
            "aggregate_scope": "completed_samples_only",
            "duration_seconds": 0.5,
            "input_dataset": "C:\\private\\path",
            "exception": "NEVER_EXPORT_ME",
        },
    )
    _write_jsonl(
        score_dir / "score-1.jsonl",
        [{
            "test_id": "sample-1",
            "status": "completed",
            "scores": {"faithfulness": 0.8},
            "duration_seconds": 0.4,
        }],
    )
    _write_json(root / "config" / "model_pricing.yaml", {
        "version": "unit", "currency": "USD", "models": {},
    })
    run_specs = [
        ("ingestion", "ingest-1", "0.10", None, None),
        ("dataset_generation", "gen-1", "0.20", "sample-1", None),
        ("evaluation_scoring", "score-1", evaluation_cost, "sample-1", "faithfulness"),
    ]
    for pipeline, run_id, cost, sample_id, metric in run_specs:
        summary_path = (
            root / "logs" / "telemetry" / f"{run_id}.summary.json"
            if pipeline == "ingestion"
            else (
                dataset_dir / "generation" / f"{run_id}.telemetry.summary.json"
                if pipeline == "dataset_generation"
                else score_dir / f"{run_id}.telemetry.summary.json"
            )
        )
        totals = _totals(cost)
        if pipeline == "ingestion":
            totals.update({"logical_llm_calls": 0, "embedding_calls": 1})
        samples = {}
        metrics = {}
        if sample_id:
            samples[sample_id] = {
                "totals": totals,
                "executions": [{
                    "event": "sample", "sample_id": sample_id, "status": "completed",
                    "duration_seconds": 0.4, "totals": totals,
                }],
                "metrics": {},
                "components": {},
            }
            if metric:
                metric_totals = dict(totals)
                samples[sample_id]["metrics"][metric] = {
                    "totals": metric_totals,
                    "executions": [{
                        "event": "metric", "sample_id": sample_id, "metric": metric,
                        "status": "completed", "duration_seconds": 0.3, "totals": metric_totals,
                    }],
                }
                metrics[metric] = {
                    "totals": metric_totals,
                    "executions": samples[sample_id]["metrics"][metric]["executions"],
                }
        attempt = {
            "event": "http_attempt",
            "event_id": f"event-{run_id}",
            "pipeline": pipeline,
            "run_id": run_id,
            "execution_id": f"execution-{run_id}",
            "sample_id": sample_id,
            "metric": metric,
            "model": "gpt-4o",
            "endpoint": "/chat/completions",
            "operation": "judge",
            "component": "judge",
            "logical_call_id": f"call-{run_id}",
            "http_attempt_id": f"attempt-{run_id}",
            "status_code": 200,
            "sdk_retry_index": 0,
            "duration_seconds": 0.2,
            "rate_limiter_wait_seconds": 0.01,
            "provider_request_id": "req_" + "a" * 32,
            "usage": {
                "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
                "cached_input_tokens": 0, "reasoning_tokens": 0,
            },
            "cost": cost,
            "pricing_id": "e" * 64,
            "request_payload": "API_KEY_SHOULD_NOT_APPEAR",
        }
        summary = {
            "schema_version": 1,
            "pipeline": pipeline,
            "run_id": run_id,
            "execution_id": f"execution-{run_id}",
            "status": "completed",
            "currency": "USD",
            "pricing_id": "e" * 64,
            "history_complete": history_complete,
            "totals": totals,
            "models": {"gpt-4o": totals},
            "samples": samples,
            "metrics": metrics,
            "components": {},
            "executions": {
                f"execution-{run_id}": {
                    "started_at": "2026-01-01T00:00:00Z",
                    "resumed": False,
                    "status": "completed",
                    "totals": totals,
                },
            },
            "logical_calls": {f"call-{run_id}": [f"attempt-{run_id}"]},
            "http_attempts": [attempt],
            "secret_extension": "API_KEY_SHOULD_NOT_APPEAR",
        }
        summary["models"]["sk-live-SYNTHETIC_KEY"] = totals
        summary["metrics"]["api_key"] = {"totals": totals, "executions": []}
        _write_json(summary_path, summary)
        event_path = (
            root / "logs" / "telemetry" / f"{run_id}.jsonl"
            if pipeline == "ingestion"
            else (
                dataset_dir / "generation" / f"{run_id}.telemetry.jsonl"
                if pipeline == "dataset_generation"
                else score_dir / f"{run_id}.telemetry.jsonl"
            )
        )
        events = [{
            "event": "logical_call_started",
            "pipeline": pipeline,
            "run_id": run_id,
            "execution_id": f"execution-{run_id}",
            "logical_call_id": f"call-{run_id}",
            "sample_id": sample_id,
            "metric": metric,
            "component": "judge",
            "operation": "judge",
        }, attempt, {
            "event": "logical_call_finished",
            "pipeline": pipeline,
            "run_id": run_id,
            "execution_id": f"execution-{run_id}",
            "logical_call_id": f"call-{run_id}",
            "sample_id": sample_id,
            "metric": metric,
            "status": "completed",
            "duration_seconds": 0.25,
            "exception_message": "API_KEY_SHOULD_NOT_APPEAR",
        }]
        _write_jsonl(event_path, events)
    return dataset_hash, index["index_fingerprint"]


def test_export_joins_dataset_provenance_calls_and_costs_by_hash(tmp_path):
    dataset_hash, fingerprint = _seed_artifacts(tmp_path)

    data = build_dashboard_data(tmp_path)

    scoring = next(run for run in data["runs"] if run["run_id"] == "score-1")
    assert scoring["dataset_hash"] == dataset_hash
    assert scoring["dataset_provenance_status"] == "verified"
    assert scoring["index"]["index_fingerprint"] == fingerprint
    assert scoring["index"]["indexed_chunk_count"] == 1
    assert scoring["linked_runs"] == {"generation": "gen-1", "ingestion": "ingest-1"}
    assert scoring["cost_scope"] == {
        "evaluation_cost_usd": "0.30",
        "end_to_end_cost_usd": "0.60",
        "end_to_end_cost_complete": True,
        "linked_cost_run_ids": ["score-1", "gen-1", "ingest-1"],
    }
    sample = scoring["samples"][0]
    assert sample["sample_id"] == "sample-1"
    assert sample["user_input"] == "Question?"
    assert sample["scores"] == {"faithfulness": 0.8}
    assert sample["retrieved_contexts"][0]["source"]["page_number"] == 2
    generation = next(run for run in data["runs"] if run["run_id"] == "gen-1")
    assert generation["source_dataset_hash"]
    assert generation["source_dataset_path"] == "data/evaluation_datasets/input/source.jsonl"
    metric = sample["metrics"]["faithfulness"]
    assert metric["totals"]["total_tokens"] == 12
    assert len(metric["logical_calls"]) == 1
    assert metric["logical_calls"][0]["http_attempt_count"] == 1
    serialized = json.dumps(data)
    assert "API_KEY_SHOULD_NOT_APPEAR" not in serialized
    assert "sk-live-SYNTHETIC_KEY" not in serialized
    assert '"api_key"' not in serialized
    assert "private\\\\path" not in serialized


def test_export_marks_missing_event_history_incomplete_and_keeps_safe_identifiers(tmp_path):
    _seed_artifacts(tmp_path)
    event_path = (
        tmp_path / "reports" / "metrics" / "score" / "score-1.telemetry.jsonl"
    )
    event_path.unlink()

    data = build_dashboard_data(tmp_path)

    scoring = next(run for run in data["runs"] if run["run_id"] == "score-1")
    assert scoring["event_history_complete"] is False
    assert scoring["telemetry"]["history_complete"] is False
    assert scoring["telemetry"]["totals"]["cost_usd"] == "0.30"
    assert any(item["code"] == "missing_telemetry_events" for item in data["diagnostics"])


def test_export_handles_malformed_nested_telemetry_shapes(tmp_path):
    _seed_artifacts(tmp_path)
    summary_path = (
        tmp_path / "reports" / "metrics" / "score" / "score-1.telemetry.summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["metrics"] = {"faithfulness": {"totals": None, "executions": None}, "api_key": None}
    summary["samples"]["sample-1"]["metrics"] = None
    summary["samples"]["sample-1"]["components"] = None
    summary["samples"]["sample-1"]["executions"] = None
    summary["executions"]["execution-score-1"]["status"] = {"secret": "not exported"}
    _write_json(summary_path, summary)

    data = build_dashboard_data(tmp_path)

    scoring = next(run for run in data["runs"] if run["run_id"] == "score-1")
    assert set(scoring["telemetry"]["metrics"]) == {"faithfulness"}
    assert scoring["telemetry"]["samples"]["sample-1"]["metrics"] == {}
    assert scoring["telemetry"]["executions"]["execution-score-1"]["status"] is None


def test_export_marks_incomplete_and_malformed_artifacts_without_fabrication(tmp_path):
    _seed_artifacts(tmp_path)
    telemetry_path = (
        tmp_path / "reports" / "metrics" / "score" / "score-1.telemetry.jsonl"
    )
    with telemetry_path.open("a", encoding="utf-8") as file:
        file.write('{"event":"truncated')

    data = build_dashboard_data(tmp_path)
    scoring = next(run for run in data["runs"] if run["run_id"] == "score-1")
    assert scoring["event_history_complete"] is False
    assert scoring["telemetry"]["history_complete"] is False
    assert any(item["code"] == "malformed_jsonl" for item in data["diagnostics"])


def test_export_keeps_unknown_cost_unknown_and_preserves_resumed_attempts(tmp_path):
    _seed_artifacts(tmp_path, evaluation_cost=None)
    summary_path = (
        tmp_path / "reports" / "metrics" / "score" / "score-1.telemetry.summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["executions"]["execution-resume"] = {
        "started_at": "2026-01-02T00:00:00Z",
        "resumed": True,
        "status": "completed",
        "totals": _totals("0"),
    }
    summary["totals"]["input_tokens"] = 0
    summary["totals"]["output_tokens"] = 0
    summary["totals"]["total_tokens"] = 0
    summary["totals"]["usage_complete"] = True
    summary["totals"]["cost_usd"] = None
    summary["totals"]["cost_complete"] = False
    _write_json(summary_path, summary)

    data = build_dashboard_data(tmp_path)
    scoring = next(run for run in data["runs"] if run["run_id"] == "score-1")
    assert scoring["telemetry"]["totals"]["input_tokens"] == 0
    assert scoring["telemetry"]["totals"]["usage_complete"] is True
    assert scoring["telemetry"]["totals"]["cost_usd"] is None
    assert scoring["telemetry"]["totals"]["cost_complete"] is False
    assert scoring["telemetry"]["executions"]["execution-resume"]["resumed"] is True
    assert scoring["cost_scope"]["end_to_end_cost_usd"] is None
    assert scoring["cost_scope"]["end_to_end_cost_complete"] is False


def test_export_rejects_hash_mismatch_and_handles_malformed_inputs(tmp_path):
    _seed_artifacts(tmp_path)
    manifest_path = (
        tmp_path / "reports" / "metrics" / "score" / "score-1.manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["input_dataset_hash"] = "f" * 64
    _write_json(manifest_path, manifest)
    bad = tmp_path / "data" / "evaluation_datasets" / "broken.jsonl"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text('{"truncated":', encoding="utf-8")
    incompatible = tmp_path / "reports" / "metrics" / "score" / "bad.telemetry.summary.json"
    _write_json(incompatible, {
        "schema_version": 99,
        "pipeline": "evaluation_scoring",
        "run_id": "bad",
        "status": "completed",
        "history_complete": True,
        "totals": {},
        "models": {},
        "samples": {},
        "metrics": {},
        "components": {},
        "executions": {},
        "logical_calls": {},
        "http_attempts": [],
    })

    data = build_dashboard_data(tmp_path)
    scoring = next(run for run in data["runs"] if run["run_id"] == "score-1")
    assert scoring["dataset_provenance_status"] == "unknown"
    assert scoring["samples"][0]["dataset_joined"] is False
    assert scoring["samples"][0]["user_input"] is None
    codes = {item["code"] for item in data["diagnostics"]}
    assert {"dataset_unavailable", "malformed_jsonl", "incompatible_schema"} <= codes


def test_export_writes_versioned_json_atomically(tmp_path):
    _seed_artifacts(tmp_path)
    output = tmp_path / "dashboard" / "public" / "data" / "dashboard.v1.json"

    exported = export_dashboard_data(tmp_path, output)

    assert json.loads(output.read_text(encoding="utf-8"))["schema_version"] == 1
    assert exported["schema_version"] == 1
    assert list(output.parent.iterdir()) == [output]


def test_experiment_comparison_export_is_sanitized_and_compatible(tmp_path):
    metrics = (
        "context_precision", "context_recall", "faithfulness",
        "answer_relevancy", "answer_correctness",
    )
    metric_summary = {
        "paired_sample_count": 1,
        "baseline_paired_mean": 0.9,
        "experiment_paired_mean": 0.7,
        "mean_delta": -0.2,
        "improvements": 0,
        "regressions": 1,
        "unchanged": 0,
        "delta_status": "comparable",
    }

    def index(chunk_size: int, name: str) -> dict:
        return {
            "collection_name": name,
            "collection_id": f"collection-{name}",
            "persist_directory": "C:\\private\\API_KEY_SHOULD_NOT_EXPORT",
            "index_fingerprint": "a" * 64 if chunk_size == 500 else "b" * 64,
            "indexed_content_sha256": "c" * 64,
            "indexed_chunk_count": 1,
            "source_documents": [{"name": "policy.pdf", "sha256": "d" * 64}],
            "embedding_model": "text-embedding-3-small",
            "embedding_dimensions": 1536,
            "chunking": {
                "chunk_size": chunk_size,
                "chunk_overlap": 100,
                "encoding": "cl100k_base",
            },
            "distance_metric": "cosine",
            "ingestion_run_id": f"ingest-{name}",
            "retrieval_top_k": 3,
        }

    def telemetry(cost: str) -> dict:
        return {
            "artifact_status": "available",
            "status": "completed",
            "history_complete": True,
            "totals": _totals(cost),
            "execution_duration_seconds": 1.5,
            "sample_latency_seconds": {
                "sample_count": 1, "mean": 1.5, "p50": 1.5, "p95": 1.5, "maximum": 1.5,
            },
            "events_status": "available",
        }

    def generation(run_id: str, dataset_hash: str, fingerprint: str) -> dict:
        return {
            "run_id": run_id,
            "dataset_hash": dataset_hash,
            "sample_count": 1,
            "provenance_sha256": "e" * 64,
            "index_fingerprint": fingerprint,
            "telemetry": telemetry("0.20"),
        }

    def scoring(run_id: str) -> dict:
        return {
            "run_id": run_id,
            "model": "gpt-4o",
            "status": "completed",
            "complete": True,
            "summary_status": "consistent",
            "results_status": "available",
            "completed_samples": 1,
            "failed_samples": 0,
            "missing_samples": 0,
            "duration_seconds": 2.0,
            "aggregate_scores": {metric: 0.7 for metric in metrics},
            "telemetry": telemetry("0.30"),
        }

    change = {
        "baseline_score": 0.9,
        "experiment_score": 0.7,
        "delta": -0.2,
        "status": "regressed",
    }
    report = {
        "schema_version": 1,
        "artifact_type": "experiment_comparison",
        "experiment_id": "r8-synthetic",
        "created_at": "2026-12-02T00:00:00Z",
        "comparison_status": "complete",
        "experiment_type": "chunking",
        "dataset": {
            "split": "development",
            "sample_count": 1,
            "golden_dataset_sha256": "1" * 64,
            "baseline_dataset_sha256": "2" * 64,
            "experiment_dataset_sha256": "3" * 64,
            "paired_sample_count": 1,
        },
        "metric_order": list(metrics),
        "configuration": {
            side: {
                "chunking": {
                    "chunk_size": size,
                    "chunk_overlap": 100,
                    "encoding": "cl100k_base",
                },
                "retrieval_top_k": 3,
                "generation_max_output_tokens": 1200,
                "generation_prompt_sha256": "f" * 64,
            }
            for side, size in (("baseline", 500), ("experiment", 1000))
        },
        "index_strategy": "new_isolated_index",
        "indexes": {"baseline": index(500, "base"), "experiment": index(1000, "exp")},
        "runs": {
            "baseline_generation": generation("base-gen", "2" * 64, "a" * 64),
            "experiment_generation": generation("exp-gen", "3" * 64, "b" * 64),
            "baseline_scoring": scoring("base-score"),
            "experiment_scoring": scoring("exp-score"),
        },
        "aggregate_metrics": {metric: metric_summary for metric in metrics},
        "critical_scenarios": {
            "sample_count": 1,
            "regressed_sample_ids": ["INS_022"],
            "improved_sample_ids": [],
            "mixed_change_sample_ids": [],
            "metrics": {metric: metric_summary for metric in metrics},
        },
        "per_sample": [{
            "sample_id": "INS_022",
            "category": "coverage",
            "scenario_type": "policy",
            "severity": "critical",
            "baseline_scored": True,
            "experiment_scored": True,
            "metrics": {metric: change for metric in metrics},
            "critical_regressed": True,
            "response_changed": True,
            "baseline_response_sha256": "4" * 64,
            "experiment_response_sha256": "5" * 64,
            "retrieved_contexts_changed": True,
            "baseline_context_count": 3,
            "experiment_context_count": 3,
            "added_context_sha256": [],
            "removed_context_sha256": [],
            "added_chunk_ids": [],
            "removed_chunk_ids": [],
            "response": "PRIVATE_GENERATED_ANSWER",
            "retrieved_contexts": ["PRIVATE_RETRIEVED_CONTEXT"],
        }],
        "resources": {
            side: {
                component: telemetry("0.1")
                for component in ("index_ingestion", "generation", "evaluation")
            }
            for side in ("baseline", "experiment")
        },
        "costs": {
            "baseline": {
                "index_ingestion": {"cost_usd": "0.10", "cost_complete": True},
                "generation": {"cost_usd": "0.20", "cost_complete": True},
                "evaluation": {"cost_usd": "0.30", "cost_complete": True},
                "end_to_end_cost_usd": "0.60",
                "end_to_end_cost_complete": True,
            },
            "experiment": {
                "index_ingestion": {"cost_usd": "0.10", "cost_complete": True},
                "generation": {"cost_usd": "0.20", "cost_complete": True},
                "evaluation": {"cost_usd": "0.30", "cost_complete": True},
                "end_to_end_cost_usd": "0.60",
                "end_to_end_cost_complete": True,
                "incremental_cost_usd": "0.60",
                "incremental_cost_complete": True,
                "index_reused": False,
            },
        },
    }
    artifact = (
        tmp_path / "reports" / "metrics" / "experiment_comparisons" / "r8.json"
    )
    _write_json(artifact, report)

    data = build_dashboard_data(tmp_path)

    assert len(data["experiment_comparisons"]) == 1
    exported = data["experiment_comparisons"][0]
    assert exported["aggregate_metrics"]["faithfulness"]["mean_delta"] == -0.2
    assert exported["critical_scenarios"]["regressed_sample_ids"] == ["INS_022"]
    assert exported["resources"]["experiment"]["generation"]["totals"]["total_tokens"] == 12
    assert exported["costs"]["experiment"]["incremental_cost_usd"] == "0.60"
    serialized = json.dumps(exported)
    assert "PRIVATE_GENERATED_ANSWER" not in serialized
    assert "PRIVATE_RETRIEVED_CONTEXT" not in serialized
    assert "API_KEY_SHOULD_NOT_EXPORT" not in serialized
