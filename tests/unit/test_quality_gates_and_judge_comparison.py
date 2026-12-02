import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.comparison_schemas import JudgeComparisonConfig
from config.quality_gate_schemas import QUALITY_METRICS, QualityGateConfig
from config.schemas import (
    DatasetSettings,
    EvaluationConfig,
    EvaluationGenerationConfig,
    RAGConfig,
)
from evaluation.schemas import EvaluationSample, GoldenSample
from utils.dataset_provenance import (
    provenance_identity,
    read_provenance,
    write_provenance,
)
from utils.dashboard_export import build_dashboard_data
from utils.index_manifest import IndexManifest, _index_identity
from utils.judge_comparison import build_judge_comparison
from utils.quality_gates import build_quality_gate_result
from utils.validate_development_run import (
    EXPECTED_EMBEDDING_MODEL,
    EXPECTED_GENERATION_MODEL,
    validate_generation_artifacts,
)


GENERATION_RUN_ID = "generation-r5"
HOLDOUT_GENERATION_RUN_ID = "generation-holdout"
GPT4O_RUN_ID = "score-gpt4o"
GPT5_RUN_ID = "score-gpt5"
METRICS = list(QUALITY_METRICS)


@pytest.mark.unit
def test_prepared_r5_configs_are_isolated_and_use_identical_judge_inputs():
    from utils.config_loader import load_config

    rag = load_config("config/rag-r5-development.yaml", RAGConfig)
    generation = load_config(
        "config/evaluation-r5-development-generation.yaml", EvaluationConfig
    )
    gpt4o = load_config(
        "config/evaluation-r5-development-gpt4o.yaml", EvaluationConfig
    )
    gpt5 = load_config(
        "config/evaluation-r5-development-gpt5.yaml", EvaluationConfig
    )
    comparison = load_config(
        "config/judge-comparison-r5-development.yaml", JudgeComparisonConfig
    )
    gates = load_config(
        "config/quality-gates-r5-development.yaml", QualityGateConfig
    )

    assert (rag.chunking.chunk_size, rag.chunking.chunk_overlap, rag.retrieval.top_k) == (
        500, 100, 3,
    )
    assert rag.vector_store.collection_name == "insurance_policies_r5_dev_500"
    assert rag.vector_store.persist_directory != "data/vector_store"
    assert generation.generation.split == "development"
    assert generation.generation.sample_limit is None
    assert generation.generation.resume is False
    assert gpt4o.scoring.input_path == gpt5.scoring.input_path
    assert gpt4o.scoring.metrics == gpt5.scoring.metrics == METRICS
    assert gpt4o.scoring.run_id != gpt5.scoring.run_id
    assert gpt4o.scoring.resume is False
    assert gpt5.scoring.resume is True
    assert gpt4o.scoring.judge_max_completion_tokens is None
    assert gpt5.scoring.judge_max_completion_tokens == 4096
    assert comparison.dataset_path == gpt4o.scoring.input_path
    assert gates.dataset_split == "development"
    assert gates.enforcement_enabled is False


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")


def _scores(value: float) -> dict:
    return {metric: value for metric in METRICS}


def _samples(count: int = 2, split: str = "development") -> list[EvaluationSample]:
    records = []
    for index in range(count):
        sample_id = (
            "sample-critical" if index == 0
            else "sample-high" if index == 1
            else f"sample-{index + 1}"
        )
        severity = "critical" if index == 0 else "high"
        records.append(EvaluationSample.model_validate({
            "test_id": sample_id,
            "user_input": "Synthetic question",
            "reference": "Synthetic reference",
            "reference_contexts": ["Synthetic reference context"],
            "source": {
                "document": "synthetic.pdf",
                "uin": "SYNTHETIC",
                "pages": [1],
                "clauses": "1",
            },
            "category": "coverage",
            "scenario_type": "conditions",
            "severity": severity,
            "split": split,
            "response": "Synthetic answer",
            "retrieved_contexts": [
                f"Synthetic retrieved context {position}" for position in range(3)
            ],
            "retrieved_chunk_ids": [
                f"chunk-{sample_id}-{position}" for position in range(3)
            ],
        }))
    return records


def _write_dataset(
    root: Path,
    sample_count: int = 2,
    split: str = "development",
    run_id: str = GENERATION_RUN_ID,
):
    samples = _samples(sample_count, split)
    dataset_path = root / "data" / (
        "r5-development.jsonl" if split == "development" else f"{run_id}.jsonl"
    )
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(
        "".join(sample.model_dump_json() + "\n" for sample in samples),
        encoding="utf-8",
    )
    index = {
        "schema_version": 1,
        "collection_name": "synthetic-r5",
        "collection_id": "synthetic-collection",
        "source_documents": [{"name": "synthetic.pdf", "sha256": "a" * 64}],
        "embedding_model": "text-embedding-3-small",
        "embedding_dimensions": 1536,
        "chunking": {"chunk_size": 500, "chunk_overlap": 100, "encoding": "cl100k_base"},
        "distance_metric": "cosine",
        "indexed_chunk_count": sample_count,
        "indexed_content_sha256": "b" * 64,
        "index_fingerprint": "",
        "created_at": "2026-12-01T00:00:00Z",
        "ingestion_run_id": "ingestion-r5",
    }
    index["index_fingerprint"] = _index_identity(index)
    index_manifest = IndexManifest.model_validate(index)
    sources = {}
    completed = {}
    for sample in samples:
        for chunk_id in sample.retrieved_chunk_ids:
            sources[chunk_id] = {"document": "synthetic.pdf", "page_number": 1}
        completed[sample.test_id] = {
            "retrieved_chunk_ids": sample.retrieved_chunk_ids
        }
    write_provenance(
        dataset_path, run_id, index_manifest, sources, completed
    )
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    return samples, dataset_path, digest, index_manifest


def _quality_config(
    root: Path,
    dataset_path: Path,
    count: int = 2,
    split: str = "development",
    generation_run_id: str = GENERATION_RUN_ID,
):
    minimums = {metric: 0.5 for metric in METRICS}
    rationales = {metric: "Synthetic test recommendation." for metric in METRICS}
    return QualityGateConfig.model_validate({
        "schema_version": 1,
        "proposal_id": "synthetic-proposal",
        "status": "proposed",
        "enforcement_enabled": False,
        "approval": {"approved": False, "approved_by": None, "approved_at": None},
        "dataset_path": str(dataset_path),
        "dataset_split": split,
        "expected_sample_count": count,
        "generation_run_id": generation_run_id,
        "results_directory": str(root / "reports" / "metrics"),
        "output_directory": str(root / "quality_gates" / "results"),
        "sample": {"minimum_scores": minimums, "rationales": rationales},
        "aggregate": {"minimum_scores": minimums, "rationales": rationales},
        "critical": {
            "severity_values": ["critical"],
            "minimum_scores": {metric: 0.8 for metric in METRICS},
            "rationales": rationales,
            "business_checks": {
                "factual_correctness": "answer_correctness",
                "policy_conditions": "context_recall",
                "unsupported_answer_grounding": "faithfulness",
            },
        },
    })


def _write_scoring_run(root: Path, run_id: str, model: str, dataset_hash: str,
                       index_manifest: IndexManifest, samples: list[EvaluationSample],
                       scores: dict[str, dict] | None = None,
                       statuses: dict[str, str] | None = None,
                       *, provenance_hash: str | None = None,
                       dataset_path: Path | None = None,
                       split: str = "development",
                       generation_run_id: str = GENERATION_RUN_ID) -> None:
    score_dir = root / "reports" / "metrics"
    score_dir.mkdir(parents=True, exist_ok=True)
    provenance = read_provenance(
        dataset_path or root / "data" / "r5-development.jsonl",
        dataset_hash,
        samples,
    )
    provenance_hash = provenance_hash or provenance_identity(provenance)
    _write_json(score_dir / f"{run_id}.manifest.json", {
        "schema_version": 1,
        "run_id": run_id,
        "pipeline": "evaluation_scoring",
        "input_dataset_hash": dataset_hash,
        "sample_ids": [sample.test_id for sample in samples],
        "splits": [split],
        "models": {"judge": model, "embedding": "text-embedding-3-small"},
        "metrics": METRICS,
        "dataset_provenance": {
            "generation_run_id": generation_run_id,
            "index_fingerprint": index_manifest.index_fingerprint,
            "provenance_sha256": provenance_hash,
        },
    })
    score_by_id = scores or {sample.test_id: _scores(0.9) for sample in samples}
    status_by_id = statuses or {sample.test_id: "completed" for sample in samples}
    rows = []
    for sample in samples:
        status = status_by_id.get(sample.test_id, "missing")
        if status == "missing":
            continue
        rows.append({
            "test_id": sample.test_id,
            "category": sample.category,
            "scenario_type": sample.scenario_type,
            "severity": sample.severity,
            "status": status,
            "scores": score_by_id.get(sample.test_id, {}) if status == "completed" else {},
            "duration_seconds": 0.1,
        })
    result_path = score_dir / f"{run_id}.jsonl"
    result_path.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    completed = [row for row in rows if row["status"] == "completed"]
    failed = [row for row in rows if row["status"] == "failed"]
    aggregate_scores = {
        metric: (
            sum(row["scores"][metric] for row in completed) / len(completed)
            if completed else None
        )
        for metric in METRICS
    }
    all_complete = len(completed) == len(samples) and not failed
    _write_json(score_dir / f"{run_id}_summary.json", {
        "run_id": run_id,
        "status": "completed" if all_complete else "failed" if failed else "interrupted",
        "judge_model": model,
        "embedding_model": "text-embedding-3-small",
        "dataset_hash": dataset_hash,
        "dataset_provenance": provenance.model_dump(mode="json"),
        "total_samples": len(samples),
        "evaluated_samples": len(completed),
        "failed_samples": len(failed),
        "metrics": METRICS,
        "aggregate_scores": aggregate_scores,
        "duration_seconds": 10.0,
    })
    telemetry_metrics = {
        metric: {
            "totals": {
                "logical_llm_calls": 2,
                "embedding_calls": 1,
                "http_attempts": 3,
                "http_retries": 0,
                "input_tokens": 40,
                "output_tokens": 10,
                "total_tokens": 50,
                "known_cost_usd": "0.002",
                "cost_usd": "0.002",
                "usage_complete": True,
                "cost_complete": True,
            },
            "executions": [{"status": "completed", "duration_seconds": 0.25}],
        }
        for metric in METRICS
    }
    _write_json(score_dir / f"{run_id}.telemetry.summary.json", {
        "schema_version": 1,
        "pipeline": "evaluation_scoring",
        "run_id": run_id,
        "history_complete": True,
        "totals": {
            "logical_llm_calls": 10,
            "embedding_calls": 2,
            "http_attempts": 12,
            "http_retries": 1,
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "known_cost_usd": "0.01",
            "cost_usd": "0.01",
            "usage_complete": True,
            "cost_complete": True,
        },
        "metrics": telemetry_metrics,
    })


def _comparison_config(root: Path, dataset_path: Path, count: int = 2):
    return JudgeComparisonConfig.model_validate({
        "schema_version": 1,
        "gpt4o_run_id": GPT4O_RUN_ID,
        "gpt5_run_id": GPT5_RUN_ID,
        "gpt4o_model": "gpt-4o",
        "gpt5_model": "gpt-5",
        "dataset_path": str(dataset_path),
        "dataset_split": "development",
        "expected_sample_count": count,
        "generation_run_id": GENERATION_RUN_ID,
        "results_directory": str(root / "reports" / "metrics"),
        "output_path": str(root / "reports" / "judge_comparison.json"),
    })


@pytest.mark.unit
def test_offline_generation_artifact_validation_checks_development_identity(tmp_path):
    samples, generated_path, _, index = _write_dataset(tmp_path, sample_count=35)
    source_path = tmp_path / "data" / "golden" / "development.jsonl"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    golden_samples = [
        GoldenSample.model_validate(
            sample.model_dump(include=set(GoldenSample.model_fields))
        )
        for sample in samples
    ]
    source_path.write_text(
        "".join(sample.model_dump_json() + "\n" for sample in golden_samples),
        encoding="utf-8",
    )
    generation = EvaluationGenerationConfig.model_validate({
        "split": "development",
        "sample_limit": None,
        "output_directory": str(generated_path.parent),
        "run_id": GENERATION_RUN_ID,
        "resume": False,
        "concurrency": 1,
    })
    dataset_settings = DatasetSettings(
        path=str(source_path), expected_count=35
    )
    rag_config = RAGConfig.model_validate({
        "version": "test",
        "documents_dir": str(tmp_path / "data" / "documents"),
        "chunking": {"chunk_size": 500, "chunk_overlap": 100, "encoding": "cl100k_base"},
        "vector_store": {
            "persist_directory": str(tmp_path / "data" / "vector_store-r5-development-20261201"),
            "collection_name": index.collection_name,
            "distance_metric": index.distance_metric,
        },
        "retrieval": {"top_k": 3},
        "embedding": {"batch_size": 50},
        "generation": {"max_output_tokens": 1000, "prompt_path": "prompt.txt"},
    })
    rag_manifest = {
        "chunking": rag_config.chunking.model_dump(),
        "retrieval": rag_config.retrieval.model_dump(),
        "max_output_tokens": rag_config.generation.max_output_tokens,
        "vector_collection": {
            "persist_directory": str(Path(rag_config.vector_store.persist_directory)),
            "collection_name": rag_config.vector_store.collection_name,
            "distance_metric": rag_config.vector_store.distance_metric,
            "index_fingerprint": index.index_fingerprint,
        },
    }
    _write_json(generated_path.with_name("r5-development.manifest.json"), {
        "run_id": GENERATION_RUN_ID,
        "pipeline": "dataset_generation",
        "input_dataset_hash": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "sample_ids": [sample.test_id for sample in golden_samples],
        "split": "development",
        "models": {
            "generation": EXPECTED_GENERATION_MODEL,
            "embedding": EXPECTED_EMBEDDING_MODEL,
        },
        "rag": rag_manifest,
    })
    index_sources = {
        chunk_id: {"document": "synthetic.pdf", "page_number": 1}
        for sample in samples
        for chunk_id in sample.retrieved_chunk_ids
    }

    result = validate_generation_artifacts(
        generation,
        dataset_settings,
        rag_config,
        source_path,
        generated_path,
        EXPECTED_GENERATION_MODEL,
        EXPECTED_EMBEDDING_MODEL,
        index,
        index_sources,
    )

    assert result["status"] == "valid"
    assert result["sample_count"] == 35
    assert result["generation_run_id"] == GENERATION_RUN_ID
    assert result["index_fingerprint"] == index.index_fingerprint


@pytest.mark.unit
def test_quality_gates_report_proposed_results_without_enforcing(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples)

    report = build_quality_gate_result(
        _quality_config(tmp_path, dataset_path), GPT4O_RUN_ID
    )

    assert report["overall_status"] == "pass"
    assert report["levels"]["aggregate"]["status"] == "pass"
    assert report["levels"]["critical"]["sample_count"] == 1
    assert report["levels"]["critical"]["samples"][0]["business_checks"][
        "factual_correctness"
    ]["status"] == "pass"
    assert report["enforcement"] == {
        "enabled": False,
        "approved": False,
        "status": "not_enforced",
        "would_pass": True,
    }
    assert "Synthetic question" not in json.dumps(report)


@pytest.mark.unit
def test_holdout_quality_gate_and_dashboard_keep_the_holdout_split(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(
        tmp_path,
        sample_count=15,
        split="holdout",
        run_id=HOLDOUT_GENERATION_RUN_ID,
    )
    _write_scoring_run(
        tmp_path,
        "score-holdout",
        "gpt-4o",
        dataset_hash,
        index,
        samples,
        dataset_path=dataset_path,
        split="holdout",
        generation_run_id=HOLDOUT_GENERATION_RUN_ID,
    )
    report = build_quality_gate_result(
        _quality_config(
            tmp_path,
            dataset_path,
            count=15,
            split="holdout",
            generation_run_id=HOLDOUT_GENERATION_RUN_ID,
        ),
        "score-holdout",
    )
    assert report["dataset"]["split"] == "holdout"
    assert report["dataset"]["sample_count"] == 15

    result_path = tmp_path / "quality_gates" / "results" / "holdout.json"
    _write_json(result_path, report)
    data = build_dashboard_data(tmp_path)

    assert len(data["quality_gates"]["results"]) == 1
    assert data["quality_gates"]["results"][0]["dataset"]["split"] == "holdout"


@pytest.mark.unit
def test_quality_gate_enforcement_requires_explicit_approval(tmp_path):
    _, dataset_path, _, _ = _write_dataset(tmp_path)
    config = _quality_config(tmp_path, dataset_path)
    proposed = config.model_dump(mode="python")
    proposed["enforcement_enabled"] = True

    with pytest.raises(ValidationError):
        QualityGateConfig.model_validate(proposed)


@pytest.mark.unit
def test_dashboard_export_exposes_safe_gate_artifacts_without_unknown_fields(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples)
    report = build_quality_gate_result(
        _quality_config(tmp_path, dataset_path), GPT4O_RUN_ID
    )
    report["untrusted_payload"] = "synthetic sensitive payload"
    report["levels"]["sample"]["samples"][0]["category"] = "sk-live-SYNTHETICKEY"
    result_path = tmp_path / "quality_gates" / "results" / "gate.json"
    _write_json(result_path, report)

    data = build_dashboard_data(tmp_path)

    assert data["quality_gates"]["configured"] is True
    assert data["quality_gates"]["results"][0]["overall_status"] == "pass"
    assert data["quality_gates"]["results"][0]["levels"]["sample"]["samples"][0][
        "category"
    ] is None
    assert "synthetic sensitive payload" not in json.dumps(data)


@pytest.mark.unit
def test_quality_gates_fail_low_sample_and_critical_scores(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    scores = {sample.test_id: _scores(0.9) for sample in samples}
    scores["sample-critical"] = _scores(0.4)
    _write_scoring_run(
        tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples, scores
    )

    report = build_quality_gate_result(
        _quality_config(tmp_path, dataset_path), GPT4O_RUN_ID
    )

    critical = report["levels"]["critical"]["samples"][0]
    assert report["overall_status"] == "fail"
    assert critical["sample_gate_status"] == "fail"
    assert critical["critical_gate_status"] == "fail"
    assert critical["business_checks"]["policy_conditions"]["status"] == "fail"


@pytest.mark.unit
def test_quality_gates_mark_failed_and_missing_samples_incomplete(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    statuses = {"sample-critical": "failed", "sample-high": "missing"}
    _write_scoring_run(
        tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples,
        scores={}, statuses=statuses,
    )

    report = build_quality_gate_result(
        _quality_config(tmp_path, dataset_path), GPT4O_RUN_ID
    )

    assert report["overall_status"] == "incomplete"
    assert report["levels"]["aggregate"]["status"] == "incomplete"
    assert all(
        metric["score"] is None
        for metric in report["levels"]["aggregate"]["metrics"].values()
    )
    assert report["run"]["validation_status"] == "incomplete"
    assert report["telemetry_completeness"]["usage_complete"] is True


@pytest.mark.unit
def test_quality_gates_keep_missing_telemetry_unknown_without_fabricating_totals(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples)
    (tmp_path / "reports" / "metrics" / f"{GPT4O_RUN_ID}.telemetry.summary.json").unlink()

    report = build_quality_gate_result(
        _quality_config(tmp_path, dataset_path), GPT4O_RUN_ID
    )

    assert report["overall_status"] == "pass"
    assert report["telemetry_completeness"]["artifact_status"] == "missing"
    assert report["telemetry_completeness"]["usage_complete"] is None
    assert report["telemetry_completeness"]["cost_complete"] is None
    assert report["telemetry_completeness"]["totals"] is None


@pytest.mark.unit
def test_judge_comparison_pairs_same_samples_and_reports_judge_disagreement(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples)
    _write_scoring_run(
        tmp_path, GPT5_RUN_ID, "gpt-5", dataset_hash, index, samples,
        scores={sample.test_id: _scores(0.8) for sample in samples},
    )

    report = build_judge_comparison(
        _comparison_config(tmp_path, dataset_path)
    )

    assert report["comparison_status"] == "complete"
    assert report["dataset"]["sample_count"] == 2
    assert report["aggregate_differences"]["faithfulness"][
        "delta_gpt5_minus_gpt4o"
    ] == pytest.approx(-0.1)
    assert report["per_sample"][0]["metrics"]["faithfulness"][
        "delta_gpt5_minus_gpt4o"
    ] == pytest.approx(-0.1)
    assert report["judges"]["gpt4o"]["metric_usage"]["faithfulness"][
        "duration_seconds"
    ] == 0.25
    assert report["judges"]["gpt4o"]["metric_usage"]["faithfulness"]["totals"][
        "logical_llm_calls"
    ] == 2
    assert report["interpretation"]["winner"] is None
    assert "Synthetic answer" not in json.dumps(report)


@pytest.mark.unit
def test_dashboard_export_exposes_safe_judge_comparison_report(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples)
    _write_scoring_run(
        tmp_path, GPT5_RUN_ID, "gpt-5", dataset_hash, index, samples,
        scores={sample.test_id: _scores(0.8) for sample in samples},
    )
    report = build_judge_comparison(_comparison_config(tmp_path, dataset_path))
    report["untrusted_payload"] = "synthetic sensitive judge payload"
    output = tmp_path / "reports" / "metrics" / "judge_comparisons" / "comparison.json"
    _write_json(output, report)

    data = build_dashboard_data(tmp_path)

    assert len(data["judge_comparisons"]) == 1
    assert data["judge_comparisons"][0]["comparison_status"] == "complete"
    assert "synthetic sensitive judge payload" not in json.dumps(data)


@pytest.mark.unit
def test_judge_comparison_suppresses_deltas_for_failed_sample_coverage(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(
        tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples,
        statuses={"sample-critical": "failed", "sample-high": "completed"},
    )
    _write_scoring_run(tmp_path, GPT5_RUN_ID, "gpt-5", dataset_hash, index, samples)

    report = build_judge_comparison(
        _comparison_config(tmp_path, dataset_path)
    )

    assert report["comparison_status"] == "incomplete"
    assert report["judges"]["gpt4o"]["failed_samples"] == 1
    assert report["aggregate_differences"]["faithfulness"][
        "delta_gpt5_minus_gpt4o"
    ] is None
    assert report["per_sample"][0]["metrics"]["faithfulness"][
        "delta_gpt5_minus_gpt4o"
    ] is None


@pytest.mark.unit
def test_judge_comparison_uses_latest_success_after_failed_sample_attempt(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples)
    _write_scoring_run(tmp_path, GPT5_RUN_ID, "gpt-5", dataset_hash, index, samples)
    path = tmp_path / "reports" / "metrics" / f"{GPT4O_RUN_ID}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    failed_attempt = dict(rows[0], status="failed", scores={}, error_type="provider_error")
    path.write_text(
        json.dumps(failed_attempt) + "\n"
        + "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    report = build_judge_comparison(_comparison_config(tmp_path, dataset_path))

    assert report["comparison_status"] == "complete"
    assert report["judges"]["gpt4o"]["failed_samples"] == 0
    assert report["judges"]["gpt4o"]["completed_samples"] == 2


@pytest.mark.unit
def test_judge_comparison_rejects_mixed_index_provenance(tmp_path):
    samples, dataset_path, dataset_hash, index = _write_dataset(tmp_path)
    _write_scoring_run(tmp_path, GPT4O_RUN_ID, "gpt-4o", dataset_hash, index, samples)
    _write_scoring_run(
        tmp_path, GPT5_RUN_ID, "gpt-5", dataset_hash, index, samples,
        provenance_hash="f" * 64,
    )

    with pytest.raises(ValueError, match="provenance"):
        build_judge_comparison(_comparison_config(tmp_path, dataset_path))
