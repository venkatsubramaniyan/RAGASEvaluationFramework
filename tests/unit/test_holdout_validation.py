import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.quality_gate_schemas import QUALITY_METRICS, QualityGateConfig
from config.schemas import (
    DatasetConfig,
    DatasetSettings,
    EvaluationConfig,
    EvaluationGenerationConfig,
    RAGConfig,
)
from evaluation.schemas import EvaluationSample, GoldenSample
from utils.config_loader import load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.dataset_provenance import write_provenance
from utils.index_manifest import IndexManifest, _index_identity
from utils.validate_development_run import validate_holdout_preparation
from utils.validate_development_run import validate_generation_artifacts


def _synthetic_index(rag_config: RAGConfig) -> IndexManifest:
    value = {
        "schema_version": 1,
        "collection_name": rag_config.vector_store.collection_name,
        "collection_id": "synthetic-holdout-collection",
        "source_documents": [
            {"name": "new_india_mediclaim.pdf", "sha256": "a" * 64}
        ],
        "embedding_model": "text-embedding-3-small",
        "embedding_dimensions": 1536,
        "chunking": rag_config.chunking.model_dump(),
        "distance_metric": rag_config.vector_store.distance_metric,
        "indexed_chunk_count": 71,
        "indexed_content_sha256": "b" * 64,
        "index_fingerprint": "",
        "created_at": "2026-12-01T00:00:00Z",
        "ingestion_run_id": "synthetic-baseline-ingestion",
    }
    value["index_fingerprint"] = _index_identity(value)
    return IndexManifest.model_validate(value)


@pytest.mark.unit
def test_holdout_configuration_reuses_the_frozen_baseline_and_advisory_thresholds():
    dataset = load_config("config/dataset.yaml", DatasetConfig)
    rag = load_config("config/rag-r5-development.yaml", RAGConfig)
    generation = load_config(
        "config/evaluation-r11-holdout-generation.yaml", EvaluationConfig
    )
    scoring = load_config(
        "config/evaluation-r11-holdout-gpt4o.yaml", EvaluationConfig
    )
    gates = load_config("config/quality-gates-r11-holdout.yaml", QualityGateConfig)
    baseline_gates = load_config(
        "config/quality-gates-r5-development.yaml", QualityGateConfig
    )

    assert generation.generation.split == "holdout"
    assert generation.generation.sample_limit is None
    assert generation.generation.resume is True
    assert generation.generation.concurrency == 1
    assert generation.scoring.run_id != scoring.generation.run_id
    assert generation.scoring.run_id == scoring.scoring.run_id
    assert generation.generation.run_id == scoring.generation.run_id
    assert generation.generation.run_id != "r5_dev_gen_20261201"
    assert generation.scoring.run_id != "r5_dev_gpt4o_20261201"
    assert generation.scoring.resume is True
    assert generation.scoring.input_path.endswith(
        "r11_holdout_gen_20261202.jsonl"
    )
    assert generation.scoring.metrics == list(QUALITY_METRICS)
    assert generation.scoring.judge_model_env == "JUDGE_MODEL_GPT4O"
    assert generation.scoring.embedding_model_env == "EMBEDDING_MODEL"
    assert generation.rag_config_path == "config/rag-r5-development.yaml"
    assert (rag.chunking.chunk_size, rag.chunking.chunk_overlap) == (500, 100)
    assert rag.retrieval.top_k == 3
    assert rag.vector_store.collection_name == "insurance_policies_r5_dev_500"
    assert dataset.datasets["holdout"].expected_count == 15
    assert gates.dataset_split == "holdout"
    assert gates.expected_sample_count == 15
    assert gates.enforcement_enabled is False
    assert gates.approval.approved is False
    assert gates.sample.minimum_scores == baseline_gates.sample.minimum_scores
    assert gates.aggregate.minimum_scores == baseline_gates.aggregate.minimum_scores
    assert gates.critical.minimum_scores == baseline_gates.critical.minimum_scores


@pytest.mark.unit
def test_holdout_golden_samples_are_exact_and_disjoint_from_development():
    config = load_config("config/dataset.yaml", DatasetConfig)
    development = load_jsonl(
        resolve_path(config.datasets["development"].path), GoldenSample
    )
    holdout_path = resolve_path(config.datasets["holdout"].path)
    holdout = load_jsonl(holdout_path, GoldenSample)
    development_ids = {sample.test_id for sample in development}
    holdout_ids = [sample.test_id for sample in holdout]

    assert len(holdout) == config.datasets["holdout"].expected_count == 15
    assert len(set(holdout_ids)) == 15
    assert not set(holdout_ids) & development_ids
    assert all(sample.split == "holdout" for sample in holdout)
    assert all(sample.split == "development" for sample in development)
    assert hashlib.sha256(holdout_path.read_bytes()).hexdigest() == (
        "b1047f6b94a92a6403bee75fb7b913af52969eaba5cb2d2cd1580762e541e5ef"
    )


@pytest.mark.unit
def test_holdout_preflight_checks_config_and_baseline_index(monkeypatch):
    rag_config = load_config("config/rag-r5-development.yaml", RAGConfig)
    index = _synthetic_index(rag_config)
    monkeypatch.setenv("GENERATION_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("JUDGE_MODEL_GPT4O", "gpt-4o")
    monkeypatch.setattr(
        "utils.validate_development_run.validate_index",
        lambda config, model: (index, {}),
    )

    result = validate_holdout_preparation()

    assert result["status"] == "valid"
    assert result["sample_count"] == 15
    assert result["split"] == "holdout"
    assert result["index_fingerprint"] == index.index_fingerprint
    assert result["collection_name"] == "insurance_policies_r5_dev_500"


@pytest.mark.unit
def test_holdout_quality_gate_requires_all_fifteen_samples():
    value = load_config(
        "config/quality-gates-r11-holdout.yaml", QualityGateConfig
    ).model_dump(mode="python")
    value["expected_sample_count"] = 14

    with pytest.raises(ValidationError):
        QualityGateConfig.model_validate(value)


@pytest.mark.unit
def test_holdout_generation_artifacts_validate_resume_provenance_and_retrieval(tmp_path):
    dataset_config = load_config("config/dataset.yaml", DatasetConfig)
    source_path = resolve_path(dataset_config.datasets["holdout"].path)
    golden_samples = load_jsonl(source_path, GoldenSample)
    run_id = "r11_holdout_gen_test"
    generated_samples = []
    index_sources = {}
    completed = {}
    for sample_index, golden in enumerate(golden_samples):
        chunk_ids = [
            f"holdout-{sample_index}-chunk-{position}"
            for position in range(3)
        ]
        generated_samples.append(EvaluationSample.model_validate({
            **golden.model_dump(),
            "response": "Synthetic holdout response",
            "retrieved_contexts": [
                f"Synthetic retrieved context {position}" for position in range(3)
            ],
            "retrieved_chunk_ids": chunk_ids,
        }))
        for chunk_id in chunk_ids:
            index_sources[chunk_id] = {
                "document": "new_india_mediclaim.pdf",
                "page_number": 1,
            }
        completed[golden.test_id] = {"retrieved_chunk_ids": chunk_ids}

    generated_path = tmp_path / f"{run_id}.jsonl"
    generated_path.write_text(
        "".join(sample.model_dump_json() + "\n" for sample in generated_samples),
        encoding="utf-8",
    )
    rag_config = load_config("config/rag-r5-development.yaml", RAGConfig)
    index = _synthetic_index(rag_config)
    write_provenance(generated_path, run_id, index, index_sources, completed)
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    _write_json(generated_path.with_name(f"{run_id}.manifest.json"), {
        "run_id": run_id,
        "pipeline": "dataset_generation",
        "input_dataset_hash": source_hash,
        "sample_ids": [sample.test_id for sample in golden_samples],
        "split": "holdout",
        "models": {
            "generation": "gpt-4o-mini",
            "embedding": "text-embedding-3-small",
        },
        "rag": {
            "chunking": rag_config.chunking.model_dump(),
            "retrieval": rag_config.retrieval.model_dump(),
            "max_output_tokens": rag_config.generation.max_output_tokens,
            "vector_collection": {
                "persist_directory": str(
                    resolve_path(rag_config.vector_store.persist_directory)
                ),
                "collection_name": rag_config.vector_store.collection_name,
                "distance_metric": rag_config.vector_store.distance_metric,
                "index_fingerprint": index.index_fingerprint,
            },
        },
    })
    generation = EvaluationGenerationConfig.model_validate({
        "split": "holdout",
        "sample_limit": None,
        "output_directory": str(tmp_path),
        "run_id": run_id,
        "resume": True,
        "concurrency": 1,
    })
    settings = DatasetSettings(path=str(source_path), expected_count=15)
    index_sources_by_id = {
        chunk_id: {"document": "new_india_mediclaim.pdf", "page_number": 1}
        for sample in generated_samples
        for chunk_id in sample.retrieved_chunk_ids
    }

    result = validate_generation_artifacts(
        generation,
        settings,
        rag_config,
        source_path,
        generated_path,
        "gpt-4o-mini",
        "text-embedding-3-small",
        index,
        index_sources_by_id,
        expected_split="holdout",
        expected_count=15,
        allow_resume=True,
    )

    assert result["status"] == "valid"
    assert result["sample_count"] == 15
    assert result["split"] == "holdout"
    assert result["index_fingerprint"] == index.index_fingerprint
    assert result["top_k"] == 3


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")
