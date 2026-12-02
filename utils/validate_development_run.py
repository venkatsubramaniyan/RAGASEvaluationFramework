import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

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
from utils.dataset_provenance import read_provenance, provenance_identity
from utils.index_manifest import IndexManifest, validate_index
from utils.logger import setup_logging


logger = logging.getLogger(__name__)
EXPECTED_GENERATION_MODEL = "gpt-4o-mini"
EXPECTED_EMBEDDING_MODEL = "text-embedding-3-small"


def _read_samples(path: Path, schema):
    content = path.read_bytes()
    try:
        samples = load_jsonl(path, schema)
    except (OSError, ValueError, ValidationError):
        raise ValueError("A required dataset is invalid") from None
    if path.read_bytes() != content:
        raise ValueError("A dataset changed while being read")
    return content, samples


def _read_generation_manifest(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise ValueError("The generation manifest is missing or malformed") from None
    if not isinstance(value, dict):
        raise ValueError("The generation manifest is not a JSON object")
    return value


def validate_generation_artifacts(
    generation: EvaluationGenerationConfig,
    dataset_settings: DatasetSettings,
    rag_config: RAGConfig,
    source_path: Path,
    generated_path: Path,
    generation_model: str,
    embedding_model: str,
    index: IndexManifest,
    index_sources: dict,
    *,
    expected_split: str = "development",
    expected_count: int = 35,
    allow_resume: bool = False,
) -> dict:
    if (
        generation.split != expected_split
        or generation.sample_limit is not None
        or (generation.resume and not allow_resume)
        or dataset_settings.expected_count != expected_count
        or generation_model != EXPECTED_GENERATION_MODEL
        or embedding_model != EXPECTED_EMBEDDING_MODEL
    ):
        raise ValueError("The generation configuration does not match the approved dataset scope")

    source_bytes, source_samples = _read_samples(source_path, GoldenSample)
    generated_bytes, generated_samples = _read_samples(generated_path, EvaluationSample)
    expected_ids = [sample.test_id for sample in source_samples]
    generated_ids = [sample.test_id for sample in generated_samples]
    if (
        len(source_samples) != dataset_settings.expected_count
        or len(set(expected_ids)) != len(expected_ids)
        or any(sample.split != expected_split for sample in source_samples)
        or len(generated_samples) != dataset_settings.expected_count
        or len(set(generated_ids)) != len(generated_ids)
        or generated_ids != expected_ids
        or any(sample.split != expected_split for sample in generated_samples)
        or (
            expected_split == "holdout"
            and any(
                not sample.response.strip()
                or len(sample.retrieved_contexts) != rag_config.retrieval.top_k
                for sample in generated_samples
            )
        )
    ):
        raise ValueError("Generated dataset count, order, IDs, or split is invalid")

    for source, generated in zip(source_samples, generated_samples):
        if source.model_dump() != generated.model_dump(
            include=set(GoldenSample.model_fields)
        ):
            raise ValueError("Generated sample metadata differs from the golden dataset")

    dataset_hash = hashlib.sha256(generated_bytes).hexdigest()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    provenance = read_provenance(generated_path, dataset_hash, generated_samples)
    if provenance is None or (
        provenance.generation_run_id != generation.run_id
        or provenance.index.index_fingerprint != index.index_fingerprint
    ):
        raise ValueError("Generated dataset provenance does not match its run and index")
    if set(provenance.retrieved_chunks) - set(index_sources):
        raise ValueError("Generated dataset references chunks absent from the validated index")
    if any(
        index_sources[chunk_id] != source.model_dump()
        for chunk_id, source in provenance.retrieved_chunks.items()
    ):
        raise ValueError("Retrieved chunk provenance differs from the validated index")

    manifest_path = generated_path.with_name(generated_path.stem + ".manifest.json")
    manifest = _read_generation_manifest(manifest_path)
    models = manifest.get("models")
    rag = manifest.get("rag")
    vector_collection = rag.get("vector_collection") if isinstance(rag, dict) else None
    if (
        manifest.get("run_id") != generation.run_id
        or manifest.get("pipeline") != "dataset_generation"
        or manifest.get("input_dataset_hash") != source_hash
        or manifest.get("sample_ids") != expected_ids
        or manifest.get("split") != expected_split
        or not isinstance(models, dict)
        or models.get("generation") != generation_model
        or models.get("embedding") != embedding_model
        or not isinstance(rag, dict)
        or rag.get("chunking") != rag_config.chunking.model_dump()
        or rag.get("retrieval") != rag_config.retrieval.model_dump()
        or rag.get("max_output_tokens") != rag_config.generation.max_output_tokens
        or not isinstance(vector_collection, dict)
        or vector_collection.get("persist_directory")
        != str(resolve_path(rag_config.vector_store.persist_directory))
        or vector_collection.get("collection_name") != rag_config.vector_store.collection_name
        or vector_collection.get("distance_metric") != rag_config.vector_store.distance_metric
        or vector_collection.get("index_fingerprint") != index.index_fingerprint
    ):
        raise ValueError("Generation manifest does not match the captured dataset and configuration")

    ids_hash = hashlib.sha256(
        json.dumps(expected_ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "status": "valid",
        "generation_run_id": generation.run_id,
        "dataset_path": str(generated_path),
        "dataset_sha256": dataset_hash,
        "sample_ids_sha256": ids_hash,
        "sample_count": len(generated_samples),
        "split": expected_split,
        "generation_model": generation_model,
        "embedding_model": embedding_model,
        "provenance_sha256": provenance_identity(provenance),
        "index_fingerprint": index.index_fingerprint,
        "index_chunk_count": index.indexed_chunk_count,
        "chunking": rag_config.chunking.model_dump(),
        "top_k": rag_config.retrieval.top_k,
    }


def validate_prepared_development_run(
    config_path: str = "config/evaluation-r5-development-generation.yaml",
) -> dict:
    load_dotenv(resolve_path(".env"))
    config = load_config(config_path, EvaluationConfig)
    dataset_config = load_config(config.dataset_config_path, DatasetConfig)
    dataset_settings = dataset_config.datasets[config.generation.split]
    rag_config = load_config(config.rag_config_path, RAGConfig)
    generation_model = os.environ.get("GENERATION_MODEL")
    embedding_model = os.environ.get("EMBEDDING_MODEL")
    if generation_model is None or embedding_model is None:
        raise ValueError("Required model configuration is unavailable")
    index, index_sources = validate_index(rag_config, embedding_model)
    source_path = resolve_path(dataset_settings.path)
    generated_path = resolve_path(config.generation.output_directory) / (
        f"{config.generation.run_id}.jsonl"
    )
    return validate_generation_artifacts(
        config.generation,
        dataset_settings,
        rag_config,
        source_path,
        generated_path,
        generation_model,
        embedding_model,
        index,
        index_sources,
    )


def _holdout_context(config_path: str):
    load_dotenv(resolve_path(".env"))
    config = load_config(config_path, EvaluationConfig)
    scoring_config = load_config(
        "config/evaluation-r11-holdout-gpt4o.yaml", EvaluationConfig
    )
    if (
        config.generation.split != "holdout"
        or config.generation.model_dump() != scoring_config.generation.model_dump()
        or config.scoring.model_dump() != scoring_config.scoring.model_dump()
        or resolve_path(config.dataset_config_path) != resolve_path("config/dataset.yaml")
        or resolve_path(config.rag_config_path)
        != resolve_path("config/rag-r5-development.yaml")
        or resolve_path(scoring_config.rag_config_path)
        != resolve_path("config/rag-r5-development.yaml")
    ):
        raise ValueError("The configuration does not use the frozen holdout scope")

    dataset_config = load_config(config.dataset_config_path, DatasetConfig)
    dataset_settings = dataset_config.datasets["holdout"]
    if (
        dataset_settings.expected_count != 15
        or resolve_path(dataset_settings.path) != resolve_path("data/golden/holdout.jsonl")
    ):
        raise ValueError("The configured holdout dataset is not the approved 15-sample set")

    rag_config = load_config(config.rag_config_path, RAGConfig)
    if (
        rag_config.chunking.chunk_size != 500
        or rag_config.chunking.chunk_overlap != 100
        or rag_config.retrieval.top_k != 3
        or rag_config.vector_store.collection_name != "insurance_policies_r5_dev_500"
    ):
        raise ValueError("The RAG configuration differs from the frozen baseline")

    generation_model = os.environ.get("GENERATION_MODEL")
    embedding_model = os.environ.get("EMBEDDING_MODEL")
    judge_model = os.environ.get("JUDGE_MODEL_GPT4O")
    if (
        generation_model != EXPECTED_GENERATION_MODEL
        or embedding_model != EXPECTED_EMBEDDING_MODEL
        or judge_model != "gpt-4o"
        or config.scoring.judge_model_env != "JUDGE_MODEL_GPT4O"
        or config.scoring.embedding_model_env != "EMBEDDING_MODEL"
    ):
        raise ValueError("The holdout model configuration differs from the frozen baseline")

    source_path = resolve_path(dataset_settings.path)
    development_settings = dataset_config.datasets["development"]
    development_path = resolve_path(development_settings.path)
    _, holdout_samples = _read_samples(source_path, GoldenSample)
    _, development_samples = _read_samples(development_path, GoldenSample)
    holdout_ids = [sample.test_id for sample in holdout_samples]
    development_ids = {sample.test_id for sample in development_samples}
    if (
        len(holdout_samples) != 15
        or len(set(holdout_ids)) != 15
        or any(sample.split != "holdout" for sample in holdout_samples)
        or any(sample.split != "development" for sample in development_samples)
        or set(holdout_ids) & development_ids
    ):
        raise ValueError("The holdout dataset is incomplete or overlaps development")

    index, index_sources = validate_index(rag_config, embedding_model)
    return (
        config,
        dataset_settings,
        rag_config,
        source_path,
        generation_model,
        embedding_model,
        index,
        index_sources,
        holdout_ids,
    )


def validate_holdout_preparation(
    config_path: str = "config/evaluation-r11-holdout-generation.yaml",
) -> dict:
    (
        config,
        dataset_settings,
        rag_config,
        source_path,
        generation_model,
        embedding_model,
        index,
        _,
        holdout_ids,
    ) = _holdout_context(config_path)
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    return {
        "status": "valid",
        "split": "holdout",
        "sample_count": len(holdout_ids),
        "source_dataset_sha256": source_hash,
        "generation_run_id": config.generation.run_id,
        "scoring_run_id": config.scoring.run_id,
        "generation_model": generation_model,
        "embedding_model": embedding_model,
        "judge_model": "gpt-4o",
        "index_fingerprint": index.index_fingerprint,
        "index_chunk_count": index.indexed_chunk_count,
        "collection_name": index.collection_name,
        "chunking": rag_config.chunking.model_dump(),
        "top_k": rag_config.retrieval.top_k,
        "expected_sample_count": dataset_settings.expected_count,
    }


def validate_prepared_holdout_run(
    config_path: str = "config/evaluation-r11-holdout-generation.yaml",
) -> dict:
    (
        config,
        dataset_settings,
        rag_config,
        source_path,
        generation_model,
        embedding_model,
        index,
        index_sources,
        _,
    ) = _holdout_context(config_path)
    generated_path = resolve_path(config.generation.output_directory) / (
        f"{config.generation.run_id}.jsonl"
    )
    return validate_generation_artifacts(
        config.generation,
        dataset_settings,
        rag_config,
        source_path,
        generated_path,
        generation_model,
        embedding_model,
        index,
        index_sources,
        expected_split="holdout",
        expected_count=15,
        allow_resume=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline validation of the captured development generation run"
    )
    parser.add_argument(
        "--config",
        default="config/evaluation-r5-development-generation.yaml",
    )
    args = parser.parse_args(argv)
    setup_logging()
    try:
        result = validate_prepared_development_run(args.config)
    except (OSError, ValueError, ValidationError, KeyError) as exc:
        logger.error(
            "Development artifact validation failed (%s)",
            type(exc).__name__,
        )
        return 1
    logger.info(
        "Validated %s development samples; dataset=%s; index=%s; chunks=%s",
        result["sample_count"],
        result["dataset_sha256"],
        result["index_fingerprint"],
        result["index_chunk_count"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
