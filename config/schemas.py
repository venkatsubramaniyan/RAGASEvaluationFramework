from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    model_validator,
)


# Dataset configuration

class DatasetSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    expected_count: PositiveInt


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    documents_dir: str = Field(min_length=1)
    datasets: dict[str, DatasetSettings] = Field(min_length=1)


# RAG configuration

class ChunkingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_size: PositiveInt
    chunk_overlap: int = Field(ge=0)
    encoding: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size"
            )
        return self


class VectorStoreConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persist_directory: str = Field(min_length=1)
    collection_name: str = Field(min_length=1)
    distance_metric: Literal["cosine", "l2", "ip"]


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_k: PositiveInt


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: PositiveInt


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_output_tokens: PositiveInt
    prompt_path: str = Field(min_length=1)


class RAGConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    documents_dir: str = Field(min_length=1)
    chunking: ChunkingConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    embedding: EmbeddingConfig
    generation: GenerationConfig


# Evaluation configuration

class EvaluationGenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: Literal["development", "holdout"]
    sample_limit: PositiveInt | None = None
    output_directory: str = Field(min_length=1)
    run_id: str = Field(
        min_length=1,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )
    resume: bool
    concurrency: PositiveInt


MetricName = Literal[
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
]


class ScoringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_path: str = Field(min_length=1)
    output_directory: str = Field(min_length=1)
    run_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$")
    resume: bool = False

    judge_model_env: str = Field(min_length=1)
    embedding_model_env: str = Field(min_length=1)
    judge_max_completion_tokens: PositiveInt | None = None

    metrics: list[MetricName] = Field(min_length=1)

    sample_concurrency: PositiveInt
    metric_concurrency: PositiveInt
    max_concurrent_metric_tasks: PositiveInt
    shutdown_grace_seconds: float = Field(default=30.0, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_metrics(self):
        if len(self.metrics) != len(set(self.metrics)):
            raise ValueError("Duplicate metrics configured")
        if self.resume and self.run_id is None:
            raise ValueError("Scoring resume requires a run ID")
        return self


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    dataset_config_path: str = Field(min_length=1)
    rag_config_path: str = Field(min_length=1)
    generation: EvaluationGenerationConfig
    scoring: ScoringConfig