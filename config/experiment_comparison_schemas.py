from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class ExperimentComparisonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    experiment_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    experiment_type: Literal["chunking", "retrieval"]
    baseline_evaluation_config_path: str = Field(min_length=1)
    experiment_evaluation_config_path: str = Field(min_length=1)
    baseline_generation_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    baseline_scoring_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    experiment_generation_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    experiment_scoring_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    expected_sample_count: PositiveInt
    dataset_split: Literal["development"]
    expected_generation_model: str = Field(min_length=1)
    expected_embedding_model: str = Field(min_length=1)
    expected_judge_model: str = Field(min_length=1)
    output_path: str = Field(min_length=1)
