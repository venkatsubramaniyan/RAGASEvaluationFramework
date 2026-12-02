from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class JudgeComparisonConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    gpt4o_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    gpt5_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    gpt4o_model: str = Field(min_length=1)
    gpt5_model: str = Field(min_length=1)
    dataset_path: str = Field(min_length=1)
    dataset_split: Literal["development"]
    expected_sample_count: PositiveInt
    generation_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    results_directory: str = Field(min_length=1)
    output_path: str = Field(min_length=1)
