from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    model_validator,
)


class SourceReference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str = Field(min_length=1)
    uin: str = Field(min_length=1)
    pages: list[PositiveInt] = Field(min_length=1)
    clauses: str = Field(min_length=1)


class GoldenSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str = Field(min_length=1)
    user_input: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    reference_contexts: list[str]
    source: SourceReference
    category: str = Field(min_length=1)
    scenario_type: str = Field(min_length=1)
    severity: str = Field(min_length=1)
    split: Literal["development", "holdout"]


class EvaluationSample(GoldenSample):
    response: str
    retrieved_contexts: list[str]
    retrieved_chunk_ids: list[str]

    @model_validator(mode="after")
    def validate_retrieval(self):
        if len(self.retrieved_contexts) != len(
            self.retrieved_chunk_ids
        ):
            raise ValueError(
                "Retrieved context and chunk ID count mismatch"
            )

        return self