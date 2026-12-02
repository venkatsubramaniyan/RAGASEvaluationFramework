from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    field_validator,
    model_validator,
)

from config.schemas import MetricName


QUALITY_METRICS = (
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
)

ScoreThreshold = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class ApprovalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool = False
    approved_by: str | None = None
    approved_at: str | None = None

    @model_validator(mode="after")
    def validate_approval(self):
        if self.approved and (not self.approved_by or not self.approved_at):
            raise ValueError("Approved thresholds require approver and timestamp")
        if not self.approved and (self.approved_by or self.approved_at):
            raise ValueError("Unapproved thresholds cannot claim approval metadata")
        return self


class ThresholdLevelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minimum_scores: dict[MetricName, ScoreThreshold]
    rationales: dict[MetricName, str]

    @field_validator("rationales")
    @classmethod
    def validate_rationales(cls, value):
        if any(not rationale.strip() for rationale in value.values()):
            raise ValueError("Threshold rationales cannot be empty")
        return value

    @model_validator(mode="after")
    def validate_metric_coverage(self):
        expected = set(QUALITY_METRICS)
        if set(self.minimum_scores) != expected or set(self.rationales) != expected:
            raise ValueError("Every quality metric requires a threshold and rationale")
        return self


class CriticalLevelConfig(ThresholdLevelConfig):
    severity_values: list[str] = Field(min_length=1)
    business_checks: dict[
        Literal["factual_correctness", "policy_conditions", "unsupported_answer_grounding"],
        MetricName,
    ]

    @model_validator(mode="after")
    def validate_critical_rules(self):
        expected = {
            "factual_correctness": "answer_correctness",
            "policy_conditions": "context_recall",
            "unsupported_answer_grounding": "faithfulness",
        }
        if self.business_checks != expected:
            raise ValueError("Critical business checks must use the configured RAGAS metrics")
        if "critical" not in {value.lower() for value in self.severity_values}:
            raise ValueError("Critical level must include the critical severity")
        return self


class QualityGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    proposal_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    status: Literal["proposed", "approved"]
    enforcement_enabled: bool = False
    approval: ApprovalConfig
    dataset_path: str = Field(min_length=1)
    dataset_split: Literal["development", "holdout"]
    expected_sample_count: PositiveInt
    generation_run_id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    results_directory: str = Field(min_length=1)
    output_directory: str = Field(min_length=1)
    sample: ThresholdLevelConfig
    aggregate: ThresholdLevelConfig
    critical: CriticalLevelConfig

    @model_validator(mode="after")
    def validate_enforcement_state(self):
        if self.enforcement_enabled != self.approval.approved:
            raise ValueError("Quality gates can be enforced only after explicit approval")
        if self.dataset_split == "holdout" and self.expected_sample_count != 15:
            raise ValueError("Holdout quality gates must include all 15 samples")
        if self.status == "approved" and not self.approval.approved:
            raise ValueError("Approved status requires approval metadata")
        if self.status == "proposed" and self.approval.approved:
            raise ValueError("Approved thresholds must use approved status")
        return self
