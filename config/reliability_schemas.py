from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    model_validator,
)


DEFAULT_OUTPUT_TOKENS = 4096


class ModelRateLimitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests_per_minute: PositiveInt
    tokens_per_minute: PositiveInt


class RateLimitingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    window_seconds: Literal[60]
    safety_factor: float = Field(gt=0, le=1)

    models: dict[str, ModelRateLimitConfig] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_effective_limits(self):
        for model, limits in self.models.items():
            if (
                int(limits.requests_per_minute * self.safety_factor) < 1
                or int(limits.tokens_per_minute * self.safety_factor) < 1
            ):
                raise ValueError(
                    f"Effective rate limit must be positive: {model}"
                )

        return self


class RetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(ge=0)


class TimeoutConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embedding_seconds: PositiveInt
    generation_seconds: PositiveInt
    judge_seconds: PositiveInt


class APIReliabilityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    default_output_tokens: PositiveInt = DEFAULT_OUTPUT_TOKENS
    rate_limiting: RateLimitingConfig
    retry: RetryConfig
    timeouts: TimeoutConfig