import asyncio

import pytest
from ragas.llms.base import InstructorLLM

from config.schemas import ScoringConfig
import evaluation.judge as judge_module


class FakeClient:
    async def close(self):
        pass


class FakeClientFactory:
    def __init__(self):
        self.client = FakeClient()

    async def create_async_client(self):
        return self.client


def _scoring_config(judge_model_env, judge_max_completion_tokens=None):
    return ScoringConfig(
        input_path="dataset.jsonl",
        output_directory="reports",
        run_id="scoring-run",
        judge_model_env=judge_model_env,
        embedding_model_env="TEST_EMBEDDING",
        judge_max_completion_tokens=judge_max_completion_tokens,
        metrics=["faithfulness"],
        sample_concurrency=1,
        metric_concurrency=1,
        max_concurrent_metric_tasks=1,
    )


@pytest.mark.parametrize(
    ("model", "budget"),
    [
        ("gpt-5", 4096),
        ("gpt-4o", None),
    ],
)
def test_build_judge_propagates_only_configured_completion_budget(
    monkeypatch, model, budget
):
    monkeypatch.setattr(judge_module, "load_dotenv", lambda *_args: None)
    monkeypatch.setattr(
        judge_module, "OpenAIClientFactory", FakeClientFactory
    )
    monkeypatch.setenv("TEST_JUDGE", model)
    monkeypatch.setenv("TEST_EMBEDDING", "text-embedding-3-small")
    llm_kwargs = {}
    monkeypatch.setattr(
        judge_module,
        "llm_factory",
        lambda **kwargs: llm_kwargs.update(kwargs) or object(),
    )
    monkeypatch.setattr(
        judge_module,
        "embedding_factory",
        lambda **_kwargs: object(),
    )

    asyncio.run(
        judge_module.build_judge(
            _scoring_config("TEST_JUDGE", budget)
        )
    )

    if budget is None:
        assert "max_tokens" not in llm_kwargs
        assert "max_completion_tokens" not in llm_kwargs
    else:
        assert llm_kwargs["max_tokens"] == budget
        assert "max_completion_tokens" not in llm_kwargs


def test_installed_ragas_adapter_maps_gpt5_budget_to_openai_parameter():
    llm = InstructorLLM(
        client=object(),
        model="gpt-5",
        provider="openai",
        max_tokens=4096,
    )

    parameters = llm._map_provider_params()

    assert parameters["max_completion_tokens"] == 4096
    assert "max_tokens" not in parameters
    assert parameters["temperature"] == 1.0
    assert "top_p" not in parameters


def test_gpt4o_ragas_defaults_remain_unchanged():
    llm = InstructorLLM(
        client=object(),
        model="gpt-4o",
        provider="openai",
    )

    parameters = llm._map_provider_params()

    assert parameters["max_tokens"] == 1024
    assert "max_completion_tokens" not in parameters
