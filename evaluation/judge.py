import os

from dotenv import load_dotenv
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory

from config.schemas import ScoringConfig
from utils.config_loader import resolve_path
from utils.execution_context import current_context
from utils.openai_client_factory import OpenAIClientFactory
from utils.telemetry_judge import TelemetryJudge


async def build_judge(config: ScoringConfig):

    load_dotenv(resolve_path(".env"))

    judge_model = os.environ[config.judge_model_env]
    embedding_model = os.environ[config.embedding_model_env]

    client_factory = OpenAIClientFactory()
    client = await client_factory.create_async_client()

    try:
        model_kwargs = (
            {"max_tokens": config.judge_max_completion_tokens}
            if config.judge_max_completion_tokens is not None
            else {}
        )
        judge = llm_factory(
            model=judge_model,
            provider="openai",
            client=client,
            # RAGAS maps max_tokens to max_completion_tokens for GPT-5.
            **model_kwargs,
        )

        embeddings = embedding_factory(
            provider="openai",
            model=embedding_model,
            client=client,
        )

        if current_context.get() is not None:
            judge = TelemetryJudge(judge)

        return judge, embeddings, client

    except BaseException:
        await client.close()
        raise