import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory

from config.schemas import ScoringConfig
from utils.config_loader import resolve_path


def build_judge(config: ScoringConfig):

    load_dotenv(resolve_path(".env"))

    judge_model = os.environ[config.judge_model_env]
    embedding_model = os.environ[config.embedding_model_env]

    client = AsyncOpenAI(
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )

    judge = llm_factory(
        model=judge_model,
        provider="openai",
        client=client,
    )

    embeddings = embedding_factory(
        provider="openai",
        model=embedding_model,
        client=client,
    )

    return judge, embeddings