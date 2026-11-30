import logging
import os

from dotenv import load_dotenv
from openai import OpenAI

from config.schemas import RAGConfig
from utils.config_loader import load_config, resolve_path
from utils.logger import setup_logging


logger = logging.getLogger(__name__)


def verify_models() -> None:

    load_dotenv(resolve_path(".env"))

    config = load_config("config/rag.yaml", RAGConfig)

    client = OpenAI(
        timeout=config.api.timeout_seconds,
        max_retries=config.api.max_retries,
    )

    embedding_model = os.environ["EMBEDDING_MODEL"]

    result = client.embeddings.create(
        model=embedding_model,
        input="Insurance policy coverage",
    )

    logger.info("Embedding model: SUCCESS")
    logger.info(
        "Embedding dimensions: %s",
        len(result.data[0].embedding),
    )

    for variable in (
        "GENERATION_MODEL",
        "JUDGE_MODEL_PRIMARY",
        "JUDGE_MODEL_SECONDARY",
    ):
        model = os.environ[variable]

        response = client.responses.create(
            model=model,
            input="Reply with only the word OK.",
        )

        if response.output_text.strip() != "OK":
            raise RuntimeError(
                f"Unexpected verification response: {model}"
            )

        logger.info("%s: SUCCESS", variable)

    logger.info("Model verification: PASSED")


if __name__ == "__main__":

    setup_logging()

    try:
        verify_models()
    except Exception:
        logger.exception("Model verification failed")
        raise SystemExit(1) from None