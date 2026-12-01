import logging
import os

import pytest
from dotenv import load_dotenv

from utils.config_loader import resolve_path
from utils.openai_client_factory import OpenAIClientFactory


logger = logging.getLogger(__name__)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.live,
]


@pytest.fixture(scope="module")
def openai_client():

    if os.getenv("RUN_LIVE_TESTS") != "1":
        pytest.skip("Live API tests are not enabled")

    load_dotenv(resolve_path(".env"))

    client_factory = OpenAIClientFactory()

    with client_factory.create_sync_client() as client:
        yield client


def test_embedding_model(openai_client):

    model = os.environ["EMBEDDING_MODEL"]

    result = openai_client.embeddings.create(
        model=model,
        input="Insurance policy coverage",
    )

    assert len(result.data) == 1
    assert len(result.data[0].embedding) > 0

    logger.info(
        "Embedding model verification passed | Dimensions: %s",
        len(result.data[0].embedding),
    )


@pytest.mark.parametrize(
    "model_variable",
    [
        "GENERATION_MODEL",
        "JUDGE_MODEL_PRIMARY",
        "JUDGE_MODEL_SECONDARY",
    ],
)
def test_response_model(openai_client, model_variable):

    model = os.environ[model_variable]

    response = openai_client.responses.create(
        model=model,
        input="Reply with only the word OK.",
    )

    assert response.output_text.strip() == "OK", (
        "Unexpected model verification response"
    )

    logger.info("%s verification passed", model_variable)