import asyncio

import httpx
import pytest
from openai import OpenAI, AsyncOpenAI, RateLimitError

from utils.openai_client_factory import OpenAIClientFactory


def test_sync_quota_retry_prevention():

    factory = OpenAIClientFactory()
    attempts = []

    def mock_response(request):
        attempts.append(request)

        return httpx.Response(
            status_code=429,
            json={
                "error": {
                    "message": "Insufficient quota",
                    "code": "insufficient_quota",
                    "type": "insufficient_quota",
                }
            },
        )

    with OpenAI(
        api_key="synthetic-test-key",
        max_retries=factory.config.retry.max_retries,
        http_client=httpx.Client(
            transport=httpx.MockTransport(mock_response),
            event_hooks={
                "request": [factory.hooks.before_request],
                "response": [
                    factory.response_hooks.after_response
                ],
            },
        ),
    ) as client:

        with pytest.raises(RateLimitError):
            client.embeddings.create(
                model="text-embedding-3-small",
                input="Insurance coverage",
            )

    assert len(attempts) == 1


def test_async_quota_retry_prevention():

    async def verify():

        factory = OpenAIClientFactory()
        attempts = []

        def mock_response(request):
            attempts.append(request)

            return httpx.Response(
                status_code=429,
                json={
                    "error": {
                        "message": "Insufficient quota",
                        "code": "insufficient_quota",
                        "type": "insufficient_quota",
                    }
                },
            )

        async with AsyncOpenAI(
            api_key="synthetic-test-key",
            max_retries=factory.config.retry.max_retries,
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(mock_response),
                event_hooks={
                    "request": [
                        factory.hooks.before_request_async
                    ],
                    "response": [
                        factory.response_hooks.after_response_async
                    ],
                },
            ),
        ) as client:

            with pytest.raises(RateLimitError):
                await client.embeddings.create(
                    model="text-embedding-3-small",
                    input="Insurance coverage",
                )

        assert len(attempts) == 1

    asyncio.run(verify())