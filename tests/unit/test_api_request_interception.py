import asyncio
from unittest.mock import patch

import httpx
from openai import OpenAI, AsyncOpenAI

from utils.openai_client_factory import OpenAIClientFactory


def mock_response(request):
    return httpx.Response(
        status_code=200,
        json={
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {
                    "object": "embedding",
                    "index": 0,
                    "embedding": [0.1, 0.2],
                }
            ],
            "usage": {
                "prompt_tokens": 5,
                "total_tokens": 5,
            },
        },
    )


def test_sync_request_interception():

    factory = OpenAIClientFactory()

    with patch.object(factory.rate_limiter, "acquire") as reserve:

        with OpenAI(
            api_key="synthetic-test-key",
            http_client=httpx.Client(
                transport=httpx.MockTransport(mock_response),
                event_hooks={
                    "request": [factory.hooks.before_request]
                },
            ),
        ) as client:

            result = client.embeddings.create(
                model="text-embedding-3-small",
                input="Insurance coverage",
            )

        reserve.assert_called_once()

        model, tokens = reserve.call_args.args

        assert model == "text-embedding-3-small"
        assert tokens > 0
        assert result.data[0].embedding == [0.1, 0.2]


def test_async_request_interception():

    async def verify():

        factory = OpenAIClientFactory()

        with patch.object(
            factory.rate_limiter, "acquire_async"
        ) as reserve:

            async with AsyncOpenAI(
                api_key="synthetic-test-key",
                http_client=httpx.AsyncClient(
                    transport=httpx.MockTransport(mock_response),
                    event_hooks={
                        "request": [
                            factory.hooks.before_request_async
                        ]
                    },
                ),
            ) as client:

                result = await client.embeddings.create(
                    model="text-embedding-3-small",
                    input="Insurance coverage",
                )

            reserve.assert_awaited_once()

            model, tokens = reserve.call_args.args

            assert model == "text-embedding-3-small"
            assert tokens > 0
            assert result.data[0].embedding == [0.1, 0.2]

    asyncio.run(verify())