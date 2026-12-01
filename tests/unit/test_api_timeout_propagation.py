import asyncio

import httpx
from openai import OpenAI, AsyncOpenAI

from utils.openai_client_factory import OpenAIClientFactory


def mock_embedding_response():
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


def test_sync_embedding_timeout():

    factory = OpenAIClientFactory()
    captured = []

    def mock_response(request):
        captured.append(request.extensions["timeout"])
        return mock_embedding_response()

    with OpenAI(
        api_key="synthetic-test-key",
        http_client=httpx.Client(
            transport=httpx.MockTransport(mock_response),
            event_hooks={
                "request": [factory.hooks.before_request]
            },
        ),
    ) as client:

        client.embeddings.create(
            model="text-embedding-3-small",
            input="Insurance coverage",
        )

    assert captured == [
        httpx.Timeout(
            factory.config.timeouts.embedding_seconds
        ).as_dict()
    ]


def test_async_embedding_timeout():

    async def verify():

        factory = OpenAIClientFactory()
        captured = []

        def mock_response(request):
            captured.append(request.extensions["timeout"])
            return mock_embedding_response()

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

            await client.embeddings.create(
                model="text-embedding-3-small",
                input="Insurance coverage",
            )

        assert captured == [
            httpx.Timeout(
                factory.config.timeouts.embedding_seconds
            ).as_dict()
        ]

    asyncio.run(verify())