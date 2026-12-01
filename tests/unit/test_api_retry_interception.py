from unittest.mock import patch

import httpx
from openai import OpenAI

from utils.openai_client_factory import OpenAIClientFactory


def test_retry_requests_pass_through_rate_limiter():

    factory = OpenAIClientFactory()

    attempts = []

    def mock_response(request):

        attempts.append(request)

        if len(attempts) <= 3:
            return httpx.Response(
                status_code=503,
                json={
                    "error": {
                        "message": "Temporary service unavailable",
                        "type": "server_error",
                    }
                },
            )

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

    with patch.object(
        factory.rate_limiter, "acquire"
    ) as reserve:

        with OpenAI(
            api_key="synthetic-test-key",
            max_retries=factory.config.retry.max_retries,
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

        assert len(attempts) == 4
        assert reserve.call_count == 4
        assert result.data[0].embedding == [0.1, 0.2]