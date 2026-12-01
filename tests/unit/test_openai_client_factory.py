import asyncio
from unittest.mock import patch

from utils.openai_client_factory import OpenAIClientFactory


def test_sync_client_creation():

    factory = OpenAIClientFactory()

    with patch("utils.openai_client_factory.OpenAI") as mock_client:

        client = factory.create_sync_client()

        arguments = mock_client.call_args.kwargs
        http_client = arguments["http_client"]

        try:
            assert client is mock_client.return_value

            assert arguments["max_retries"] == (
                factory.config.retry.max_retries
            )

            assert arguments["timeout"] == (
                factory.config.timeouts.generation_seconds
            )

            assert factory.hooks.before_request in (
                http_client.event_hooks["request"]
            )

            assert factory.response_hooks.after_response in (
                http_client.event_hooks["response"]
            )

        finally:
            http_client.close()


def test_async_client_creation():

    async def verify():

        factory = OpenAIClientFactory()

        with patch(
            "utils.openai_client_factory.AsyncOpenAI"
        ) as mock_client:

            client = await factory.create_async_client()

            arguments = mock_client.call_args.kwargs
            http_client = arguments["http_client"]

            try:
                assert client is mock_client.return_value

                assert arguments["max_retries"] == (
                    factory.config.retry.max_retries
                )

                assert arguments["timeout"] == (
                    factory.config.timeouts.judge_seconds
                )

                assert factory.hooks.before_request_async in (
                    http_client.event_hooks["request"]
                )

                assert factory.response_hooks.after_response_async in (
                    http_client.event_hooks["response"]
                )

            finally:
                await http_client.aclose()

    asyncio.run(verify())


def test_shared_rate_limiter():

    factory = OpenAIClientFactory()

    assert factory.hooks.rate_limiter is factory.rate_limiter


def test_timeout_configuration_propagation():

    factory = OpenAIClientFactory()

    assert factory.hooks.timeouts == factory.config.timeouts