import asyncio
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

from config.reliability_schemas import TimeoutConfig
from utils.api_request_hooks import APIRequestHooks


@pytest.fixture
def hooks():

    limiter = Mock()
    limiter.acquire_async = AsyncMock()

    return APIRequestHooks(
        rate_limiter=limiter,
        default_output_tokens=4096,
        timeouts=TimeoutConfig(
            embedding_seconds=30,
            generation_seconds=120,
            judge_seconds=180,
        ),
    )


@pytest.mark.parametrize(
    "endpoint, expected_timeout",
    [
        ("embeddings", 30),
        ("responses", 120),
        ("chat/completions", 120),
    ],
)
def test_supported_endpoints(hooks, endpoint, expected_timeout):

    request = httpx.Request(
        "POST",
        f"https://api.openai.com/v1/{endpoint}",
        json={"model": "gpt-4o", "input": "Test"},
    )

    with patch(
        "utils.api_request_hooks.estimate_request_tokens",
        return_value=100,
    ):
        hooks.before_request(request)

    hooks.rate_limiter.acquire.assert_called_once_with(
        "gpt-4o", 100
    )

    assert request.extensions["timeout"] == (
        httpx.Timeout(expected_timeout).as_dict()
    )


@pytest.mark.parametrize(
    "endpoint, expected_timeout",
    [
        ("embeddings", 30),
        ("responses", 180),
        ("chat/completions", 180),
    ],
)
def test_async_request(hooks, endpoint, expected_timeout):

    request = httpx.Request(
        "POST",
        f"https://api.openai.com/v1/{endpoint}",
        json={"model": "gpt-4o", "input": "Test"},
    )

    with patch(
        "utils.api_request_hooks.estimate_request_tokens",
        return_value=200,
    ):
        asyncio.run(hooks.before_request_async(request))

    hooks.rate_limiter.acquire_async.assert_awaited_once_with(
        "gpt-4o", 200
    )

    assert request.extensions["timeout"] == (
        httpx.Timeout(expected_timeout).as_dict()
    )


def test_unsupported_endpoint(hooks):

    request = httpx.Request(
        "POST",
        "https://api.openai.com/v1/files",
    )

    hooks.before_request(request)

    hooks.rate_limiter.acquire.assert_not_called()
    assert "timeout" not in request.extensions


def test_get_request(hooks):

    request = httpx.Request(
        "GET",
        "https://api.openai.com/v1/models",
    )

    hooks.before_request(request)

    hooks.rate_limiter.acquire.assert_not_called()
    assert "timeout" not in request.extensions


def test_missing_model(hooks):

    request = httpx.Request(
        "POST",
        "https://api.openai.com/v1/responses",
        json={"input": "Test"},
    )

    with pytest.raises(ValueError):
        hooks.before_request(request)

    hooks.rate_limiter.acquire.assert_not_called()