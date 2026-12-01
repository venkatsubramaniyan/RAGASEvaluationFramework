import asyncio

import httpx
import pytest

from utils.api_response_hooks import APIResponseHooks


@pytest.mark.parametrize("field", ["code", "type"])
def test_insufficient_quota(field):

    response = httpx.Response(
        status_code=429,
        json={"error": {field: "insufficient_quota"}},
    )

    APIResponseHooks().after_response(response)

    assert response.headers["x-should-retry"] == "false"


def test_temporary_rate_limit():

    response = httpx.Response(
        status_code=429,
        json={"error": {"code": "rate_limit_exceeded"}},
    )

    APIResponseHooks().after_response(response)

    assert "x-should-retry" not in response.headers


@pytest.mark.parametrize("status_code", [200, 400, 401, 503])
def test_other_status_codes(status_code):

    response = httpx.Response(
        status_code=status_code,
        json={},
    )

    APIResponseHooks().after_response(response)

    assert "x-should-retry" not in response.headers


def test_invalid_response_body():

    response = httpx.Response(
        status_code=429,
        text="Invalid JSON response",
    )

    APIResponseHooks().after_response(response)

    assert "x-should-retry" not in response.headers


def test_async_insufficient_quota():

    response = httpx.Response(
        status_code=429,
        json={"error": {"code": "insufficient_quota"}},
    )

    asyncio.run(
        APIResponseHooks().after_response_async(response)
    )

    assert response.headers["x-should-retry"] == "false"