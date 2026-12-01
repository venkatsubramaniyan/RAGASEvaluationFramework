from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from config.reliability_schemas import RateLimitingConfig
from utils.rate_limiter import SlidingWindowRateLimiter


MODEL = "test-model"


def create_limiter(
    rpm=3,
    tpm=100,
    safety_factor=1.0,
    enabled=True,
):
    config = RateLimitingConfig(
        enabled=enabled,
        window_seconds=60,
        safety_factor=safety_factor,
        models={
            MODEL: {
                "requests_per_minute": rpm,
                "tokens_per_minute": tpm,
            }
        },
    )

    return SlidingWindowRateLimiter(config)


def test_request_limit():

    limiter = create_limiter()

    with patch("utils.rate_limiter.time.monotonic", return_value=100):

        for _ in range(3):
            assert limiter._reserve_or_wait(MODEL, 10) == 0

        assert limiter._reserve_or_wait(MODEL, 10) == 60


def test_token_limit():

    limiter = create_limiter(rpm=10, tpm=100)

    with patch("utils.rate_limiter.time.monotonic", return_value=100):

        assert limiter._reserve_or_wait(MODEL, 60) == 0
        assert limiter._reserve_or_wait(MODEL, 40) == 0
        assert limiter._reserve_or_wait(MODEL, 10) == 60


def test_sliding_window_expiry():

    limiter = create_limiter(rpm=1)

    with patch("utils.rate_limiter.time.monotonic") as clock:

        clock.return_value = 100
        assert limiter._reserve_or_wait(MODEL, 10) == 0

        clock.return_value = 145
        assert limiter._reserve_or_wait(MODEL, 10) == 15

        clock.return_value = 160
        assert limiter._reserve_or_wait(MODEL, 10) == 0


def test_safety_factor():

    limiter = create_limiter(
        rpm=5,
        safety_factor=0.8,
    )

    with patch("utils.rate_limiter.time.monotonic", return_value=100):

        for _ in range(4):
            assert limiter._reserve_or_wait(MODEL, 10) == 0

        assert limiter._reserve_or_wait(MODEL, 10) == 60


def test_oversized_token_request():

    limiter = create_limiter(tpm=100)

    with pytest.raises(ValueError):
        limiter.acquire(MODEL, 101)


def test_unknown_model():

    limiter = create_limiter()

    with pytest.raises(ValueError):
        limiter.acquire("unknown-model", 10)


def test_disabled_rate_limiter():

    limiter = create_limiter(enabled=False)

    for _ in range(10):
        assert limiter._reserve_or_wait(MODEL, 10) == 0


def test_concurrent_reservations():

    limiter = create_limiter(rpm=3, tpm=1000)

    with patch("utils.rate_limiter.time.monotonic", return_value=100):

        with ThreadPoolExecutor(max_workers=10) as executor:

            results = list(
                executor.map(
                    lambda _: limiter._reserve_or_wait(MODEL, 10),
                    range(10),
                )
            )

    assert results.count(0.0) == 3
    assert results.count(60.0) == 7