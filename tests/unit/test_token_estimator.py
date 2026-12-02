import socket

import pytest

from utils.token_estimator import estimate_request_tokens


def test_offline_network_guard_blocks_external_connections():
    with socket.socket() as connection:
        with pytest.raises(AssertionError, match="External network is disabled"):
            connection.connect(("203.0.113.1", 443))


def test_embedding_token_estimation():
    tokens = estimate_request_tokens(
        "text-embedding-3-small",
        {"input": "Insurance policy coverage"},
    )

    assert tokens > 0


@pytest.mark.parametrize(
    "output_field",
    [
        "max_output_tokens",
        "max_completion_tokens",
        "max_tokens",
    ],
)
def test_output_token_budget(output_field):
    payload = {
        "input": "Explain insurance coverage",
        output_field: 1000,
    }

    tokens = estimate_request_tokens("gpt-4o", payload)

    assert tokens > 1000


def test_default_output_budget():
    payload = {"input": "Explain insurance coverage"}

    tokens = estimate_request_tokens(
        "gpt-4o",
        payload,
        default_output_tokens=4096,
    )

    assert tokens > 4096


def test_larger_input_requires_more_tokens():
    small = estimate_request_tokens(
        "text-embedding-3-small",
        {"input": "Insurance"},
    )

    large = estimate_request_tokens(
        "text-embedding-3-small",
        {"input": "Insurance coverage and exclusions " * 100},
    )

    assert large > small


@pytest.mark.parametrize("budget", [0, -100, "invalid"])
def test_invalid_output_budget(budget):
    with pytest.raises(ValueError):
        estimate_request_tokens(
            "gpt-4o",
            {"input": "Insurance", "max_output_tokens": budget},
        )


def test_unknown_model_encoding_fallback():
    tokens = estimate_request_tokens(
        "unknown-model",
        {"input": "Insurance"},
    )

    assert tokens > 0