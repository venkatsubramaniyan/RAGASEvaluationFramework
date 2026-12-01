import json
from functools import lru_cache
from typing import Any

import tiktoken

from config.reliability_schemas import DEFAULT_OUTPUT_TOKENS


@lru_cache(maxsize=32)
def get_encoding(model: str):

    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def estimate_request_tokens(
    model: str,
    payload: dict[str, Any],
    default_output_tokens: int = DEFAULT_OUTPUT_TOKENS,
) -> int:

    encoding = get_encoding(model)

    serialized_payload = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    input_tokens = len(
        encoding.encode(
            serialized_payload,
            disallowed_special=(),
        )
    )

    if model.startswith("text-embedding-"):
        return max(1, input_tokens)

    output_tokens = payload.get("max_output_tokens")

    if output_tokens is None:
        output_tokens = payload.get("max_completion_tokens")

    if output_tokens is None:
        output_tokens = payload.get("max_tokens")

    if output_tokens is None:
        output_tokens = default_output_tokens

    if not isinstance(output_tokens, int) or output_tokens <= 0:
        raise ValueError("Invalid output token budget")

    return max(1, input_tokens + output_tokens)