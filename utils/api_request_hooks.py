import json
import time

import httpx

from config.reliability_schemas import TimeoutConfig
from utils.execution_context import current_http_attempt
from utils.rate_limiter import SlidingWindowRateLimiter
from utils.token_estimator import estimate_request_tokens


class APIRequestHooks:

    def __init__(
        self,
        rate_limiter: SlidingWindowRateLimiter,
        default_output_tokens: int,
        timeouts: TimeoutConfig,
    ):
        if default_output_tokens <= 0:
            raise ValueError("Output token budget must be positive")

        self.rate_limiter = rate_limiter
        self.default_output_tokens = default_output_tokens
        self.timeouts = timeouts

    def _get_request_details(
        self,
        request: httpx.Request,
    ) -> tuple[str, int] | None:

        if request.method != "POST":
            return None

        supported_endpoints = (
            "/embeddings",
            "/responses",
            "/chat/completions",
        )

        if not request.url.path.endswith(supported_endpoints):
            return None

        payload = json.loads(request.content)

        if not isinstance(payload, dict):
            raise ValueError("Invalid API request payload")

        model = payload.get("model")

        if not isinstance(model, str) or not model:
            raise ValueError("API request model is missing")

        estimated_tokens = estimate_request_tokens(
            model=model,
            payload=payload,
            default_output_tokens=self.default_output_tokens,
        )

        return model, estimated_tokens

    def _apply_timeout(
        self,
        request: httpx.Request,
        default_timeout: int,
    ) -> None:

        if request.url.path.endswith("/embeddings"):
            timeout = self.timeouts.embedding_seconds
        else:
            timeout = default_timeout

        request.extensions["timeout"] = (
            httpx.Timeout(timeout).as_dict()
        )

    def before_request(
        self,
        request: httpx.Request,
    ) -> None:

        details = self._get_request_details(request)

        if details is not None:
            model, estimated_tokens = details

            self._apply_timeout(
                request,
                self.timeouts.generation_seconds,
            )

            attempt = current_http_attempt.get()
            start = time.perf_counter() if attempt is not None else None
            try:
                self.rate_limiter.acquire(model, estimated_tokens)
            finally:
                if attempt is not None:
                    attempt["rate_limiter_wait_seconds"] = time.perf_counter() - start

    async def before_request_async(
        self,
        request: httpx.Request,
    ) -> None:

        details = self._get_request_details(request)

        if details is not None:
            model, estimated_tokens = details

            self._apply_timeout(
                request,
                self.timeouts.judge_seconds,
            )

            attempt = current_http_attempt.get()
            start = time.perf_counter() if attempt is not None else None
            try:
                await self.rate_limiter.acquire_async(model, estimated_tokens)
            finally:
                if attempt is not None:
                    attempt["rate_limiter_wait_seconds"] = time.perf_counter() - start