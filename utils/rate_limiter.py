import asyncio
import logging
import math
import threading
import time

from collections import deque
from dataclasses import dataclass

from config.reliability_schemas import RateLimitingConfig


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RequestReservation:
    timestamp: float
    tokens: int


class SlidingWindowRateLimiter:

    def __init__(self, config: RateLimitingConfig):

        self.config = config
        self._lock = threading.Lock()

        self._windows = {
            model: deque()
            for model in config.models
        }

    def _reserve_or_wait(
        self,
        model: str,
        estimated_tokens: int,
    ) -> float:

        if estimated_tokens <= 0:
            raise ValueError(
                "Estimated tokens must be positive"
            )

        if not self.config.enabled:
            return 0.0

        if model not in self.config.models:
            raise ValueError(
                "Rate limits are not configured for the model"
            )

        limits = self.config.models[model]

        rpm = math.floor(
            limits.requests_per_minute
            * self.config.safety_factor
        )

        tpm = math.floor(
            limits.tokens_per_minute
            * self.config.safety_factor
        )

        if estimated_tokens > tpm:
            raise ValueError(
                "Request exceeds configured token capacity"
            )

        with self._lock:

            now = time.monotonic()
            window = self._windows[model]
            window_seconds = self.config.window_seconds

            while (
                window
                and now - window[0].timestamp >= window_seconds
            ):
                window.popleft()

            request_count = len(window)

            token_count = sum(
                entry.tokens for entry in window
            )

            if (
                request_count < rpm
                and token_count + estimated_tokens <= tpm
            ):
                window.append(
                    RequestReservation(
                        timestamp=now,
                        tokens=estimated_tokens,
                    )
                )

                return 0.0

            for entry in window:

                request_count -= 1
                token_count -= entry.tokens

                if (
                    request_count < rpm
                    and token_count + estimated_tokens <= tpm
                ):
                    return max(
                        0.001,
                        entry.timestamp + window_seconds - now,
                    )

            raise RuntimeError(
                "Unable to calculate rate limiter wait time"
            )

    def acquire(
        self,
        model: str,
        estimated_tokens: int,
    ) -> None:

        while True:

            wait_seconds = self._reserve_or_wait(
                model,
                estimated_tokens,
            )

            if wait_seconds == 0:
                return

            logger.debug(
                "Rate limit reached | Waiting %.2f seconds",
                wait_seconds,
            )

            time.sleep(wait_seconds)

    async def acquire_async(
        self,
        model: str,
        estimated_tokens: int,
    ) -> None:

        while True:

            wait_seconds = self._reserve_or_wait(
                model,
                estimated_tokens,
            )

            if wait_seconds == 0:
                return

            logger.debug(
                "Rate limit reached | Waiting %.2f seconds",
                wait_seconds,
            )

            await asyncio.sleep(wait_seconds)