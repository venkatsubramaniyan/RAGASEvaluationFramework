import json
import threading

from openai import OpenAI, AsyncOpenAI

from config.reliability_schemas import APIReliabilityConfig
from utils.api_request_hooks import APIRequestHooks
from utils.api_response_hooks import APIResponseHooks
from utils.api_telemetry import TelemetryHTTPClient, AsyncTelemetryHTTPClient
from utils.config_loader import load_config
from utils.rate_limiter import SlidingWindowRateLimiter


_limiters: dict[str, SlidingWindowRateLimiter] = {}
_limiters_lock = threading.Lock()


class OpenAIClientFactory:

    def __init__(
        self,
        config_path: str = "config/api_reliability.yaml",
        default_output_tokens: int | None = None,
    ):
        self.config = load_config(
            config_path,
            APIReliabilityConfig,
        )

        key = json.dumps(
            self.config.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        with _limiters_lock:
            if key not in _limiters:
                _limiters[key] = SlidingWindowRateLimiter(
                    self.config.rate_limiting.model_copy(deep=True)
                )
            self.rate_limiter = _limiters[key]

        self.hooks = APIRequestHooks(
            rate_limiter=self.rate_limiter,
            default_output_tokens=(
                self.config.default_output_tokens
                if default_output_tokens is None
                else default_output_tokens
            ),
            timeouts=self.config.timeouts,
        )

        self.response_hooks = APIResponseHooks()

    def create_sync_client(self) -> OpenAI:

        http_client = TelemetryHTTPClient(
            event_hooks={
                "request": [self.hooks.before_request],
                "response": [
                    self.response_hooks.after_response
                ],
            }
        )

        try:
            return OpenAI(
                http_client=http_client,
                timeout=self.config.timeouts.generation_seconds,
                max_retries=self.config.retry.max_retries,
            )
        except Exception:
            http_client.close()
            raise

    async def create_async_client(self) -> AsyncOpenAI:

        http_client = AsyncTelemetryHTTPClient(
            event_hooks={
                "request": [self.hooks.before_request_async],
                "response": [
                    self.response_hooks.after_response_async
                ],
            }
        )

        try:
            return AsyncOpenAI(
                http_client=http_client,
                timeout=self.config.timeouts.judge_seconds,
                max_retries=self.config.retry.max_retries,
            )
        except Exception:
            await http_client.aclose()
            raise