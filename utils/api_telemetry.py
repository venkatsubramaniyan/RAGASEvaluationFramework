import asyncio
import json
import re
import time

import httpx

from utils.execution_context import current_context, current_http_attempt, current_sdk_request
from utils.telemetry import TelemetryError, calculate_cost, new_id, timestamp


_ENDPOINTS = ("/embeddings", "/responses", "/chat/completions")


def _integer(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def parse_usage(payload: object, endpoint: str) -> dict | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("usage"), dict):
        return None
    usage = payload["usage"]
    if endpoint == "/responses":
        input_tokens = _integer(usage.get("input_tokens"))
        output_tokens = _integer(usage.get("output_tokens"))
        input_details = usage.get("input_tokens_details")
        output_details = usage.get("output_tokens_details")
    else:
        input_tokens = _integer(usage.get("prompt_tokens"))
        output_tokens = 0 if endpoint == "/embeddings" else _integer(usage.get("completion_tokens"))
        input_details = usage.get("prompt_tokens_details")
        output_details = usage.get("completion_tokens_details")
    total = _integer(usage.get("total_tokens"))
    cached = _integer(input_details.get("cached_tokens")) if isinstance(input_details, dict) else None
    reasoning = _integer(output_details.get("reasoning_tokens")) if isinstance(output_details, dict) else None
    if (input_tokens is None or output_tokens is None or total is None
            or total != input_tokens + output_tokens
            or (cached is not None and cached > input_tokens)
            or (reasoning is not None and reasoning > output_tokens)):
        return None
    return {
        "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total,
        "cached_input_tokens": cached, "reasoning_tokens": reasoning,
    }


def _details(request: httpx.Request):
    context = current_context.get()
    endpoint = next((value for value in _ENDPOINTS if request.url.path.endswith(value)), None)
    if context is None or request.method != "POST" or endpoint is None:
        return None
    try:
        body = json.loads(request.content)
    except (ValueError, UnicodeError, httpx.RequestNotRead):
        body = None
    model = body.get("model") if isinstance(body, dict) else None
    if (not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", model)
            or model.lower().startswith(("sk-", "key-", "secret-"))):
        model = "<unavailable>"
    retry = request.headers.get("x-stainless-retry-count", "0")
    retry_index = int(retry) if retry.isascii() and retry.isdigit() else 0
    sdk_request_id = current_sdk_request.get()
    if retry_index == 0 or sdk_request_id is None:
        sdk_request_id = new_id()
        current_sdk_request.set(sdk_request_id)
    return {
        "endpoint": endpoint, "model": model,
        "logical_call_id": context.logical_call_id or sdk_request_id,
        "sdk_request_id": sdk_request_id, "sdk_retry_index": retry_index,
        "http_attempt_id": new_id(), "operation": (
            "embedding" if endpoint == "/embeddings" else (context.operation or "llm")
        ),
        "component": context.operation or context.pipeline,
        "started_at": timestamp(), "rate_limiter_wait_seconds": 0.0,
    }


def _finish(context, details, start, response=None, error=None):
    usage = None
    request_id = None
    status = None
    failure = None
    if response is not None:
        status = response.status_code
        candidate = response.headers.get("x-request-id")
        if candidate and re.fullmatch(r"req_[a-f0-9]{32}", candidate):
            request_id = candidate
        if response.is_stream_consumed:
            try:
                body = response.json()
            except (ValueError, UnicodeError):
                body = None
            usage = parse_usage(body, details["endpoint"])
        if status >= 400:
            failure = "authentication" if status in (401, 403) else (
                "rate_limit" if status == 429 else ("server_error" if status >= 500 else "http_error")
            )
    elif isinstance(error, asyncio.CancelledError):
        failure = "cancelled"
    elif isinstance(error, httpx.TimeoutException):
        failure = "timeout"
    elif isinstance(error, httpx.TransportError):
        failure = "network_error"
    else:
        failure = "request_error"
    context.telemetry.record(
        "http_attempt", **details, status_code=status, failure=failure,
        duration_seconds=time.perf_counter() - start, provider_request_id=request_id,
        usage=usage, cost=calculate_cost(usage, details["model"], context.telemetry.pricing),
        pricing_id=context.telemetry.pricing_id,
    )


class TelemetryHTTPClient(httpx.Client):
    def send(self, request: httpx.Request, **kwargs):
        details = _details(request)
        if details is None:
            return super().send(request, **kwargs)
        context = current_context.get()
        start = time.perf_counter()
        token = current_http_attempt.set(details)
        try:
            try:
                response = super().send(request, **kwargs)
            except BaseException as exc:
                _finish(context, details, start, error=exc)
                raise
            try:
                _finish(context, details, start, response=response)
            except TelemetryError:
                response.close()
                raise
            return response
        finally:
            current_http_attempt.reset(token)


class AsyncTelemetryHTTPClient(httpx.AsyncClient):
    async def send(self, request: httpx.Request, **kwargs):
        details = _details(request)
        if details is None:
            return await super().send(request, **kwargs)
        context = current_context.get()
        start = time.perf_counter()
        token = current_http_attempt.set(details)
        try:
            try:
                response = await super().send(request, **kwargs)
            except BaseException as exc:
                _finish(context, details, start, error=exc)
                raise
            try:
                _finish(context, details, start, response=response)
            except TelemetryError:
                await response.aclose()
                raise
            return response
        finally:
            current_http_attempt.reset(token)
