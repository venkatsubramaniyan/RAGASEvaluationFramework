import asyncio
import socket
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai
import pytest
import yaml
from pydantic import BaseModel

import utils.openai_client_factory as factory_module
from config.reliability_schemas import RateLimitingConfig
from utils.exception_classification import classify_exception
from utils.openai_client_factory import OpenAIClientFactory
from utils.rate_limiter import SlidingWindowRateLimiter


pytestmark = pytest.mark.integration
MODEL = "text-embedding-3-small"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    connect = socket.socket.connect

    def offline_connect(sock, address):
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return connect(sock, address)
        raise AssertionError("External network is disabled")

    monkeypatch.setattr(socket.socket, "connect", offline_connect)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    monkeypatch.setattr(factory_module, "_limiters", {})
    monkeypatch.setattr(
        openai._base_client.SyncAPIClient, "_sleep_for_retry", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        openai._base_client.AsyncAPIClient, "_sleep_for_retry", AsyncMock()
    )


def embedding_response():
    return httpx.Response(200, json={
        "object": "list",
        "model": MODEL,
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    })


def completion_response(valid):
    return httpx.Response(200, json={
        "id": "synthetic",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": '{"value": 7}' if valid else '{"value": "invalid"}',
            },
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


def sync_client(factory, handler):
    client = factory.create_sync_client()
    client._client._transport.close()
    for transport in client._client._mounts.values():
        if transport is not None:
            transport.close()
    client._client._mounts.clear()
    client._client._transport = httpx.MockTransport(handler)
    return client


async def install_async_transport(client, handler):
    await client._client._transport.aclose()
    for transport in client._client._mounts.values():
        if transport is not None:
            await transport.aclose()
    client._client._mounts.clear()
    client._client._transport = httpx.MockTransport(handler)


async def async_client(factory, handler):
    client = await factory.create_async_client()
    await install_async_transport(client, handler)
    return client


def response_handler(scenario, attempts):
    def respond(request):
        attempts.append(request.extensions["timeout"]["read"])
        if scenario == "network":
            raise httpx.ConnectError("synthetic", request=request)
        if scenario == "timeout":
            raise httpx.ReadTimeout("synthetic", request=request)
        if scenario == "auth":
            return httpx.Response(401, json={"error": {"message": "synthetic"}})
        if scenario == "quota":
            return httpx.Response(429, json={
                "error": {"code": "insufficient_quota", "message": "synthetic"}
            })
        if scenario in ("rate", "server") and len(attempts) <= 3:
            status = 429 if scenario == "rate" else 503
            return httpx.Response(status, json={
                "error": {"code": "rate_limit_exceeded", "message": "synthetic"}
            })
        return embedding_response()

    return respond


@pytest.mark.parametrize(
    "scenario,count,error",
    [
        ("success", 1, None),
        ("auth", 1, openai.AuthenticationError),
        ("quota", 1, openai.RateLimitError),
        ("rate", 4, None),
        ("server", 4, None),
        ("network", 4, openai.APIConnectionError),
        ("timeout", 4, openai.APITimeoutError),
    ],
)
def test_sync_factory_requests_and_cleanup(scenario, count, error):
    factory = OpenAIClientFactory()
    attempts = []
    client = sync_client(factory, response_handler(scenario, attempts))
    with patch.object(factory.rate_limiter, "acquire", wraps=factory.rate_limiter.acquire) as reserve:
        if error is None:
            with client:
                result = client.embeddings.create(model=MODEL, input="synthetic", timeout=1)
            assert result.data[0].embedding == [0.1, 0.2]
        else:
            with pytest.raises(error) as failure:
                with client:
                    client.embeddings.create(model=MODEL, input="synthetic", timeout=1)
            assert type(failure.value) is error
    assert client.is_closed()
    assert len(attempts) == reserve.call_count == count
    assert attempts == [factory.config.timeouts.embedding_seconds] * count


@pytest.mark.parametrize("scenario,exception,failure", [
    ("timeout", openai.APITimeoutError, "timeout"),
    ("network", openai.APIConnectionError, "network_error"),
])
def test_telemetry_records_http_retries_and_transport_failures(
    tmp_path, scenario, exception, failure
):
    from utils.execution_context import execution_scope
    from utils.telemetry import telemetry_run

    factory = OpenAIClientFactory()
    attempts = []
    path = tmp_path / "run.jsonl"
    with telemetry_run(path, "dataset_generation", "run") as run:
        with execution_scope(sample_id="sample-1", sample_attempt_id="attempt-1"):
            client = sync_client(factory, response_handler("server", attempts))
            with client:
                client.embeddings.create(model=MODEL, input="private synthetic prompt")
        with execution_scope(sample_id="sample-2", sample_attempt_id="attempt-2"):
            client = sync_client(factory, response_handler(scenario, []))
            with client, pytest.raises(exception):
                client.embeddings.create(model=MODEL, input="private synthetic prompt")
    summary = __import__("json").loads(run.summary_path.read_text(encoding="utf-8"))
    assert summary["totals"]["http_attempts"] == 8
    assert summary["totals"]["http_retries"] == 6
    assert summary["totals"]["embedding_calls"] == 2
    assert summary["totals"]["input_tokens"] == 1
    assert not summary["totals"]["usage_complete"]
    assert [item["failure"] for item in summary["http_attempts"][-4:]] == [failure] * 4
    assert "private synthetic prompt" not in path.read_text(encoding="utf-8")


def test_responses_sdk_provider_usage_is_recorded(tmp_path):
    import json
    from utils.telemetry import telemetry_run

    factory = OpenAIClientFactory()
    client = sync_client(factory, lambda _request: httpx.Response(200, json={
        "id": "response-id", "object": "response", "created_at": 0, "status": "completed",
        "model": "gpt-4o", "output": [],
        "usage": {
            "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 4},
            "output_tokens_details": {"reasoning_tokens": 2},
        },
    }, headers={"x-request-id": "req_0123456789abcdef0123456789abcdef"}))
    with telemetry_run(tmp_path / "run.jsonl", "dataset_generation", "run") as run:
        with client:
            client.responses.create(model="gpt-4o", input="private response input")
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    assert summary["totals"]["input_tokens"] == 10
    assert summary["totals"]["output_tokens"] == 5
    assert summary["totals"]["total_tokens"] == 15
    assert summary["totals"]["cached_input_tokens"] == 4
    assert summary["totals"]["reasoning_tokens"] == 2
    assert summary["http_attempts"][0]["provider_request_id"] == "req_0123456789abcdef0123456789abcdef"
    assert "private response input" not in (tmp_path / "run.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "scenario,count,error",
    [
        ("success", 1, None),
        ("auth", 1, openai.AuthenticationError),
        ("quota", 1, openai.RateLimitError),
        ("rate", 4, None),
        ("server", 4, None),
        ("network", 4, openai.APIConnectionError),
        ("timeout", 4, openai.APITimeoutError),
    ],
)
def test_async_factory_requests_and_cleanup(scenario, count, error):
    async def verify():
        factory = OpenAIClientFactory()
        attempts = []
        client = await async_client(factory, response_handler(scenario, attempts))
        with patch.object(
            factory.rate_limiter, "acquire_async", wraps=factory.rate_limiter.acquire_async
        ) as reserve:
            if error is None:
                async with client:
                    result = await client.embeddings.create(
                        model=MODEL, input="synthetic", timeout=1
                    )
                assert result.data[0].embedding == [0.1, 0.2]
            else:
                with pytest.raises(error) as failure:
                    async with client:
                        await client.embeddings.create(model=MODEL, input="synthetic", timeout=1)
                assert type(failure.value) is error
        assert client.is_closed()
        assert len(attempts) == reserve.await_count == count
        assert attempts == [factory.config.timeouts.embedding_seconds] * count

    asyncio.run(verify())


def test_sync_factory_closes_transport_if_sdk_initialization_fails(monkeypatch):
    created = []

    def fail(**kwargs):
        created.append(kwargs["http_client"])
        raise RuntimeError("synthetic")

    monkeypatch.setattr(factory_module, "OpenAI", fail)
    with pytest.raises(RuntimeError):
        OpenAIClientFactory().create_sync_client()
    assert created[0].is_closed


def test_async_factory_closes_transport_if_sdk_initialization_fails(monkeypatch):
    async def verify():
        created = []

        def fail(**kwargs):
            created.append(kwargs["http_client"])
            raise RuntimeError("synthetic")

        monkeypatch.setattr(factory_module, "AsyncOpenAI", fail)
        with pytest.raises(RuntimeError):
            await OpenAIClientFactory().create_async_client()
        assert created[0].is_closed

    asyncio.run(verify())


def test_shared_factory_limits_and_configuration_isolation(tmp_path, monkeypatch):
    config = OpenAIClientFactory().config.model_dump(mode="json")
    config["rate_limiting"]["safety_factor"] = 1.0
    config["rate_limiting"]["models"] = {
        MODEL: {"requests_per_minute": 1, "tokens_per_minute": 1000}
    }
    path = tmp_path / "reliability.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    first = OpenAIClientFactory(str(path))
    second = OpenAIClientFactory(str(path))
    assert first.rate_limiter is second.rate_limiter

    monkeypatch.setattr("utils.rate_limiter.time.monotonic", lambda: 100.0)
    assert first.rate_limiter._reserve_or_wait(MODEL, 10) == 0
    assert second.rate_limiter._reserve_or_wait(MODEL, 10) == 60

    config["timeouts"]["judge_seconds"] += 1
    other_path = tmp_path / "other.yaml"
    other_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    other = OpenAIClientFactory(str(other_path))
    assert other.rate_limiter is not first.rate_limiter
    assert other.rate_limiter._reserve_or_wait(MODEL, 10) == 0


def test_concurrent_factory_creation_shares_one_limiter():
    with ThreadPoolExecutor(max_workers=8) as executor:
        factories = list(executor.map(lambda _: OpenAIClientFactory(), range(16)))
    assert all(factory.rate_limiter is factories[0].rate_limiter for factory in factories)


def test_configured_output_reservation(tmp_path):
    config = OpenAIClientFactory().config.model_dump(mode="json")
    config["default_output_tokens"] = 25
    path = tmp_path / "reliability.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    factory = OpenAIClientFactory(str(path))
    request = httpx.Request(
        "POST", "https://api.openai.com/v1/responses",
        json={"model": "gpt-4o", "input": "synthetic"},
    )
    with patch.object(factory.rate_limiter, "acquire") as reserve:
        factory.hooks.before_request(request)
    assert factory.hooks.default_output_tokens == 25
    assert 25 < reserve.call_args.args[1] < 4096


def test_default_output_reservation_when_config_omits_it(tmp_path):
    config = OpenAIClientFactory().config.model_dump(mode="json")
    del config["default_output_tokens"]
    path = tmp_path / "reliability.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert OpenAIClientFactory(str(path)).hooks.default_output_tokens == 4096


def test_sync_generation_uses_configured_timeout():
    factory = OpenAIClientFactory()
    attempts = []

    def respond(request):
        attempts.append(request.extensions["timeout"]["read"])
        return completion_response(True)

    with sync_client(factory, respond) as client:
        client.chat.completions.create(
            model="gpt-4o", messages=[{"role": "user", "content": "synthetic"}], timeout=1
        )
    assert attempts == [factory.config.timeouts.generation_seconds]
    assert client.is_closed()


def one_request_limiter(enabled=True):
    return SlidingWindowRateLimiter(RateLimitingConfig(
        enabled=enabled,
        window_seconds=60,
        safety_factor=1,
        models={MODEL: {"requests_per_minute": 1, "tokens_per_minute": 100}},
    ))


def test_disabled_limiting_allows_unknown_model():
    limiter = one_request_limiter(enabled=False)
    limiter.acquire("unknown-model", 1)
    asyncio.run(limiter.acquire_async("unknown-model", 1))
    assert not limiter._windows[MODEL]


def test_synchronous_wait_rechecks_capacity(monkeypatch):
    limiter = one_request_limiter()
    now = [100.0]
    waits = []
    monkeypatch.setattr("utils.rate_limiter.time.monotonic", lambda: now[0])

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("utils.rate_limiter.time.sleep", sleep)
    limiter.acquire(MODEL, 1)
    limiter.acquire(MODEL, 1)
    assert waits == [60]
    assert len(limiter._windows[MODEL]) == 1


def test_async_wait_and_cancellation(monkeypatch):
    async def verify():
        limiter = one_request_limiter()
        now = [100.0]
        waits = []
        monkeypatch.setattr("utils.rate_limiter.time.monotonic", lambda: now[0])

        async def advance(seconds):
            waits.append(seconds)
            now[0] += seconds

        monkeypatch.setattr("utils.rate_limiter.asyncio.sleep", advance)
        await limiter.acquire_async(MODEL, 1)
        await limiter.acquire_async(MODEL, 1)
        assert waits == [60]
        assert len(limiter._windows[MODEL]) == 1

        waiting = asyncio.Event()

        async def block(_seconds):
            waiting.set()
            await asyncio.Event().wait()

        monkeypatch.setattr("utils.rate_limiter.asyncio.sleep", block)
        task = asyncio.create_task(limiter.acquire_async(MODEL, 1))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(limiter._windows[MODEL]) == 1

    asyncio.run(verify())


class StructuredResult(BaseModel):
    value: int


async def create_judge(monkeypatch, factory, handler):
    import evaluation.judge as judge_module

    original = factory.create_async_client

    async def create():
        client = await original()
        await install_async_transport(client, handler)
        return client

    monkeypatch.setenv("SYNTHETIC_JUDGE", "gpt-4o")
    monkeypatch.setenv("SYNTHETIC_EMBEDDING", MODEL)
    monkeypatch.setattr(judge_module, "load_dotenv", lambda *_args: None)
    monkeypatch.setattr(judge_module, "OpenAIClientFactory", lambda: factory)
    monkeypatch.setattr(factory, "create_async_client", create)
    settings = SimpleNamespace(
        judge_model_env="SYNTHETIC_JUDGE",
        embedding_model_env="SYNTHETIC_EMBEDDING",
        judge_max_completion_tokens=None,
    )
    judge, embeddings, client = await judge_module.build_judge(settings)
    return judge, embeddings, client


def test_telemetry_groups_instructor_and_sdk_retries(tmp_path, monkeypatch):
    import json
    from utils.execution_context import execution_scope
    from utils.telemetry import telemetry_run

    async def verify():
        factory = OpenAIClientFactory()
        attempts = []

        def respond(request):
            attempts.append(1)
            if len(attempts) in (1, 3):
                return httpx.Response(503, json={"error": {"message": "private error"}})
            return completion_response(len(attempts) == 4)

        with telemetry_run(tmp_path / "run.jsonl", "evaluation_scoring", "run") as run:
            with execution_scope(sample_id="s", sample_attempt_id="a", metric="faithfulness"):
                judge, _, client = await create_judge(monkeypatch, factory, respond)
                try:
                    result = await judge.agenerate("private prompt", StructuredResult)
                    assert result.value == 7
                finally:
                    await client.close()
        summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
        totals = summary["samples"]["s"]["metrics"]["faithfulness"]["totals"]
        assert totals["logical_llm_calls"] == 1
        assert totals["http_attempts"] == 4
        assert totals["http_retries"] == 2
        assert totals["structured_output_retries"] == 1
        assert totals["input_tokens"] == 2
        assert totals["output_tokens"] == 2
        assert len({item["logical_call_id"] for item in summary["http_attempts"]}) == 1
        events = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()]
        calls = [item for item in events if item["event"].startswith("logical_call_")]
        assert [item["event"] for item in calls] == [
            "logical_call_started", "logical_call_finished",
        ]
        assert calls[1]["status"] == "completed"
        assert calls[0]["logical_call_id"] == calls[1]["logical_call_id"]
        assert calls[0]["logical_call_id"] == summary["http_attempts"][0]["logical_call_id"]
        assert "private prompt" not in (tmp_path / "run.jsonl").read_text(encoding="utf-8")

    asyncio.run(verify())


@pytest.mark.parametrize("combined,expected", [(False, 4), (True, 16)])
def test_real_ragas_judge_structured_retries(monkeypatch, combined, expected):
    async def verify():
        factory = OpenAIClientFactory()
        attempts = []

        def respond(request):
            attempts.append(request.extensions["timeout"]["read"])
            if combined and len(attempts) % 4:
                return httpx.Response(503, json={"error": {"message": "synthetic"}})
            return completion_response(len(attempts) == expected)

        judge, _embeddings, client = await create_judge(monkeypatch, factory, respond)
        try:
            with patch.object(
                factory.rate_limiter, "acquire_async", wraps=factory.rate_limiter.acquire_async
            ) as reserve:
                result = await judge.agenerate("synthetic", StructuredResult)
            assert result.value == 7
            assert len(attempts) == reserve.await_count == expected
            assert attempts == [factory.config.timeouts.judge_seconds] * expected
        finally:
            await client.close()
        assert client.is_closed()

    asyncio.run(verify())


@pytest.mark.parametrize(
    "status,code,expected",
    [(401, "invalid_api_key", "AuthenticationError"),
     (429, "insufficient_quota", "RateLimitError")],
)
def test_ragas_wrapped_failures_are_classified(monkeypatch, status, code, expected):
    async def verify():
        factory = OpenAIClientFactory()
        attempts = []

        def respond(_request):
            attempts.append(1)
            return httpx.Response(status, json={"error": {"code": code, "message": "synthetic secret"}})

        judge, _embeddings, client = await create_judge(monkeypatch, factory, respond)
        try:
            with patch.object(
                factory.rate_limiter, "acquire_async", wraps=factory.rate_limiter.acquire_async
            ) as reserve:
                with pytest.raises(Exception) as failure:
                    await judge.agenerate("synthetic", StructuredResult)
            assert type(failure.value).__name__ == "InstructorRetryException"
            group = ExceptionGroup("synthetic secret", [ValueError("secret"), failure.value])
            assert classify_exception(group) == expected
            assert len(attempts) == reserve.await_count == 1
        finally:
            await client.close()
        assert client.is_closed()

    asyncio.run(verify())


def test_classifier_traverses_nested_groups_and_cycles_without_messages():
    request = httpx.Request("GET", "https://example.invalid")
    api_error = openai.APIConnectionError(request=request)
    wrapped = RuntimeError("synthetic secret")
    wrapped.__cause__ = api_error
    api_error.__cause__ = wrapped
    group = ExceptionGroup(
        "synthetic secret", [ValueError("secret"), ExceptionGroup("nested", [wrapped])]
    )
    assert classify_exception(group) == "APIConnectionError"
    assert classify_exception(ValueError("synthetic secret")) == "ValueError"


def test_ragas_judge_initialization_failure_closes_client(monkeypatch):
    async def verify():
        import evaluation.judge as judge_module

        factory = OpenAIClientFactory()
        created = []
        original = factory.create_async_client

        async def create():
            client = await original()
            created.append(client)
            return client

        monkeypatch.setenv("SYNTHETIC_JUDGE", "gpt-4o")
        monkeypatch.setenv("SYNTHETIC_EMBEDDING", MODEL)
        monkeypatch.setattr(judge_module, "load_dotenv", lambda *_args: None)
        monkeypatch.setattr(judge_module, "OpenAIClientFactory", lambda: factory)
        monkeypatch.setattr(factory, "create_async_client", create)
        monkeypatch.setattr(judge_module, "llm_factory", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("synthetic")))
        settings = SimpleNamespace(
            judge_model_env="SYNTHETIC_JUDGE",
            embedding_model_env="SYNTHETIC_EMBEDDING",
            judge_max_completion_tokens=None,
        )
        with pytest.raises(RuntimeError):
            await judge_module.build_judge(settings)
        assert created[0].is_closed()

    asyncio.run(verify())
