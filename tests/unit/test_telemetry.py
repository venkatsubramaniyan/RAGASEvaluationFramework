import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from decimal import Decimal

import httpx
import pytest

from config.pricing_schemas import PricingConfig
from utils.api_telemetry import AsyncTelemetryHTTPClient, TelemetryHTTPClient, parse_usage
from utils.execution_context import execution_scope
from utils.telemetry import TelemetryError, calculate_cost, load_pricing, telemetry_run


@pytest.mark.parametrize(
    "endpoint,payload,expected",
    [
        ("/chat/completions", {
            "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }, (10, 5, 15, 4, 2)),
        ("/responses", {
            "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 4},
            "output_tokens_details": {"reasoning_tokens": 2},
        }, (10, 5, 15, 4, 2)),
        ("/embeddings", {"prompt_tokens": 10, "total_tokens": 10}, (10, 0, 10, None, None)),
    ],
)
def test_provider_usage_formats(endpoint, payload, expected):
    usage = parse_usage({"usage": payload}, endpoint)
    assert tuple(usage.values()) == expected


def test_unknown_invalid_and_cached_pricing():
    pricing = PricingConfig.model_validate({
        "version": "test", "currency": "USD",
        "models": {"m": {
            "input_per_million": "2", "cached_input_per_million": "0.5",
            "output_per_million": "4",
        }},
    })
    usage = {
        "input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
        "cached_input_tokens": 400, "reasoning_tokens": 20,
    }
    assert Decimal(calculate_cost(usage, "m", pricing)) == Decimal("0.0018")
    assert calculate_cost(usage, "unknown", pricing) is None
    usage["cached_input_tokens"] = None
    assert calculate_cost(usage, "m", pricing) is None
    usage.update(input_tokens=0, output_tokens=0, total_tokens=0, cached_input_tokens=0)
    assert Decimal(calculate_cost(usage, "m", pricing)) == 0
    assert parse_usage({"usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                    "total_tokens": 3}}, "/chat/completions") is None
    with pytest.raises(ValueError):
        PricingConfig.model_validate({
            "version": "test", "currency": "USD", "models": {"m": {
                "input_per_million": -1, "cached_input_per_million": 0, "output_per_million": 0,
            }},
        })


@pytest.mark.parametrize(
    "model,usage,rates,expected",
    [
        ("text-embedding-3-small", {
            "input_tokens": 1000, "output_tokens": 0, "total_tokens": 1000,
            "cached_input_tokens": None, "reasoning_tokens": None,
        }, ("0.02", "0.02", "0"), "0.00002"),
        ("gpt-4o-mini", {
            "input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
            "cached_input_tokens": 400, "reasoning_tokens": 20,
        }, ("0.15", "0.075", "0.60"), "0.00018"),
        ("gpt-4o", {
            "input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
            "cached_input_tokens": 400, "reasoning_tokens": 20,
        }, ("2.50", "1.25", "10.00"), "0.003"),
        ("gpt-5", {
            "input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
            "cached_input_tokens": 400, "reasoning_tokens": 20,
        }, ("1.25", "0.125", "10.00"), "0.0018"),
    ],
)
def test_configured_standard_pricing(model, usage, rates, expected):
    pricing, _ = load_pricing()
    model_pricing = pricing.models[model]
    assert (
        model_pricing.input_per_million, model_pricing.cached_input_per_million,
        model_pricing.output_per_million,
    ) == tuple(Decimal(rate) for rate in rates)
    assert Decimal(calculate_cost(usage, model, pricing)) == Decimal(expected)
    if usage["reasoning_tokens"] is not None:
        without_reasoning_detail = {**usage, "reasoning_tokens": 0}
        assert calculate_cost(without_reasoning_detail, model, pricing) == calculate_cost(
            usage, model, pricing
        )


def test_pricing_identity_and_cost_aggregates_across_resume(tmp_path, monkeypatch):
    import utils.telemetry as telemetry_module

    path = tmp_path / "run.jsonl"
    payload = {
        "usage": {
            "prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
            "prompt_tokens_details": {"cached_tokens": 400},
            "completion_tokens_details": {"reasoning_tokens": 20},
        },
    }

    def request(client, sample_id, sample_attempt_id, metric, model):
        with execution_scope(sample_id=sample_id, sample_attempt_id=sample_attempt_id, metric=metric):
            client.post("https://example.invalid/chat/completions", json={"model": model})

    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json=payload))
    with telemetry_run(path, "evaluation_scoring", "run") as first:
        with TelemetryHTTPClient(transport=transport) as client:
            request(client, "sample-1", "attempt-1", "faithfulness", "gpt-4o-mini")
            request(client, "sample-2", "attempt-2", "faithfulness", "gpt-4o")
    old_id = first.pricing_id
    pricing = first.pricing.model_copy(deep=True)
    pricing.version = "test-updated"
    pricing.models["gpt-4o-mini"].output_per_million = Decimal("1.20")
    monkeypatch.setattr(telemetry_module, "load_config", lambda *_args: pricing)

    with telemetry_run(path, "evaluation_scoring", "run", resume=True) as second:
        with TelemetryHTTPClient(transport=transport) as client:
            request(client, "sample-1", "attempt-3", "answer_relevancy", "gpt-4o-mini")

    summary = json.loads(second.summary_path.read_text(encoding="utf-8"))
    assert second.pricing_id != old_id
    assert [item["pricing_id"] for item in summary["http_attempts"]] == [
        old_id, old_id, second.pricing_id,
    ]
    assert [Decimal(item["cost"]) for item in summary["http_attempts"]] == [
        Decimal("0.00018"), Decimal("0.003"), Decimal("0.00024"),
    ]
    assert Decimal(summary["totals"]["cost_usd"]) == Decimal("0.00342")
    assert Decimal(summary["models"]["gpt-4o-mini"]["cost_usd"]) == Decimal("0.00042")
    assert Decimal(summary["samples"]["sample-1"]["totals"]["cost_usd"]) == Decimal("0.00042")
    assert Decimal(summary["samples"]["sample-2"]["totals"]["cost_usd"]) == Decimal("0.003")
    assert Decimal(summary["samples"]["sample-1"]["metrics"]["faithfulness"]["totals"]["cost_usd"]) == Decimal("0.00018")
    assert Decimal(summary["samples"]["sample-1"]["metrics"]["answer_relevancy"]["totals"]["cost_usd"]) == Decimal("0.00024")
    assert Decimal(summary["metrics"]["faithfulness"]["totals"]["cost_usd"]) == Decimal("0.00318")
    assert Decimal(summary["metrics"]["answer_relevancy"]["totals"]["cost_usd"]) == Decimal("0.00024")
    assert Decimal(summary["executions"][first.execution_id]["totals"]["cost_usd"]) == Decimal("0.00318")
    assert Decimal(summary["executions"][second.execution_id]["totals"]["cost_usd"]) == Decimal("0.00024")


def test_unknown_model_keeps_known_subtotal_but_unknown_total(tmp_path):
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json={
        "usage": {"prompt_tokens": 1000, "total_tokens": 1000},
    }))
    with telemetry_run(tmp_path / "run.jsonl", "ingestion", "run") as run:
        with TelemetryHTTPClient(transport=transport) as client:
            for model in ("text-embedding-3-small", "unconfigured-model"):
                client.post("https://example.invalid/embeddings", json={"model": model})
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    assert Decimal(summary["totals"]["known_cost_usd"]) == Decimal("0.00002")
    assert summary["totals"]["cost_usd"] is None
    assert not summary["totals"]["cost_complete"]
    assert summary["models"]["unconfigured-model"]["cost_usd"] is None


def test_threaded_persistence_attribution_and_sensitive_payloads(tmp_path):
    path = tmp_path / "run.telemetry.jsonl"
    secret = "SYNTHETIC_API_KEY_and_private_prompt"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={
        "usage": {"prompt_tokens": 2, "total_tokens": 2},
        "secret": secret,
    }, headers={"x-request-id": "req_synthetic"}))
    with telemetry_run(path, "dataset_generation", "run") as run:
        with TelemetryHTTPClient(transport=transport) as client:
            def sample(index):
                with execution_scope(sample_id=f"sample-{index}", sample_attempt_id=f"a-{index}",
                                     operation="retrieval"):
                    response = client.post("https://example.invalid/embeddings",
                                           json={"model": "m", "input": secret})
                    assert response.status_code == 200
                    run.record("sample", status="completed", duration_seconds=1.0)

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(copy_context().run, sample, i) for i in range(12)]
                for future in futures:
                    future.result()
    text = path.read_text(encoding="utf-8")
    assert secret not in text
    events = [json.loads(line) for line in text.splitlines()]
    attempts = [item for item in events if item["event"] == "http_attempt"]
    assert len(attempts) == 12
    assert {item["sample_id"] for item in attempts} == {f"sample-{i}" for i in range(12)}
    assert len({item["http_attempt_id"] for item in attempts}) == 12
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    assert summary["totals"]["input_tokens"] == 24
    assert summary["totals"]["cost_usd"] is None
    assert summary["samples"]["sample-0"]["components"]["retrieval"]["embedding_calls"] == 1


def test_resume_preserves_failed_attempts_and_reports_missing_history(tmp_path):
    path = tmp_path / "run.telemetry.jsonl"
    with pytest.raises(RuntimeError):
        with telemetry_run(path, "evaluation_scoring", "run") as run:
            with execution_scope(sample_id="sample-1", sample_attempt_id="a"):
                run.record("sample", status="failed", duration_seconds=1.0, scores={})
            raise RuntimeError("synthetic private message")
    with telemetry_run(path, "evaluation_scoring", "run", resume=True) as run:
        run.check_checkpoint_history(["sample-existing"])
        with execution_scope(sample_id="sample-1", sample_attempt_id="b"):
            run.record("sample", status="completed", duration_seconds=2.0, scores={"metric": 1.0})
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    executions = summary["samples"]["sample-1"]["executions"]
    assert [item["status"] for item in executions] == ["failed", "completed"]
    assert len({item["execution_id"] for item in executions}) == 2
    assert not summary["history_complete"]
    assert not summary["totals"]["usage_complete"]
    assert "synthetic private message" not in path.read_text(encoding="utf-8")


def test_recovering_truncated_or_unclean_telemetry_marks_usage_incomplete(tmp_path):
    path = tmp_path / "run.jsonl"
    with telemetry_run(path, "ingestion", "run"):
        pass
    with path.open("ab") as file:
        file.write(b'{"schema_version":1,"event":"http_attempt"')
    with telemetry_run(path, "ingestion", "run", resume=True) as run:
        pass
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    assert not summary["history_complete"]
    assert not summary["totals"]["usage_complete"]
    assert list(tmp_path.glob("run.jsonl.partial-*"))


def test_unclean_execution_marks_resume_incomplete(tmp_path):
    path = tmp_path / "run.jsonl"
    with telemetry_run(path, "ingestion", "run"):
        pass
    events = path.read_text(encoding="utf-8").splitlines()
    path.write_text(events[0] + "\n", encoding="utf-8")
    with telemetry_run(path, "ingestion", "run", resume=True) as run:
        pass
    assert not json.loads(run.summary_path.read_text(encoding="utf-8"))["history_complete"]


def test_missing_failed_checkpoint_events_preserves_known_usage(tmp_path):
    path = tmp_path / "run.jsonl"
    transport = httpx.MockTransport(lambda _request: httpx.Response(200, json={
        "usage": {"prompt_tokens": 2, "total_tokens": 2},
    }))
    with telemetry_run(path, "evaluation_scoring", "run") as first:
        with execution_scope(sample_id="s1", sample_attempt_id="a1"):
            with TelemetryHTTPClient(transport=transport) as client:
                client.post("https://example.invalid/embeddings",
                            json={"model": "text-embedding-3-small", "input": "synthetic"})
            first.record("sample", status="failed", duration_seconds=1.0, scores={})
    with telemetry_run(
        path, "evaluation_scoring", "run", resume=True, checkpoint_resumed=True
    ) as second:
        second.check_checkpoint_history([], failed_ids=["s1", "s1"])

    summary = json.loads(second.summary_path.read_text(encoding="utf-8"))
    assert not summary["history_complete"]
    assert not summary["totals"]["usage_complete"]
    assert not summary["totals"]["cost_complete"]
    assert summary["totals"]["cost_usd"] is None
    assert summary["totals"]["input_tokens"] == 2
    assert Decimal(summary["totals"]["known_cost_usd"]) == Decimal("0.00000004")


def test_resumed_checkpoint_with_empty_telemetry_journal_is_incomplete(tmp_path):
    path = tmp_path / "run.jsonl"
    with telemetry_run(path, "evaluation_scoring", "run") as run:
        pass
    path.unlink()
    run.summary_path.unlink()
    with telemetry_run(
        path, "evaluation_scoring", "run", resume=True, checkpoint_resumed=True
    ) as resumed:
        pass
    summary = json.loads(resumed.summary_path.read_text(encoding="utf-8"))
    assert not summary["history_complete"]
    assert summary["totals"]["cost_usd"] is None


def test_persistence_failure_is_not_reported_as_success(tmp_path, monkeypatch):
    import utils.telemetry as telemetry_module
    from utils.checkpoint import RunCheckpoint

    path = tmp_path / "run.telemetry.jsonl"
    with pytest.raises(TelemetryError):
        with telemetry_run(path, "ingestion", "run") as run:
            monkeypatch.setattr(telemetry_module.os, "fsync",
                                lambda *_: (_ for _ in ()).throw(OSError("secret")))
            with pytest.raises(TelemetryError):
                run.record("sample", status="completed", duration_seconds=1.0)
    assert json.loads(run.summary_path.read_text(encoding="utf-8"))["status"] == "running"
    manifest = json.loads(path.with_name("run.telemetry.manifest.json").read_text(encoding="utf-8"))
    with RunCheckpoint(path, manifest, True, (run.summary_path,)):
        pass


def test_cancelled_transport_records_safe_failure(tmp_path):
    async def verify():
        started = asyncio.Event()

        async def handler(_request):
            started.set()
            await asyncio.Event().wait()

        with telemetry_run(tmp_path / "run.jsonl", "evaluation_scoring", "run") as run:
            async with AsyncTelemetryHTTPClient(transport=httpx.MockTransport(handler)) as client:
                task = asyncio.create_task(client.post(
                    "https://example.invalid/embeddings",
                    json={"model": "m", "input": "sensitive"},
                ))
                await started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
        assert summary["http_attempts"][0]["failure"] == "cancelled"
        assert summary["http_attempts"][0]["status_code"] is None
        assert not summary["totals"]["usage_complete"]

    asyncio.run(verify())


def test_concurrent_sample_and_metric_attribution(tmp_path):
    from types import SimpleNamespace
    from evaluation.evaluator import Evaluator

    async def verify():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json={
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }))
        with telemetry_run(tmp_path / "run.jsonl", "evaluation_scoring", "run") as run:
            async with AsyncTelemetryHTTPClient(transport=transport) as client:
                class Metric:
                    async def ascore(self, **_inputs):
                        await asyncio.sleep(0)
                        await client.post("https://example.invalid/chat/completions",
                                          json={"model": "m", "messages": []})
                        return SimpleNamespace(value=0.5)

                config = SimpleNamespace(metric_concurrency=2, max_concurrent_metric_tasks=4)
                evaluator = Evaluator({"faithfulness": Metric(), "context_recall": Metric()}, config)

                async def sample(index):
                    with execution_scope(sample_id=f"s-{index}", sample_attempt_id=f"a-{index}"):
                        value = SimpleNamespace(test_id=f"s-{index}", user_input="private",
                                                reference="private", response="private",
                                                retrieved_contexts=["private"])
                        return await evaluator.evaluate_sample(value)

                assert await asyncio.gather(sample(1), sample(2)) == [
                    {"faithfulness": 0.5, "context_recall": 0.5},
                    {"faithfulness": 0.5, "context_recall": 0.5},
                ]
        summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
        for sample_id in ("s-1", "s-2"):
            for metric in ("faithfulness", "context_recall"):
                item = summary["samples"][sample_id]["metrics"][metric]
                assert item["totals"]["http_attempts"] == 1
                assert item["executions"][0]["score"] == 0.5
        assert summary["totals"]["input_tokens"] == 8
        assert len(summary["metrics"]["faithfulness"]["executions"]) == 2
        assert "private" not in (tmp_path / "run.jsonl").read_text(encoding="utf-8")

    asyncio.run(verify())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_judge_logical_call_is_recorded_without_http(tmp_path, asynchronous, fails):
    from pydantic import BaseModel
    from utils.telemetry_judge import TelemetryJudge

    class Result(BaseModel):
        value: int

    class Judge:
        def generate(self, _prompt, _model):
            if fails:
                raise ValueError("synthetic private failure")
            return Result(value=1)

        async def agenerate(self, prompt, model):
            return self.generate(prompt, model)

    async def invoke(judge):
        return await judge.agenerate("private prompt", Result)

    path = tmp_path / "run.jsonl"
    with telemetry_run(path, "evaluation_scoring", "run") as run:
        with execution_scope(sample_id="sample-1", sample_attempt_id="a1", metric="faithfulness"):
            judge = TelemetryJudge(Judge())
            if fails:
                with pytest.raises(ValueError, match="synthetic private failure"):
                    asyncio.run(invoke(judge)) if asynchronous else judge.generate("private prompt", Result)
            else:
                result = asyncio.run(invoke(judge)) if asynchronous else judge.generate("private prompt", Result)
                assert result.value == 1

    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    calls = [event for event in events if event["event"].startswith("logical_call_")]
    assert [event["event"] for event in calls] == ["logical_call_started", "logical_call_finished"]
    assert calls[1]["status"] == ("failed" if fails else "completed")
    assert calls[0]["logical_call_id"] == calls[1]["logical_call_id"]
    assert calls[0]["sample_id"] == "sample-1"
    assert calls[0]["metric"] == "faithfulness"
    assert "private" not in path.read_text(encoding="utf-8")
    summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
    totals = summary["samples"]["sample-1"]["metrics"]["faithfulness"]["totals"]
    assert totals["logical_llm_calls"] == 1
    assert totals["http_attempts"] == 0
    assert summary["totals"]["logical_llm_calls"] == 1
    assert summary["logical_calls"][calls[0]["logical_call_id"]] == []


def test_concurrent_judge_calls_keep_sample_and_metric_attribution(tmp_path):
    from pydantic import BaseModel
    from utils.telemetry_judge import TelemetryJudge

    class Result(BaseModel):
        value: int

    class Judge:
        async def agenerate(self, prompt, _model):
            await asyncio.sleep(0)
            if prompt == "fail":
                raise ValueError("private error")
            return Result(value=1)

    async def verify():
        path = tmp_path / "run.jsonl"
        with telemetry_run(path, "evaluation_scoring", "run") as run:
            judge = TelemetryJudge(Judge())

            async def call(sample, metric, prompt):
                with execution_scope(sample_id=sample, sample_attempt_id=sample, metric=metric):
                    try:
                        return await judge.agenerate(prompt, Result)
                    except ValueError:
                        return None

            result = await asyncio.gather(
                call("s1", "faithfulness", "fail"),
                call("s2", "context_recall", "success"),
            )
            assert result[0] is None
            assert result[1].value == 1
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        starts = [event for event in events if event["event"] == "logical_call_started"]
        finishes = {event["logical_call_id"]: event for event in events
                    if event["event"] == "logical_call_finished"}
        assert {(event["sample_id"], event["metric"], finishes[event["logical_call_id"]]["status"])
                for event in starts} == {
                    ("s1", "faithfulness", "failed"), ("s2", "context_recall", "completed"),
                }
        summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
        assert summary["totals"]["logical_llm_calls"] == 2
        for sample, metric in (("s1", "faithfulness"), ("s2", "context_recall")):
            totals = summary["samples"][sample]["metrics"][metric]["totals"]
            assert totals["logical_llm_calls"] == 1
            assert totals["http_attempts"] == 0

    asyncio.run(verify())


def test_cancelled_judge_call_records_cancelled_status(tmp_path):
    from pydantic import BaseModel
    from utils.telemetry_judge import TelemetryJudge

    class Result(BaseModel):
        value: int

    async def verify():
        entered = asyncio.Event()

        class Judge:
            async def agenerate(self, _prompt, _model):
                entered.set()
                await asyncio.Event().wait()

        path = tmp_path / "run.jsonl"
        with telemetry_run(path, "evaluation_scoring", "run") as run:
            with execution_scope(sample_id="s1", sample_attempt_id="a1", metric="faithfulness"):
                task = asyncio.create_task(TelemetryJudge(Judge()).agenerate("private", Result))
                await entered.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        finish = next(event for event in events if event["event"] == "logical_call_finished")
        assert finish["status"] == "cancelled"
        summary = json.loads(run.summary_path.read_text(encoding="utf-8"))
        assert summary["totals"]["logical_llm_calls"] == 1
        assert summary["totals"]["http_attempts"] == 0

    asyncio.run(verify())
