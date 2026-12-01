import hashlib
import json
import logging
import os
import threading
from collections import Counter
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from config.pricing_schemas import PricingConfig
from utils.checkpoint import RunCheckpoint, atomic_json
from utils.config_loader import load_config
from utils.execution_context import ExecutionContext, current_context


logger = logging.getLogger(__name__)


class TelemetryError(RuntimeError):
    pass


def new_id() -> str:
    return uuid4().hex


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_pricing() -> tuple[PricingConfig, str]:
    pricing = load_config("config/model_pricing.yaml", PricingConfig)
    encoded = json.dumps(
        pricing.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return pricing, hashlib.sha256(encoded).hexdigest()


def calculate_cost(usage: dict | None, model: str, pricing: PricingConfig) -> str | None:
    if usage is None or model not in pricing.models:
        return None
    prices = pricing.models[model]
    cached = usage["cached_input_tokens"]
    if cached is None:
        if prices.cached_input_per_million != prices.input_per_million:
            return None
        cached = 0
    cost = (
        Decimal(usage["input_tokens"] - cached) * prices.input_per_million
        + Decimal(cached) * prices.cached_input_per_million
        + Decimal(usage["output_tokens"]) * prices.output_per_million
    ) / Decimal(1_000_000)
    return str(cost)


def _totals(attempts: list[dict], history_complete: bool, calls: Sequence[dict] = ()) -> dict:
    usage_complete = history_complete and all(item["usage"] is not None for item in attempts)
    cost_complete = history_complete and all(item["cost"] is not None for item in attempts)
    logical = {}
    for item in attempts:
        logical.setdefault(item["logical_call_id"], set()).add(item["sdk_request_id"])
    return {
        "logical_llm_calls": len({
            item["logical_call_id"] for item in attempts if item["operation"] != "embedding"
        } | {item["logical_call_id"] for item in calls}),
        "embedding_calls": len({
            item["logical_call_id"] for item in attempts if item["operation"] == "embedding"
        }),
        "http_attempts": len(attempts),
        "http_retries": sum(item["sdk_retry_index"] > 0 for item in attempts),
        "structured_output_retries": sum(max(0, len(ids) - 1) for ids in logical.values()),
        "input_tokens": sum(item["usage"]["input_tokens"] for item in attempts if item["usage"]),
        "output_tokens": sum(item["usage"]["output_tokens"] for item in attempts if item["usage"]),
        "total_tokens": sum(item["usage"]["total_tokens"] for item in attempts if item["usage"]),
        "cached_input_tokens": sum(
            item["usage"]["cached_input_tokens"] or 0 for item in attempts if item["usage"]
        ),
        "reasoning_tokens": sum(
            item["usage"]["reasoning_tokens"] or 0 for item in attempts if item["usage"]
        ),
        "usage_complete": usage_complete,
        "cached_input_complete": usage_complete and all(
            item["usage"]["cached_input_tokens"] is not None for item in attempts
        ),
        "reasoning_complete": usage_complete and all(
            item["usage"]["reasoning_tokens"] is not None for item in attempts
        ),
        "known_cost_usd": str(sum(
            (Decimal(item["cost"]) for item in attempts if item["cost"] is not None), Decimal(0)
        )),
        "cost_usd": (
            str(sum((Decimal(item["cost"]) for item in attempts), Decimal(0)))
            if cost_complete else None
        ),
        "cost_complete": cost_complete,
        "http_duration_seconds": sum(item["duration_seconds"] for item in attempts),
        "rate_limiter_wait_seconds": sum(item["rate_limiter_wait_seconds"] for item in attempts),
    }


def aggregate(records: list[dict], history_complete: bool) -> dict:
    attempts = [item for item in records if item["event"] == "http_attempt"]
    activities = [item for item in records if item["event"] in ("sample", "metric")]
    logical_starts = [item for item in records if item["event"] == "logical_call_started"]
    models = sorted({item["model"] for item in attempts})
    sample_ids = sorted({
        item["sample_id"] for item in attempts + activities + logical_starts if item["sample_id"]
    })
    metrics = sorted({
        item["metric"] for item in attempts + activities + logical_starts if item["metric"]
    })
    calls = {item["logical_call_id"]: [] for item in logical_starts}
    for item in attempts:
        calls.setdefault(item["logical_call_id"], []).append(item["http_attempt_id"])
    samples = {}
    for sample_id in sample_ids:
        sample_attempts = [item for item in attempts if item["sample_id"] == sample_id]
        sample_activities = [item for item in activities if item["sample_id"] == sample_id]
        sample_calls = [item for item in logical_starts if item["sample_id"] == sample_id]
        sample_metrics = {}
        for metric in sorted({
            item["metric"] for item in sample_activities + sample_attempts + sample_calls
            if item["metric"]
        }):
            metric_attempts = [item for item in sample_attempts if item["metric"] == metric]
            metric_calls = [item for item in sample_calls if item["metric"] == metric]
            metric_activities = [
                item for item in sample_activities if item["event"] == "metric" and item["metric"] == metric
            ]
            sample_metrics[metric] = {
                "totals": _totals(metric_attempts, history_complete, metric_calls),
                "executions": [
                    {
                        **item,
                        "totals": _totals(
                            [attempt for attempt in metric_attempts
                             if attempt["sample_attempt_id"] == item["sample_attempt_id"]],
                            history_complete,
                            [call for call in metric_calls
                             if call["sample_attempt_id"] == item["sample_attempt_id"]],
                        ),
                    }
                    for item in metric_activities
                ],
            }
        samples[sample_id] = {
            "totals": _totals(sample_attempts, history_complete, sample_calls),
            "executions": [
                {
                    **item,
                    "totals": _totals(
                        [attempt for attempt in sample_attempts
                         if attempt["sample_attempt_id"] == item["sample_attempt_id"]],
                        history_complete,
                        [call for call in sample_calls
                         if call["sample_attempt_id"] == item["sample_attempt_id"]],
                    ),
                }
                for item in sample_activities if item["event"] == "sample"
            ],
            "metrics": sample_metrics,
            "components": {
                component: _totals(
                    [item for item in sample_attempts if item["component"] == component],
                    history_complete,
                    [item for item in sample_calls if item["component"] == component],
                )
                for component in sorted({item["component"] for item in sample_attempts + sample_calls})
            },
        }
    return {
        "totals": _totals(attempts, history_complete, logical_starts),
        "models": {
            model: _totals([item for item in attempts if item["model"] == model], history_complete)
            for model in models
        },
        "samples": samples,
        "metrics": {
            metric: {
                "totals": _totals(
                    [item for item in attempts if item["metric"] == metric], history_complete,
                    [item for item in logical_starts if item["metric"] == metric],
                ),
                "executions": [
                    item for item in activities
                    if item["event"] == "metric" and item["metric"] == metric
                ],
            } for metric in metrics
        },
        "components": {
            component: _totals(
                [item for item in attempts if item["component"] == component],
                history_complete,
                [item for item in logical_starts if item["component"] == component],
            ) for component in sorted({item["component"] for item in attempts + logical_starts})
        },
        "executions": {
            start["execution_id"]: {
                "started_at": start["timestamp"], "resumed": start["resumed"],
                "status": next(
                    (item["status"] for item in records
                     if item["event"] == "execution_finished"
                     and item["execution_id"] == start["execution_id"]),
                    "unfinished",
                ),
                "totals": _totals(
                    [item for item in attempts if item["execution_id"] == start["execution_id"]],
                    history_complete,
                    [item for item in logical_starts if item["execution_id"] == start["execution_id"]],
                ),
            }
            for start in records if start["event"] == "execution_started"
        },
        "logical_calls": calls,
        "http_attempts": attempts,
    }


class TelemetryRun:
    def __init__(
        self, path: Path, pipeline: str, run_id: str, resume: bool, *, checkpoint_resumed: bool = False
    ):
        self.path = path
        self.summary_path = path.with_name(path.stem + ".summary.json")
        self.pipeline = pipeline
        self.run_id = run_id
        self.execution_id = new_id()
        self.resume = resume
        self.checkpoint_resumed = checkpoint_resumed
        self.pricing, self.pricing_id = load_pricing()
        self._lock = threading.Lock()
        self._checkpoint = RunCheckpoint(
            path, {"schema_version": 1, "pipeline": pipeline, "run_id": run_id}, resume,
            (self.summary_path,),
        )
        self._records = []
        self._history_complete = True
        self._failed = False
        self._context_token = None

    def __enter__(self):
        self._checkpoint.__enter__()
        try:
            self._records = self._checkpoint.read_records()
            partial_record = bool(self._checkpoint._tail)
            ids = set()
            attempt_ids = set()
            for record in self._records:
                if (record.get("schema_version") != 1 or record.get("pipeline") != self.pipeline
                        or record.get("run_id") != self.run_id
                        or not isinstance(record.get("event_id"), str)
                        or record["event_id"] in ids
                        or record.get("event") not in (
                            "execution_started", "execution_finished", "history_incomplete",
                            "sample", "metric", "http_attempt",
                            "logical_call_started", "logical_call_finished",
                        )):
                    raise ValueError("Invalid telemetry event")
                ids.add(record["event_id"])
                if record["event"] == "http_attempt":
                    attempt_id = record.get("http_attempt_id")
                    if not isinstance(attempt_id, str) or attempt_id in attempt_ids:
                        raise ValueError("Invalid telemetry HTTP attempt")
                    attempt_ids.add(attempt_id)
            self._checkpoint.prepare_append()
            self.path.touch(exist_ok=True)
            self._history_complete = not any(
                item["event"] == "history_incomplete" for item in self._records
            )
            unfinished = {
                item["execution_id"] for item in self._records
                if item["event"] == "execution_started"
            } - {
                item["execution_id"] for item in self._records
                if item["event"] == "execution_finished"
            }
            missing_execution_history = self.checkpoint_resumed and not any(
                item["event"] == "execution_started" for item in self._records
            )
            self._write_summary("running")
            self._context_token = current_context.set(ExecutionContext(
                telemetry=self, pipeline=self.pipeline, run_id=self.run_id,
                execution_id=self.execution_id,
            ))
            self.record(
                "execution_started", resumed=self._checkpoint.is_resume or self.checkpoint_resumed
            )
            if partial_record or unfinished or missing_execution_history:
                self.mark_missing_history()
            return self
        except BaseException:
            if self._context_token is not None:
                current_context.reset(self._context_token)
            self._checkpoint.__exit__(None, None, None)
            raise

    def record(self, event: str, **fields) -> None:
        context = current_context.get()
        record = {
            "schema_version": 1, "event_id": new_id(), "event": event,
            "timestamp": timestamp(), "pipeline": self.pipeline, "run_id": self.run_id,
            "execution_id": self.execution_id,
            "sample_id": context.sample_id if context else None,
            "sample_attempt_id": context.sample_attempt_id if context else None,
            "metric": context.metric if context else None,
            **fields,
        }
        with self._lock:
            if self._failed:
                raise TelemetryError("Telemetry persistence previously failed")
            try:
                with self.path.open("a", encoding="utf-8", newline="\n") as file:
                    file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    file.flush()
                    os.fsync(file.fileno())
                self._records.append(record)
            except Exception as exc:
                self._failed = True
                logger.error("Telemetry persistence failed")
                raise TelemetryError("Telemetry persistence failed") from exc

    def mark_missing_history(self) -> None:
        if self._history_complete:
            self.record("history_incomplete")
            self._history_complete = False

    def check_checkpoint_history(self, successful_ids, *, failed_ids=()) -> None:
        recorded = {
            record["sample_id"] for record in self._records
            if record["event"] == "sample" and record.get("status") == "completed"
        }
        failures = Counter(
            record["sample_id"] for record in self._records
            if record["event"] == "sample" and record.get("status") == "failed"
        )
        if (not set(successful_ids).issubset(recorded)
                or any(count > failures[sample_id]
                       for sample_id, count in Counter(failed_ids).items())):
            self.mark_missing_history()

    def _write_summary(self, status: str) -> None:
        atomic_json(self.summary_path, {
            "schema_version": 1, "pipeline": self.pipeline, "run_id": self.run_id,
            "execution_id": self.execution_id, "status": status, "currency": self.pricing.currency,
            "pricing_id": self.pricing_id, "history_complete": self._history_complete,
            **aggregate(self._records, self._history_complete),
        })

    def __exit__(self, exc_type, exc, traceback):
        try:
            if self._failed:
                raise TelemetryError("Telemetry persistence failed")
            status = "completed" if exc is None else (
                "interrupted" if type(exc).__name__ == "ShutdownInterrupted" else "failed"
            )
            self.record("execution_finished", status=status)
            self._write_summary(status)
        except Exception as error:
            logger.error("Telemetry finalization failed")
            raise TelemetryError("Telemetry finalization failed") from error
        finally:
            if self._context_token is not None:
                current_context.reset(self._context_token)
            self._checkpoint.__exit__(exc_type, exc, traceback)


@contextmanager
def telemetry_run(
    path: Path, pipeline: str, run_id: str, resume: bool = False, *, checkpoint_resumed: bool = False
):
    with TelemetryRun(path, pipeline, run_id, resume, checkpoint_resumed=checkpoint_resumed) as telemetry:
        yield telemetry
