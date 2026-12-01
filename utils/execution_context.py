from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from utils.telemetry import TelemetryRun


@dataclass(frozen=True)
class ExecutionContext:
    telemetry: "TelemetryRun"
    pipeline: str
    run_id: str
    execution_id: str
    sample_id: str | None = None
    sample_attempt_id: str | None = None
    metric: str | None = None
    logical_call_id: str | None = None
    operation: str | None = None


current_context: ContextVar[ExecutionContext | None] = ContextVar(
    "execution_context", default=None
)
current_http_attempt: ContextVar[dict | None] = ContextVar(
    "http_attempt", default=None
)
current_sdk_request: ContextVar[str | None] = ContextVar(
    "sdk_request", default=None
)


@contextmanager
def execution_scope(**changes) -> Iterator[ExecutionContext | None]:
    context = current_context.get()
    if context is None:
        yield None
        return
    token = current_context.set(replace(context, **changes))
    try:
        yield current_context.get()
    finally:
        current_context.reset(token)
