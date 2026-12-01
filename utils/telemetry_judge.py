import asyncio
import time
from contextlib import contextmanager
from typing import TypeVar

from pydantic import BaseModel
from ragas.llms.base import InstructorBaseRagasLLM

from utils.execution_context import execution_scope
from utils.telemetry import TelemetryError, new_id


Result = TypeVar("Result", bound=BaseModel)


@contextmanager
def _judge_call():
    with execution_scope(logical_call_id=new_id(), operation="judge") as context:
        if context is None:
            yield
            return
        fields = {"logical_call_id": context.logical_call_id, "component": "judge"}
        start = time.perf_counter()
        context.telemetry.record("logical_call_started", **fields)
        try:
            yield
        except BaseException as exc:
            if not isinstance(exc, TelemetryError):
                context.telemetry.record(
                    "logical_call_finished", **fields,
                    status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                    duration_seconds=time.perf_counter() - start,
                )
            raise
        else:
            context.telemetry.record(
                "logical_call_finished", **fields, status="completed",
                duration_seconds=time.perf_counter() - start,
            )


class TelemetryJudge(InstructorBaseRagasLLM):
    def __init__(self, judge: InstructorBaseRagasLLM):
        self._judge = judge

    def __getattr__(self, name):
        return getattr(self._judge, name)

    def generate(self, prompt: str, response_model: type[Result]) -> Result:
        with _judge_call():
            return self._judge.generate(prompt, response_model)

    async def agenerate(self, prompt: str, response_model: type[Result]) -> Result:
        with _judge_call():
            return await self._judge.agenerate(prompt, response_model)
