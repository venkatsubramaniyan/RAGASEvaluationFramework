import asyncio
import logging
import math
import time

from config.schemas import ScoringConfig
from evaluation.schemas import EvaluationSample
from utils.exception_classification import classify_exception
from utils.execution_context import execution_scope


logger = logging.getLogger(__name__)


class Evaluator:

    def __init__(
        self,
        metrics: dict,
        config: ScoringConfig,
    ):
        self.metrics = metrics
        self.config = config

        self.global_semaphore = asyncio.Semaphore(
            config.max_concurrent_metric_tasks
        )

    async def evaluate_sample(
        self,
        sample: EvaluationSample,
    ) -> dict[str, float]:

        metric_inputs = {
            "context_precision": {
                "user_input": sample.user_input,
                "reference": sample.reference,
                "retrieved_contexts": sample.retrieved_contexts,
            },
            "context_recall": {
                "user_input": sample.user_input,
                "reference": sample.reference,
                "retrieved_contexts": sample.retrieved_contexts,
            },
            "faithfulness": {
                "user_input": sample.user_input,
                "response": sample.response,
                "retrieved_contexts": sample.retrieved_contexts,
            },
            "answer_relevancy": {
                "user_input": sample.user_input,
                "response": sample.response,
            },
            "answer_correctness": {
                "user_input": sample.user_input,
                "response": sample.response,
                "reference": sample.reference,
            },
        }

        metric_semaphore = asyncio.Semaphore(
            self.config.metric_concurrency
        )

        async def calculate_metric(name, metric):

            async with metric_semaphore:
                async with self.global_semaphore:

                    with execution_scope(metric=name) as context:
                        start = time.perf_counter()
                        try:
                            result = await metric.ascore(
                                **metric_inputs[name]
                            )

                            score = float(result.value)

                            if not math.isfinite(score):
                                raise ValueError(
                                    f"Invalid score for "
                                    f"{sample.test_id}: {name}"
                                )
                        except BaseException as exc:
                            if context is not None:
                                context.telemetry.record(
                                    "metric", status="cancelled" if isinstance(
                                        exc, asyncio.CancelledError) else "failed",
                                    duration_seconds=time.perf_counter() - start, score=None,
                                )
                            if isinstance(exc, Exception):
                                logger.error(
                                    "Metric %s failed: %s, %.3f seconds",
                                    name if name in metric_inputs else "<unknown>",
                                    classify_exception(exc),
                                    time.perf_counter() - start,
                                )
                            raise

                        if context is not None:
                            context.telemetry.record(
                                "metric", status="completed", score=score,
                                duration_seconds=time.perf_counter() - start,
                            )
                        logger.debug(
                            "Metric %s completed: %.3f seconds",
                            name,
                            time.perf_counter() - start,
                        )
                        return name, score

        tasks = []

        async with asyncio.TaskGroup() as group:

            for name, metric in self.metrics.items():
                tasks.append(
                    group.create_task(
                        calculate_metric(name, metric)
                    )
                )

        return dict(task.result() for task in tasks)