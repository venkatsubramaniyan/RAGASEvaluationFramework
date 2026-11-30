import argparse
import asyncio
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from statistics import mean

from config.schemas import EvaluationConfig
from evaluation.schemas import EvaluationSample
from evaluation.judge import build_judge
from evaluation.metrics import build_metrics
from evaluation.evaluator import Evaluator
from utils.config_loader import load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.logger import setup_logging


logger = logging.getLogger(__name__)


async def run_evaluation(config_path: str) -> None:

    start_time = time.perf_counter()

    config = load_config(config_path, EvaluationConfig)
    settings = config.scoring

    input_path = resolve_path(settings.input_path)

    samples = load_jsonl(input_path, EvaluationSample)

    dataset_hash = hashlib.sha256(
        input_path.read_bytes()
    ).hexdigest()

    judge, embeddings = build_judge(settings)

    judge_model = os.environ[settings.judge_model_env]

    metrics = build_metrics(settings, judge, embeddings)

    evaluator = Evaluator(
        metrics=metrics,
        config=settings,
    )

    sample_semaphore = asyncio.Semaphore(
        settings.sample_concurrency
    )

    output_directory = resolve_path(settings.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    run_id = f"{input_path.stem}_{judge_model}_{timestamp}"

    results_path = output_directory / f"{run_id}.jsonl"
    summary_path = output_directory / f"{run_id}_summary.json"

    results = []
    failures = []

    logger.info("Starting evaluation")
    logger.info("Samples: %s", len(samples))
    logger.info("Metrics: %s", settings.metrics)

    logger.info(
        "Sample concurrency: %s",
        settings.sample_concurrency,
    )
    logger.info(
        "Metric concurrency: %s",
        settings.metric_concurrency,
    )
    logger.info(
        "Global metric task limit: %s",
        settings.max_concurrent_metric_tasks,
    )

    async def evaluate_one(sample):

        async with sample_semaphore:

            sample_start = time.perf_counter()

            logger.debug("Evaluating sample")

            record = {
                "test_id": sample.test_id,
                "category": sample.category,
                "scenario_type": sample.scenario_type,
                "severity": sample.severity,
            }

            try:
                scores = await evaluator.evaluate_sample(sample)

                record.update({
                    "status": "completed",
                    "scores": scores,
                })

            except Exception as exc:

                logger.exception("Sample evaluation failed")

                record.update({
                    "status": "failed",
                    "scores": {},
                    "error_type": type(exc).__name__,
                })

            record["duration_seconds"] = round(
                time.perf_counter() - sample_start, 2
            )

            return record

    tasks = [
        asyncio.create_task(evaluate_one(sample))
        for sample in samples
    ]

    try:
        with results_path.open("x", encoding="utf-8") as file:

            for task in asyncio.as_completed(tasks):

                record = await task

                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                file.flush()

                if record["status"] == "completed":
                    results.append(record)
                else:
                    failures.append(record)

                logger.info(
                    "Processed: %s/%s | Status: %s",
                    len(results) + len(failures),
                    len(samples),
                    record["status"],
                )

    finally:
        for task in tasks:
            if not task.done():
                task.cancel()

        await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

    aggregate_scores = {
        metric: mean(
            record["scores"][metric]
            for record in results
        ) if results else None
        for metric in settings.metrics
    }

    duration = round(
        time.perf_counter() - start_time, 2
    )

    summary = {
        "run_id": run_id,
        "status": "failed" if failures else "completed",
        "judge_model": judge_model,
        "embedding_model": os.environ[
            settings.embedding_model_env
        ],
        "input_dataset": settings.input_path,
        "dataset_hash": dataset_hash,
        "total_samples": len(samples),
        "evaluated_samples": len(results),
        "failed_samples": len(failures),
        "failed_test_ids": [
            record["test_id"] for record in failures
        ],
        "metrics": settings.metrics,
        "aggregate_scores": aggregate_scores,
        "aggregate_scope": "completed_samples_only",
        "duration_seconds": duration,
        "concurrency": {
            "sample_concurrency": settings.sample_concurrency,
            "metric_concurrency": settings.metric_concurrency,
            "max_concurrent_metric_tasks":
                settings.max_concurrent_metric_tasks,
        },
    }

    with summary_path.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    logger.info("Aggregate scores: %s", aggregate_scores)
    logger.info("Successful samples: %s", len(results))
    logger.info("Failed samples: %s", len(failures))
    logger.info("Total duration: %s seconds", duration)
    logger.info("Individual results and summary written")

    if failures:
        raise RuntimeError(
            f"Evaluation incomplete: {len(failures)} samples failed"
        )

    logger.info("Evaluation execution: COMPLETED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config/evaluation.yaml",
    )

    args = parser.parse_args()

    setup_logging()

    try:
        asyncio.run(run_evaluation(args.config))
    except Exception:
        logger.exception("Evaluation pipeline failed")
        raise SystemExit(1) from None