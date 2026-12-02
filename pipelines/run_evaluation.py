import argparse
import asyncio
import hashlib
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from statistics import mean

from dotenv import load_dotenv

from config.schemas import EvaluationConfig
from evaluation.schemas import EvaluationSample
from evaluation.judge import build_judge
from evaluation.metrics import build_metrics
from evaluation.evaluator import Evaluator
from utils.checkpoint import RunCheckpoint, atomic_json
from utils.config_loader import load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.dataset_provenance import provenance_identity, read_provenance
from utils.execution_context import execution_scope
from utils.exception_classification import classify_exception
from utils.logger import setup_logging
from utils.shutdown import ShutdownCoordinator, ShutdownInterrupted
from utils.telemetry import TelemetryError, new_id, telemetry_run


logger = logging.getLogger(__name__)


def _successful_records(records, samples_by_id, metric_names):
    successful = {}
    for record in records:
        sample_id = record.get("test_id")
        if not isinstance(sample_id, str) or sample_id not in samples_by_id:
            raise ValueError("Checkpoint contains an unexpected sample ID")
        sample = samples_by_id[sample_id]
        if any(record.get(field) != getattr(sample, field)
               for field in ("category", "scenario_type", "severity")):
            raise ValueError("Checkpoint sample does not match the input dataset")
        status = record.get("status")
        scores = record.get("scores")
        duration = record.get("duration_seconds")
        expected_fields = {
            "test_id", "category", "scenario_type", "severity",
            "status", "scores", "duration_seconds",
        }
        if status == "failed":
            expected_fields.add("error_type")
        if (status not in ("completed", "failed") or not isinstance(scores, dict)
                or set(record) != expected_fields
                or isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or duration < 0):
            raise ValueError("Checkpoint contains an invalid scoring record")
        if sample_id in successful:
            raise ValueError("Checkpoint contains duplicate or subsequent successful sample records")
        if status == "completed":
            if (set(scores) != set(metric_names) or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) for value in scores.values()
            )):
                raise ValueError("Checkpoint contains invalid metric scores")
            successful[sample_id] = record
        elif scores or not isinstance(record.get("error_type"), str) or not record["error_type"]:
            raise ValueError("Checkpoint contains an invalid failure record")
    return successful


async def run_evaluation(
    config_path: str, *, shutdown: ShutdownCoordinator | None = None
) -> None:
    if shutdown is not None:
        await _run_evaluation(config_path, shutdown)
    else:
        with ShutdownCoordinator() as coordinator:
            await _run_evaluation(config_path, coordinator)


async def _run_evaluation(config_path: str, shutdown: ShutdownCoordinator) -> None:
    start_time = time.perf_counter()
    config = load_config(config_path, EvaluationConfig)
    settings = config.scoring
    input_path = resolve_path(settings.input_path)
    input_bytes = input_path.read_bytes()
    samples = load_jsonl(input_path, EvaluationSample)
    if input_path.read_bytes() != input_bytes:
        raise ValueError("Input dataset changed while being loaded")
    samples_by_id = {sample.test_id: sample for sample in samples}
    if len(samples_by_id) != len(samples):
        raise ValueError("Input dataset contains duplicate sample IDs")
    dataset_hash = hashlib.sha256(input_bytes).hexdigest()
    provenance = read_provenance(input_path, dataset_hash, samples)

    load_dotenv(resolve_path(".env"))
    judge_model = os.environ[settings.judge_model_env]
    embedding_model = os.environ[settings.embedding_model_env]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    generated_name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{input_path.stem}_{judge_model}")
    run_id = settings.run_id or f"{generated_name}_{timestamp}"
    output_directory = resolve_path(settings.output_directory)
    results_path = output_directory / f"{run_id}.jsonl"
    summary_path = output_directory / f"{run_id}_summary.json"
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "pipeline": "evaluation_scoring",
        "input_dataset_hash": dataset_hash,
        "sample_ids": [sample.test_id for sample in samples],
        "splits": sorted({sample.split for sample in samples}),
        "models": {"judge": judge_model, "embedding": embedding_model},
        "metrics": settings.metrics,
    }
    if settings.judge_max_completion_tokens is not None:
        manifest["judge_max_completion_tokens"] = (
            settings.judge_max_completion_tokens
        )
    if provenance is not None:
        manifest["dataset_provenance"] = {
            "generation_run_id": provenance.generation_run_id,
            "index_fingerprint": provenance.index.index_fingerprint,
            "provenance_sha256": provenance_identity(provenance),
        }

    telemetry_path = results_path.with_name(results_path.stem + ".telemetry.jsonl")
    with (RunCheckpoint(results_path, manifest, settings.resume, (summary_path,)) as checkpoint,
          telemetry_run(telemetry_path, "evaluation_scoring", run_id,
                        settings.resume, checkpoint_resumed=checkpoint.is_resume) as telemetry):
        checkpoint_records = checkpoint.read_records()
        successful = _successful_records(
            checkpoint_records, samples_by_id, settings.metrics
        )
        checkpoint.prepare_append()
        telemetry.check_checkpoint_history(
            successful, failed_ids=[
                record["test_id"] for record in checkpoint_records if record["status"] == "failed"
            ],
        )
        results_path.touch(exist_ok=True)
        previously_completed = len(successful)
        pending = [sample for sample in samples if sample.test_id not in successful]
        logger.info("Run: %s | Mode: %s", run_id, "resume" if checkpoint.is_resume else "new")
        logger.info("Selected: %s | Previously completed: %s | Remaining: %s",
                    len(samples), previously_completed, len(pending))
        failures = []
        newly_completed = 0

        if pending and not shutdown.requested:
            try:
                judge, embeddings, client = await build_judge(settings)
            except Exception:
                logger.info("Newly completed: 0 | Failed: 0 | Status: failed")
                raise
            try:
                metrics = build_metrics(settings, judge, embeddings)
                evaluator = Evaluator(metrics=metrics, config=settings)
                async def evaluate_one(sample):
                    if shutdown.requested:
                        return None
                    with execution_scope(sample_id=sample.test_id, sample_attempt_id=new_id(),
                                         operation="evaluation"):
                        sample_start = time.perf_counter()
                        record = {
                            "test_id": sample.test_id,
                            "category": sample.category,
                            "scenario_type": sample.scenario_type,
                            "severity": sample.severity,
                        }
                        try:
                            scores = await evaluator.evaluate_sample(sample)
                            record.update({"status": "completed", "scores": scores})
                        except TelemetryError:
                            raise
                        except asyncio.CancelledError:
                            telemetry.record("sample", status="cancelled",
                                             duration_seconds=time.perf_counter() - sample_start)
                            raise
                        except Exception as exc:
                            logger.exception("Sample evaluation failed")
                            record.update({
                                "status": "failed",
                                "scores": {},
                                "error_type": classify_exception(exc),
                            })
                        record["duration_seconds"] = round(
                            time.perf_counter() - sample_start, 2
                        )
                        telemetry.record("sample", status=record["status"],
                                         duration_seconds=record["duration_seconds"],
                                         scores=record["scores"])
                        return record

                def persist(record):
                    nonlocal newly_completed
                    checkpoint.append(record)
                    if record["status"] == "completed":
                        successful[record["test_id"]] = record
                        newly_completed += 1
                    else:
                        failures.append(record)
                    logger.info("Processed: %s/%s | Status: %s",
                                newly_completed + len(failures), len(pending), record["status"])

                sample_iterator = iter(pending)
                tasks = set()
                deadline = None

                def schedule():
                    while len(tasks) < settings.sample_concurrency and not shutdown.requested:
                        sample = next(sample_iterator, None)
                        if sample is None:
                            break
                        tasks.add(asyncio.create_task(evaluate_one(sample)))

                try:
                    schedule()
                    while tasks:
                        if shutdown.requested and deadline is None:
                            deadline = time.monotonic() + settings.shutdown_grace_seconds
                            logger.warning(
                                "Shutdown requested; allowing active evaluations %.3f seconds",
                                settings.shutdown_grace_seconds,
                            )
                        timeout = 0.1 if deadline is None else min(
                            0.1, max(0.0, deadline - time.monotonic())
                        )
                        done, tasks = await asyncio.wait(
                            tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done:
                            if not task.cancelled():
                                record = task.result()
                                if record is not None:
                                    persist(record)
                        if deadline is not None and time.monotonic() >= deadline:
                            for task in tasks:
                                task.cancel()
                            await asyncio.gather(*tasks, return_exceptions=True)
                            for task in tasks:
                                if not task.cancelled():
                                    record = task.result()
                                    if record is not None:
                                        persist(record)
                            tasks.clear()
                        elif not shutdown.requested:
                            schedule()
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            except Exception:
                logger.info("Newly completed: %s | Failed: %s | Status: failed",
                            newly_completed, len(failures))
                raise
            finally:
                await client.close()
                logger.debug("OpenAI evaluation client closed")

        results = list(successful.values())
        aggregate_scores = {
            metric: mean(record["scores"][metric] for record in results) if results else None
            for metric in settings.metrics
        }
        duration = round(time.perf_counter() - start_time, 2)
        summary = {
            "run_id": run_id,
            "status": "interrupted" if shutdown.requested else ("failed" if failures else "completed"),
            "judge_model": judge_model,
            "embedding_model": embedding_model,
            "input_dataset": settings.input_path,
            "dataset_hash": dataset_hash,
            "dataset_provenance": (
                provenance.model_dump(mode="json") if provenance is not None else None
            ),
            "total_samples": len(samples),
            "evaluated_samples": len(results),
            "failed_samples": len(failures),
            "failed_test_ids": [record["test_id"] for record in failures],
            "metrics": settings.metrics,
            "aggregate_scores": aggregate_scores,
            "aggregate_scope": "completed_samples_only",
            "duration_seconds": duration,
            "concurrency": {
                "sample_concurrency": settings.sample_concurrency,
                "metric_concurrency": settings.metric_concurrency,
                "max_concurrent_metric_tasks": settings.max_concurrent_metric_tasks,
            },
        }
        atomic_json(summary_path, summary)
        if shutdown.requested and summary["status"] != "interrupted":
            summary["status"] = "interrupted"
            atomic_json(summary_path, summary)
        logger.info("Newly completed: %s | Failed: %s | Status: %s",
                    newly_completed, len(failures), summary["status"])
        try:
            shutdown.raise_if_requested()
        except ShutdownInterrupted:
            if summary["status"] != "interrupted":
                summary["status"] = "interrupted"
                atomic_json(summary_path, summary)
                logger.info("Execution status: interrupted")
            raise
        if failures:
            raise RuntimeError(f"Evaluation incomplete: {len(failures)} samples failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/evaluation.yaml")
    args = parser.parse_args()
    setup_logging()
    try:
        asyncio.run(run_evaluation(args.config))
    except ShutdownInterrupted as exc:
        logger.warning("Evaluation pipeline interrupted")
        raise SystemExit(exc.exit_code) from None
    except Exception:
        logger.exception("Evaluation pipeline failed")
        raise SystemExit(1) from None
