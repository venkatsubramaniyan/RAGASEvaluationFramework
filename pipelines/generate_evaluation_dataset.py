import argparse
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import copy_context
from functools import partial
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from config.schemas import DatasetConfig, EvaluationConfig, RAGConfig
from evaluation.schemas import GoldenSample, EvaluationSample
from rag.factory import build_rag_pipeline
from utils.config_loader import load_config, resolve_path
from utils.checkpoint import RunCheckpoint
from utils.dataset_loader import load_jsonl
from utils.dataset_provenance import provenance_path, write_provenance
from utils.execution_context import execution_scope
from utils.logger import setup_logging
from utils.index_manifest import validate_index
from utils.shutdown import ShutdownCoordinator, ShutdownInterrupted
from utils.telemetry import TelemetryError, new_id, telemetry_run


logger = logging.getLogger(__name__)


def _order_checkpoint(path: Path, records: dict, sample_ids: list[str]) -> None:
    ordered_ids = [sample_id for sample_id in sample_ids if sample_id in records]
    if list(records) == ordered_ids:
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            for sample_id in ordered_ids:
                file.write(json.dumps(records[sample_id], ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def generate_evaluation_dataset(
    config_path: str, *, shutdown: ShutdownCoordinator | None = None
) -> None:
    if shutdown is not None:
        _generate_evaluation_dataset(config_path, shutdown)
    else:
        with ShutdownCoordinator() as coordinator:
            _generate_evaluation_dataset(config_path, coordinator)


def _generate_evaluation_dataset(config_path: str, shutdown: ShutdownCoordinator) -> None:

    start_time = time.perf_counter()
    config = load_config(config_path, EvaluationConfig)
    settings = config.generation

    dataset_config = load_config(
        config.dataset_config_path,
        DatasetConfig,
    )

    dataset_settings = dataset_config.datasets[settings.split]

    input_path = resolve_path(dataset_settings.path)
    input_bytes = input_path.read_bytes()
    golden_samples = load_jsonl(input_path, GoldenSample)
    if input_path.read_bytes() != input_bytes:
        raise ValueError("Input dataset changed while being loaded")
    dataset_hash = hashlib.sha256(input_bytes).hexdigest()

    if len(golden_samples) != dataset_settings.expected_count:
        raise ValueError("Golden dataset count mismatch")

    if settings.sample_limit is not None:
        golden_samples = golden_samples[:settings.sample_limit]

    expected_samples = {sample.test_id: sample for sample in golden_samples}
    if len(expected_samples) != len(golden_samples):
        raise ValueError("Input dataset contains duplicate sample IDs")

    load_dotenv(resolve_path(".env"))
    rag_config = load_config(config.rag_config_path, RAGConfig)
    prompt = resolve_path(rag_config.generation.prompt_path).read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("Generation prompt cannot be empty")
    index, index_sources = validate_index(rag_config, os.environ["EMBEDDING_MODEL"])
    manifest = {
        "schema_version": 1,
        "run_id": settings.run_id,
        "pipeline": "dataset_generation",
        "input_dataset_hash": dataset_hash,
        "sample_ids": [sample.test_id for sample in golden_samples],
        "split": settings.split,
        "models": {
            "embedding": os.environ["EMBEDDING_MODEL"],
            "generation": os.environ["GENERATION_MODEL"],
        },
        "rag": {
            "chunking": rag_config.chunking.model_dump(),
            "retrieval": rag_config.retrieval.model_dump(),
            "max_output_tokens": rag_config.generation.max_output_tokens,
            "vector_collection": {
                "persist_directory": str(resolve_path(rag_config.vector_store.persist_directory)),
                "collection_name": rag_config.vector_store.collection_name,
                "distance_metric": rag_config.vector_store.distance_metric,
                "index_fingerprint": index.index_fingerprint,
            },
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        },
    }
    output_path = resolve_path(settings.output_directory) / f"{settings.run_id}.jsonl"
    telemetry_path = output_path.with_name(output_path.stem + ".telemetry.jsonl")
    with (RunCheckpoint(output_path, manifest, settings.resume,
                        (provenance_path(output_path),)) as checkpoint,
          telemetry_run(telemetry_path, "dataset_generation", settings.run_id,
                        settings.resume, checkpoint_resumed=checkpoint.is_resume) as telemetry):
        completed = {}
        for record in checkpoint.read_records():
            try:
                sample = EvaluationSample.model_validate(record)
            except ValidationError:
                raise ValueError("Checkpoint contains an invalid dataset record") from None
            original = expected_samples.get(sample.test_id)
            if original is None:
                raise ValueError("Checkpoint contains an unexpected sample ID")
            if sample.test_id in completed:
                raise ValueError("Checkpoint contains duplicate successful sample IDs")
            if sample.model_dump(include=set(GoldenSample.model_fields)) != original.model_dump():
                raise ValueError("Checkpoint sample does not match the input dataset")
            completed[sample.test_id] = sample.model_dump(mode="json")

        checkpoint.prepare_append()
        telemetry.check_checkpoint_history(completed)
        previous = len(completed)
        sample_ids = [sample.test_id for sample in golden_samples]
        logger.info("Run: %s | Mode: %s", settings.run_id, "resume" if checkpoint.is_resume else "new")
        logger.info("Concurrency: %s | Selected: %s | Previously completed: %s | Remaining: %s",
                    settings.concurrency, len(golden_samples), previous, len(golden_samples) - previous)
        if len(completed) == len(golden_samples):
            _order_checkpoint(output_path, completed, sample_ids)
            shutdown.raise_if_requested()
            write_provenance(output_path, settings.run_id, index, index_sources, completed)
            logger.info("Newly completed: 0 | Failed: 0 | Status: completed | Duration: %.3f seconds",
                        time.perf_counter() - start_time)
            return

        newly_completed = 0
        failed = 0
        checkpoint_write_failed = False
        try:
            shutdown.raise_if_requested()
            with build_rag_pipeline(config.rag_config_path) as rag:
                pending = iter(sample for sample in golden_samples if sample.test_id not in completed)
                failure_seen = threading.Event()
                shutdown_logged = False

                def observe_shutdown():
                    nonlocal shutdown_logged
                    if shutdown.requested and not shutdown_logged:
                        logger.warning("Shutdown requested; finishing running dataset samples")
                        shutdown_logged = True
                    return shutdown.requested

                def generate_one(sample):
                    if failure_seen.is_set() or shutdown.requested:
                        return None
                    with execution_scope(sample_id=sample.test_id, sample_attempt_id=new_id()):
                        sample_start = time.perf_counter()
                        try:
                            result = rag.answer(sample.user_input)
                            output = EvaluationSample(
                                **sample.model_dump(),
                                response=result.response,
                                retrieved_contexts=result.retrieved_contexts,
                                retrieved_chunk_ids=result.retrieved_chunk_ids,
                            )
                            telemetry.record("sample", status="completed",
                                             duration_seconds=time.perf_counter() - sample_start)
                            return output
                        except BaseException as exc:
                            failure_seen.set()
                            if not isinstance(exc, TelemetryError):
                                telemetry.record("sample", status="failed",
                                                 duration_seconds=time.perf_counter() - sample_start)
                            raise

                def persist(sample):
                    nonlocal newly_completed, checkpoint_write_failed
                    record = sample.model_dump(mode="json")
                    try:
                        checkpoint.append(record)
                    except BaseException:
                        checkpoint_write_failed = True
                        raise
                    completed[sample.test_id] = record
                    newly_completed += 1
                    logger.info("Completed: %s/%s", len(completed), len(golden_samples))

                try:
                    if settings.concurrency == 1:
                        for sample in pending:
                            if observe_shutdown():
                                break
                            try:
                                result = generate_one(sample)
                                if result is None:
                                    if observe_shutdown():
                                        break
                                    raise RuntimeError("Dataset sample was not executed")
                                persist(result)
                            except Exception:
                                failed += 1
                                logger.error("Dataset sample execution failed")
                                raise
                    else:
                        first_error = None
                        with ThreadPoolExecutor(max_workers=settings.concurrency) as executor:
                            active = set()

                            def schedule():
                                while (len(active) < settings.concurrency
                                       and not failure_seen.is_set() and not observe_shutdown()):
                                    sample = next(pending, None)
                                    if sample is None:
                                        break
                                    context = copy_context()
                                    active.add(executor.submit(partial(context.run, generate_one), sample))

                            try:
                                schedule()
                                while active:
                                    done, active = wait(active, timeout=0.1, return_when=FIRST_COMPLETED)
                                    for future in done:
                                        if future.cancelled():
                                            continue
                                        try:
                                            sample = future.result()
                                        except BaseException as exc:
                                            failed += 1
                                            logger.error("Dataset sample execution failed")
                                            if first_error is None:
                                                first_error = exc
                                        else:
                                            if sample is None:
                                                continue
                                            persist(sample)
                                    if failure_seen.is_set() or observe_shutdown():
                                        for future in active:
                                            future.cancel()
                                    else:
                                        schedule()
                            finally:
                                for future in active:
                                    future.cancel()
                        if shutdown.requested:
                            observe_shutdown()
                            shutdown.raise_if_requested()
                        if first_error is not None:
                            raise first_error
                    if observe_shutdown():
                        shutdown.raise_if_requested()
                finally:
                    if not checkpoint_write_failed:
                        _order_checkpoint(output_path, completed, sample_ids)
        except ShutdownInterrupted:
            logger.info("Newly completed: %s | Failed: %s | Status: interrupted | Duration: %.3f seconds",
                        newly_completed, failed, time.perf_counter() - start_time)
            raise
        except BaseException:
            logger.info("Newly completed: %s | Failed: %s | Status: failed | Duration: %.3f seconds",
                        newly_completed, failed, time.perf_counter() - start_time)
            raise
        shutdown.raise_if_requested()
        write_provenance(output_path, settings.run_id, index, index_sources, completed)
        logger.info("Newly completed: %s | Failed: 0 | Status: completed | Duration: %.3f seconds",
                    newly_completed, time.perf_counter() - start_time)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config/evaluation.yaml",
    )

    args = parser.parse_args()

    setup_logging()

    try:
        generate_evaluation_dataset(args.config)
    except ShutdownInterrupted as exc:
        logger.warning("Evaluation dataset generation interrupted")
        raise SystemExit(exc.exit_code) from None
    except Exception:
        logger.exception("Evaluation dataset generation failed")
        raise SystemExit(1) from None