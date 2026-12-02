import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

from chromadb.errors import NotFoundError
from dotenv import load_dotenv
from pydantic import ValidationError

from config.quality_gate_schemas import QualityGateConfig
from config.schemas import DatasetConfig, EvaluationConfig, RAGConfig
from evaluation.schemas import EvaluationSample, GoldenSample
from rag.vector_store import VectorStore
from utils.config_loader import PROJECT_ROOT, load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.dataset_provenance import read_provenance
from utils.index_manifest import fingerprint_documents, manifest_path, validate_index
from utils.logger import setup_logging


logger = logging.getLogger(__name__)

STAGE_ORDER = (
    "ingestion",
    "generation",
    "scoring",
    "quality-gates",
    "dashboard-export",
)
DEFAULT_STAGES = (
    "generation",
    "scoring",
    "quality-gates",
    "dashboard-export",
)
API_STAGES = frozenset({"ingestion", "generation", "scoring"})
DEFAULT_QUALITY_CONFIGS = {
    "r5_dev_gen_20261201": "config/quality-gates-r5-development.yaml",
    "r8_chunk1000_gen_20261202": "config/quality-gates-r8-chunk-1000.yaml",
    "r9_topk5_gen_20261202": "config/quality-gates-r9-top-k-5.yaml",
    "r11_holdout_gen_20261202": "config/quality-gates-r11-holdout.yaml",
}


def parse_stages(value: str) -> tuple[str, ...]:
    if value == "all":
        return DEFAULT_STAGES
    requested = [stage.strip() for stage in value.split(",") if stage.strip()]
    if not requested or "all" in requested:
        raise ValueError("Stages must be 'all' or a comma-separated stage list")
    if len(requested) != len(set(requested)):
        raise ValueError("A workflow stage may be selected only once")
    unknown = set(requested) - set(STAGE_ORDER)
    if unknown:
        raise ValueError("Unknown workflow stage")
    return tuple(stage for stage in STAGE_ORDER if stage in requested)


def _quality_config_path(
    evaluation: EvaluationConfig, requested_path: str | None
) -> str:
    if requested_path:
        return requested_path
    try:
        return DEFAULT_QUALITY_CONFIGS[evaluation.generation.run_id]
    except KeyError:
        raise ValueError(
            "Provide --quality-gates-config for this evaluation run"
        ) from None


def _check_input_dataset(
    path: Path,
    expected_count: int,
    expected_split: str,
    expected_generation_run_id: str,
) -> list[EvaluationSample]:
    samples = load_jsonl(path, EvaluationSample)
    sample_ids = [sample.test_id for sample in samples]
    if (
        len(samples) != expected_count
        or len(set(sample_ids)) != expected_count
        or any(sample.split != expected_split for sample in samples)
    ):
        raise ValueError("Captured dataset does not match the configured split and sample count")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = read_provenance(path, digest, samples)
    if (
        provenance is None
        or provenance.generation_run_id != expected_generation_run_id
    ):
        raise ValueError(
            "Captured dataset has no matching verified generation provenance"
        )
    return samples


def validate_workflow_inputs(
    config_path: str,
    stages: tuple[str, ...],
    quality_gates_config_path: str | None = None,
    ingestion_config_path: str | None = None,
    *,
    require_api_key: bool = False,
) -> dict:
    load_dotenv(resolve_path(".env"))
    evaluation = load_config(config_path, EvaluationConfig)
    dataset_config = load_config(evaluation.dataset_config_path, DatasetConfig)
    settings = evaluation.generation
    dataset_settings = dataset_config.datasets[settings.split]
    golden_path = resolve_path(dataset_settings.path)
    golden_samples = load_jsonl(golden_path, GoldenSample)
    golden_ids = [sample.test_id for sample in golden_samples]
    expected_count = min(
        dataset_settings.expected_count,
        settings.sample_limit or dataset_settings.expected_count,
    )
    if (
        len(golden_samples) != dataset_settings.expected_count
        or len(set(golden_ids)) != len(golden_ids)
        or any(sample.split != settings.split for sample in golden_samples)
    ):
        raise ValueError("Golden dataset does not match the configured split and sample count")

    rag_config_path = ingestion_config_path or evaluation.rag_config_path
    rag_config = load_config(rag_config_path, RAGConfig)
    if (
        "ingestion" in stages
        and resolve_path(rag_config_path) != resolve_path(evaluation.rag_config_path)
    ):
        raise ValueError("Ingestion and generation must use the same RAG configuration")

    required_environment = set()
    if "ingestion" in stages:
        required_environment.add("EMBEDDING_MODEL")
    if "generation" in stages:
        required_environment.update({"GENERATION_MODEL", "EMBEDDING_MODEL"})
    if "scoring" in stages:
        required_environment.update(
            {
                evaluation.scoring.judge_model_env,
                evaluation.scoring.embedding_model_env,
            }
        )
    missing_environment = [
        name for name in sorted(required_environment) if not os.environ.get(name)
    ]
    if missing_environment:
        raise ValueError(
            "Required model environment variables are missing: "
            + ", ".join(missing_environment)
        )
    if require_api_key and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is required for the selected billable stages")

    index = None
    if "ingestion" in stages:
        fingerprint_documents(rag_config)
        if manifest_path(rag_config).exists():
            raise ValueError(
                "The target index already has a manifest; choose a new collection "
                "instead of rebuilding or overwriting it"
            )
        store_path = resolve_path(rag_config.vector_store.persist_directory)
        if store_path.exists():
            try:
                store = VectorStore(rag_config.vector_store)
            except NotFoundError:
                pass
            else:
                if store.count() > 0:
                    raise ValueError(
                        "The target vector collection is not empty; ingestion is refused"
                    )
                if (
                    store.collection.configuration["hnsw"]["space"]
                    != rag_config.vector_store.distance_metric
                ):
                    raise ValueError(
                        "The empty target collection has an incompatible distance metric"
                    )
    elif "generation" in stages:
        index, _ = validate_index(
            rag_config, os.environ["EMBEDDING_MODEL"]
        )

    generated_path = (
        resolve_path(settings.output_directory) / f"{settings.run_id}.jsonl"
    )
    if "generation" in stages and "scoring" in stages:
        if resolve_path(evaluation.scoring.input_path) != generated_path:
            raise ValueError(
                "Scoring input must be the configured generation run output"
            )

    if (
        "generation" not in stages
        and ("scoring" in stages or "quality-gates" in stages)
    ):
        input_path = resolve_path(evaluation.scoring.input_path)
        if not input_path.is_file():
            raise FileNotFoundError(
                "Scoring input is unavailable; generate or provision the exact dataset first"
            )
        _check_input_dataset(
            input_path,
            expected_count,
            settings.split,
            settings.run_id,
        )

    gate_path = None
    gates = None
    if "quality-gates" in stages:
        if evaluation.scoring.run_id is None:
            raise ValueError(
                "Quality-gate execution requires an explicit scoring run ID"
            )
        gate_path = _quality_config_path(evaluation, quality_gates_config_path)
        gates = load_config(gate_path, QualityGateConfig)
        if (
            gates.dataset_path != evaluation.scoring.input_path
            or gates.dataset_split != settings.split
            or gates.expected_sample_count != expected_count
            or gates.generation_run_id != settings.run_id
            or resolve_path(gates.results_directory)
            != resolve_path(evaluation.scoring.output_directory)
        ):
            raise ValueError(
                "Quality-gate configuration does not match the selected evaluation run"
            )
        if "scoring" not in stages:
            result_path = (
                resolve_path(evaluation.scoring.output_directory)
                / f"{evaluation.scoring.run_id}.manifest.json"
            )
            if not result_path.is_file():
                raise FileNotFoundError(
                    "Scoring artifacts are unavailable; run scoring before quality gates"
                )

    return {
        "evaluation": evaluation,
        "rag_config": rag_config,
        "dataset_split": settings.split,
        "expected_sample_count": expected_count,
        "index_fingerprint": index.index_fingerprint if index is not None else None,
        "quality_gates_config_path": gate_path,
        "quality_gates": gates,
    }


def _command_for_stage(
    stage: str,
    config_path: str,
    quality_gates_config_path: str | None,
    ingestion_config_path: str | None,
    dashboard_output: str,
    evaluation: EvaluationConfig,
) -> list[str]:
    python = sys.executable
    if stage == "ingestion":
        return [
            python,
            "-m",
            "pipelines.ingest_documents",
            "--config",
            ingestion_config_path or evaluation.rag_config_path,
        ]
    if stage == "generation":
        return [python, "-m", "pipelines.generate_evaluation_dataset", "--config", config_path]
    if stage == "scoring":
        return [python, "-m", "pipelines.run_evaluation", "--config", config_path]
    if stage == "quality-gates":
        if evaluation.scoring.run_id is None:
            raise ValueError("Quality-gate execution requires an explicit scoring run ID")
        if quality_gates_config_path is None:
            raise ValueError("Quality-gate configuration is unavailable")
        return [
            python,
            "-m",
            "utils.quality_gates",
            "--config",
            quality_gates_config_path,
            "--run-id",
            evaluation.scoring.run_id,
        ]
    if stage == "dashboard-export":
        return [
            python,
            "-m",
            "utils.dashboard_export",
            "--repo",
            str(PROJECT_ROOT),
            "--output",
            dashboard_output,
        ]
    raise ValueError("Unknown workflow stage")


def run_workflow(
    *,
    config_path: str,
    stages: tuple[str, ...],
    quality_gates_config_path: str | None = None,
    ingestion_config_path: str | None = None,
    dashboard_output: str = "dashboard/public/data/dashboard.v1.json",
    dry_run: bool = False,
    allow_api: bool = False,
    spending_allowance_usd: str | None = None,
    command_runner=None,
) -> int:
    billable_stages = [stage for stage in stages if stage in API_STAGES]
    if not dry_run and billable_stages and not allow_api:
        raise ValueError(
            "Billable stages require explicit --allow-api authorization"
        )
    if not dry_run and billable_stages:
        if spending_allowance_usd is None:
            raise ValueError(
                "Billable stages require --spending-allowance-usd"
            )
        try:
            allowance = Decimal(spending_allowance_usd)
        except InvalidOperation:
            raise ValueError("Spending allowance must be a positive finite number") from None
        if not allowance.is_finite() or allowance <= 0:
            raise ValueError("Spending allowance must be a positive finite number")

    preflight_started = time.perf_counter()
    preflight = validate_workflow_inputs(
        config_path,
        stages,
        quality_gates_config_path,
        ingestion_config_path,
        require_api_key=bool(not dry_run and billable_stages),
    )
    evaluation = preflight["evaluation"]
    gates_config = preflight["quality_gates_config_path"]
    logger.info(
        "Preflight passed: split=%s samples=%s index=%s | duration=%.3f seconds",
        preflight["dataset_split"],
        preflight["expected_sample_count"],
        preflight["index_fingerprint"] or "verified by captured provenance",
        time.perf_counter() - preflight_started,
    )
    for stage in stages:
        logger.info(
            "Stage plan: %s | %s",
            stage,
            "billable API stage; requires OPENAI_API_KEY"
            if stage in API_STAGES
            else "offline stage",
        )
    if dry_run:
        logger.info("Dry run complete; no pipeline stages or API calls were executed")
        return 0
    if billable_stages:
        logger.warning(
            "Spending allowance USD %s is operational only; it is not a provider-side hard cap",
            spending_allowance_usd,
        )

    runner = command_runner or subprocess.run
    results = []
    for stage in stages:
        command = _command_for_stage(
            stage,
            config_path,
            gates_config,
            ingestion_config_path,
            dashboard_output,
            evaluation,
        )
        started = time.perf_counter()
        try:
            completed = runner(command, cwd=PROJECT_ROOT, check=False)
        except OSError as exc:
            logger.error(
                "Stage %s could not start (%s)",
                stage,
                type(exc).__name__,
            )
            return 1
        duration = time.perf_counter() - started
        status = "passed" if completed.returncode == 0 else "failed"
        logger.info(
            "Stage %s: %s | exit=%s | duration=%.3f seconds",
            stage,
            status,
            completed.returncode,
            duration,
        )
        results.append((stage, status))
        if stage == "quality-gates":
            gates = preflight["quality_gates"]
            report_path = (
                resolve_path(gates.output_directory)
                / f"{evaluation.scoring.run_id}_{gates.proposal_id}.json"
            )
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                if completed.returncode == 0:
                    raise ValueError(
                        "Quality-gate command succeeded without a readable result report"
                    ) from None
                logger.warning("Quality-gate result report is unavailable")
            else:
                if not isinstance(report, dict):
                    raise ValueError("Quality-gate result report is invalid")
                overall_status = report.get("overall_status")
                if overall_status not in {"pass", "fail", "incomplete"}:
                    raise ValueError("Quality-gate result report has an invalid status")
                logger.info(
                    "RAGAS quality-gate outcome: %s | mode=%s",
                    overall_status,
                    "enforced" if gates.enforcement_enabled else "advisory",
                )
        if completed.returncode != 0:
            logger.error("Workflow stopped after failed stage: %s", stage)
            break
        if stage == "ingestion":
            validate_index(
                preflight["rag_config"],
                os.environ["EMBEDDING_MODEL"],
            )
            logger.info("Post-ingestion index verification: passed")

    status = "passed" if len(results) == len(stages) and all(
        outcome == "passed" for _, outcome in results
    ) else "failed"
    logger.info(
        "Workflow status: %s | completed stages=%s/%s",
        status,
        len(results),
        len(stages),
    )
    return 0 if status == "passed" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orchestrate the existing RAG evaluation pipeline stages"
    )
    parser.add_argument(
        "--config",
        default="config/evaluation-r5-development-generation.yaml",
        help="Evaluation generation and scoring configuration",
    )
    parser.add_argument(
        "--stages",
        default="all",
        help="Comma-separated stages, or 'all' (ingestion remains opt-in)",
    )
    parser.add_argument("--quality-gates-config")
    parser.add_argument("--ingestion-config")
    parser.add_argument(
        "--dashboard-output",
        default="dashboard/public/data/dashboard.v1.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local inputs and print the plan without running pipeline stages",
    )
    parser.add_argument(
        "--allow-api",
        action="store_true",
        help="Explicitly authorize billable ingestion, generation, or scoring calls",
    )
    parser.add_argument(
        "--spending-allowance-usd",
        help="Operational stopping threshold; not a provider-side spending cap",
    )
    args = parser.parse_args(argv)
    setup_logging()
    try:
        stages = parse_stages(args.stages)
        return run_workflow(
            config_path=args.config,
            stages=stages,
            quality_gates_config_path=args.quality_gates_config,
            ingestion_config_path=args.ingestion_config,
            dashboard_output=args.dashboard_output,
            dry_run=args.dry_run,
            allow_api=args.allow_api,
            spending_allowance_usd=args.spending_allowance_usd,
        )
    except ValidationError as exc:
        logger.error("Workflow preflight or execution failed (%s)", type(exc).__name__)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Workflow preflight or execution failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
