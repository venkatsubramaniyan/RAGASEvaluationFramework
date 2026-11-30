import argparse
import logging

from config.schemas import DatasetConfig, EvaluationConfig
from evaluation.schemas import GoldenSample, EvaluationSample
from rag.factory import build_rag_pipeline
from utils.config_loader import load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.logger import setup_logging


logger = logging.getLogger(__name__)


def generate_evaluation_dataset(config_path: str) -> None:

    config = load_config(config_path, EvaluationConfig)
    settings = config.generation

    dataset_config = load_config(
        config.dataset_config_path,
        DatasetConfig,
    )

    dataset_settings = dataset_config.datasets[settings.split]

    golden_samples = load_jsonl(
        resolve_path(dataset_settings.path),
        GoldenSample,
    )

    if len(golden_samples) != dataset_settings.expected_count:
        raise ValueError("Golden dataset count mismatch")

    if settings.sample_limit is not None:
        golden_samples = golden_samples[:settings.sample_limit]

    output_directory = resolve_path(settings.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / f"{settings.run_id}.jsonl"

    completed_ids = set()

    logger.info("Dataset split: %s", settings.split)

    if output_path.exists():
        if not settings.resume:
            raise FileExistsError(
                f"Output already exists: {output_path}"
            )

        if output_path.stat().st_size > 0:
            existing_samples = load_jsonl(
                output_path,
                EvaluationSample,
            )

            expected_samples = {
                sample.test_id: sample
                for sample in golden_samples
            }

            for sample in existing_samples:
                original = expected_samples.get(sample.test_id)

                if original is None:
                    raise ValueError(
                        f"Unexpected sample: {sample.test_id}"
                    )

                if sample.test_id in completed_ids:
                    raise ValueError(
                        f"Duplicate sample: {sample.test_id}"
                    )

                if sample.model_dump(
                    include=set(GoldenSample.model_fields)
                ) != original.model_dump():
                    raise ValueError(
                        f"Golden sample changed: {sample.test_id}"
                    )

                completed_ids.add(sample.test_id)

    if settings.concurrency != 1:
        raise ValueError(
            "Only sequential execution is currently supported"
        )

    logger.info("Selected samples: %s", len(golden_samples))
    logger.info("Previously completed: %s", len(completed_ids))

    if len(completed_ids) == len(golden_samples):
        logger.info("All samples already completed")
        return

    rag = build_rag_pipeline(config.rag_config_path)

    with output_path.open("a", encoding="utf-8") as file:

        for sample in golden_samples:

            if sample.test_id in completed_ids:
                continue

            logger.debug("Processing dataset sample")

            try:
                result = rag.answer(sample.user_input)

                evaluation_sample = EvaluationSample(
                    **sample.model_dump(),
                    response=result.response,
                    retrieved_contexts=result.retrieved_contexts,
                    retrieved_chunk_ids=result.retrieved_chunk_ids,
                )

                file.write(
                    evaluation_sample.model_dump_json() + "\n"
                )

                file.flush()

                completed_ids.add(sample.test_id)

                logger.info(
                    "Completed: %s/%s",
                    len(completed_ids),
                    len(golden_samples),
                )

            except Exception:
                logger.error("Dataset sample execution failed")
                raise

    logger.info("Evaluation dataset written")
    logger.info("Evaluation dataset generation: PASSED")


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
    except Exception:
        logger.exception("Evaluation dataset generation failed")
        raise SystemExit(1) from None