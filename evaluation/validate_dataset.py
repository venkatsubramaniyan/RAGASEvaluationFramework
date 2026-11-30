import argparse
import logging
from collections import Counter

from config.schemas import DatasetConfig
from evaluation.schemas import GoldenSample
from utils.config_loader import load_config, resolve_path
from utils.dataset_loader import load_jsonl
from utils.logger import setup_logging


logger = logging.getLogger(__name__)


def validate_datasets(config_path: str) -> None:

    config = load_config(config_path, DatasetConfig)
    documents_dir = resolve_path(config.documents_dir)

    all_samples: list[GoldenSample] = []

    logger.info("Validating datasets")

    for split, settings in config.datasets.items():

        samples = load_jsonl(
            resolve_path(settings.path),
            GoldenSample,
        )

        if len(samples) != settings.expected_count:
            raise ValueError(
                f"{split}: Expected {settings.expected_count} "
                f"samples, found {len(samples)}"
            )

        for sample in samples:

            if sample.split != split:
                raise ValueError(
                    f"Incorrect split: {sample.test_id}"
                )

            document = documents_dir / sample.source.document

            if not document.is_file():
                raise FileNotFoundError(
                    f"Source document missing: {document}"
                )

        all_samples.extend(samples)

        logger.info("Validated %s samples in a split", len(samples))

    ids = Counter(
        sample.test_id for sample in all_samples
    )

    duplicates = [
        key for key, count in ids.items() if count > 1
    ]

    if duplicates:
        raise ValueError(f"Duplicate test IDs: {duplicates}")

    questions = Counter(
        sample.user_input.strip().casefold()
        for sample in all_samples
    )

    if any(count > 1 for count in questions.values()):
        raise ValueError("Duplicate questions detected")

    logger.info("Total samples: %s", len(all_samples))
    logger.info("Schema validation: PASSED")
    logger.info("Dataset integrity checks: PASSED")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config/dataset.yaml",
    )

    args = parser.parse_args()

    setup_logging()

    try:
        validate_datasets(args.config)
    except Exception:
        logger.exception("Dataset validation failed")
        raise SystemExit(1) from None