import argparse
import logging
import sys

from pydantic import ValidationError

from utils.logger import setup_logging
from utils.validate_development_run import (
    validate_holdout_preparation,
    validate_prepared_holdout_run,
)


logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline validation of the frozen holdout evaluation scope"
    )
    parser.add_argument(
        "--config",
        default="config/evaluation-r11-holdout-generation.yaml",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate holdout isolation, model settings and the existing index",
    )
    args = parser.parse_args(argv)
    setup_logging()
    try:
        result = (
            validate_holdout_preparation(args.config)
            if args.preflight_only
            else validate_prepared_holdout_run(args.config)
        )
    except (OSError, ValueError, ValidationError, KeyError) as exc:
        logger.error("Holdout artifact validation failed (%s)", type(exc).__name__)
        return 1
    logger.info(
        "Validated %s %s samples; dataset=%s; index=%s; chunks=%s",
        result["sample_count"],
        result["split"],
        result.get("dataset_sha256", result.get("source_dataset_sha256")),
        result["index_fingerprint"],
        result["index_chunk_count"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
