import argparse
import logging
import sys

import yaml

from config.comparison_schemas import JudgeComparisonConfig
from config.experiment_comparison_schemas import ExperimentComparisonConfig
from config.pricing_schemas import PricingConfig
from config.quality_gate_schemas import QualityGateConfig
from config.reliability_schemas import APIReliabilityConfig
from config.schemas import DatasetConfig, EvaluationConfig, RAGConfig
from utils.config_loader import load_config, resolve_path
from utils.logger import setup_logging


logger = logging.getLogger(__name__)

CONFIG_SCHEMAS = (
    ("config/api_reliability.yaml", APIReliabilityConfig),
    ("config/dataset.yaml", DatasetConfig),
    ("config/evaluation.yaml", EvaluationConfig),
    ("config/evaluation-r5-development-generation.yaml", EvaluationConfig),
    ("config/evaluation-r5-development-gpt4o.yaml", EvaluationConfig),
    ("config/evaluation-r5-development-gpt5.yaml", EvaluationConfig),
    ("config/evaluation-r8-chunk-1000.yaml", EvaluationConfig),
    ("config/evaluation-r9-top-k-5.yaml", EvaluationConfig),
    ("config/evaluation-r11-holdout-generation.yaml", EvaluationConfig),
    ("config/evaluation-r11-holdout-gpt4o.yaml", EvaluationConfig),
    ("config/experiment-comparison-r8-chunk-1000.yaml", ExperimentComparisonConfig),
    ("config/experiment-comparison-r9-top-k-5.yaml", ExperimentComparisonConfig),
    ("config/judge-comparison-r5-development.yaml", JudgeComparisonConfig),
    ("config/model_pricing.yaml", PricingConfig),
    ("config/quality-gates-r5-development.yaml", QualityGateConfig),
    ("config/quality-gates-r8-chunk-1000.yaml", QualityGateConfig),
    ("config/quality-gates-r9-top-k-5.yaml", QualityGateConfig),
    ("config/quality-gates-r11-holdout.yaml", QualityGateConfig),
    ("config/rag.yaml", RAGConfig),
    ("config/rag-r5-development.yaml", RAGConfig),
    ("config/rag-r8-chunk-1000.yaml", RAGConfig),
    ("config/rag-r9-top-k-5.yaml", RAGConfig),
)


def validate_repository_configs() -> int:
    for relative_path, schema in CONFIG_SCHEMAS:
        config = load_config(relative_path, schema)
        if isinstance(config, EvaluationConfig):
            references = (config.dataset_config_path, config.rag_config_path)
        elif isinstance(config, ExperimentComparisonConfig):
            references = (
                config.baseline_evaluation_config_path,
                config.experiment_evaluation_config_path,
            )
        else:
            references = ()
        for reference in references:
            if not resolve_path(reference).is_file():
                raise FileNotFoundError(
                    f"{relative_path} references a missing configuration file"
                )

    logging_path = resolve_path("config/logging.yaml")
    with logging_path.open("r", encoding="utf-8") as file:
        logging_config = yaml.safe_load(file)
    if not isinstance(logging_config, dict):
        raise ValueError("config/logging.yaml must contain a mapping")

    return len(CONFIG_SCHEMAS) + 1


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        description="Validate repository configuration schemas without local run artifacts"
    ).parse_args(argv)
    setup_logging()
    try:
        count = validate_repository_configs()
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        logger.error("Repository configuration validation failed (%s)", type(exc).__name__)
        return 1
    logger.info("Validated %s configuration files", count)
    return 0


if __name__ == "__main__":
    sys.exit(main())
