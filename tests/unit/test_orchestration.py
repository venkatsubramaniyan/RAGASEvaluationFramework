import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from config.quality_gate_schemas import QualityGateConfig
from config.schemas import EvaluationConfig, RAGConfig
from pipelines import orchestrate_evaluation as orchestration
from utils.config_loader import load_config


def _preflight(monkeypatch):
    evaluation = load_config(
        "config/evaluation-r5-development-generation.yaml",
        EvaluationConfig,
    )
    rag_config = load_config(
        evaluation.rag_config_path,
        RAGConfig,
    )
    gates = load_config(
        "config/quality-gates-r5-development.yaml",
        QualityGateConfig,
    )
    monkeypatch.setattr(
        orchestration,
        "validate_workflow_inputs",
        lambda *args, **kwargs: {
            "evaluation": evaluation,
            "rag_config": rag_config,
            "dataset_split": "development",
            "expected_sample_count": 35,
            "index_fingerprint": "synthetic-index",
            "quality_gates_config_path": "config/quality-gates-r5-development.yaml",
            "quality_gates": gates,
        },
    )


@pytest.mark.unit
def test_all_stages_are_ordered_and_ingestion_is_opt_in():
    assert orchestration.parse_stages("all") == (
        "generation",
        "scoring",
        "quality-gates",
        "dashboard-export",
    )
    assert orchestration.parse_stages(
        "dashboard-export,scoring,ingestion,generation"
    ) == (
        "ingestion",
        "generation",
        "scoring",
        "dashboard-export",
    )
    with pytest.raises(ValueError, match="only once"):
        orchestration.parse_stages("scoring,scoring")
    with pytest.raises(ValueError, match="Unknown"):
        orchestration.parse_stages("live")


@pytest.mark.unit
def test_dry_run_validates_and_reports_plan_without_starting_pipeline(
    monkeypatch, caplog
):
    caplog.set_level("INFO", logger="pipelines.orchestrate_evaluation")
    _preflight(monkeypatch)

    def forbidden_runner(*args, **kwargs):
        raise AssertionError("dry run must not start a pipeline process")

    result = orchestration.run_workflow(
        config_path="config/evaluation-r5-development-generation.yaml",
        stages=orchestration.parse_stages("all"),
        dry_run=True,
        command_runner=forbidden_runner,
    )

    assert result == 0
    assert "billable API stage" in caplog.text
    assert "no pipeline stages or API calls were executed" in caplog.text


@pytest.mark.unit
def test_billable_stages_require_explicit_api_approval_and_allowance(monkeypatch):
    _preflight(monkeypatch)
    stages = ("generation",)

    with pytest.raises(ValueError, match="--allow-api"):
        orchestration.run_workflow(
            config_path="config/evaluation-r5-development-generation.yaml",
            stages=stages,
        )
    with pytest.raises(ValueError, match="--spending-allowance-usd"):
        orchestration.run_workflow(
            config_path="config/evaluation-r5-development-generation.yaml",
            stages=stages,
            allow_api=True,
        )
    with pytest.raises(ValueError, match="positive finite"):
        orchestration.run_workflow(
            config_path="config/evaluation-r5-development-generation.yaml",
            stages=stages,
            allow_api=True,
            spending_allowance_usd="NaN",
        )


@pytest.mark.unit
def test_stages_run_in_order_without_shell_and_stop_after_failure(monkeypatch):
    _preflight(monkeypatch)
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=1 if len(calls) == 2 else 0)

    result = orchestration.run_workflow(
        config_path="config/evaluation-r5-development-generation.yaml",
        stages=orchestration.parse_stages("all"),
        allow_api=True,
        spending_allowance_usd="1.50",
        command_runner=runner,
    )

    assert result == 1
    assert len(calls) == 2
    assert calls[0][0][2] == "pipelines.generate_evaluation_dataset"
    assert calls[1][0][2] == "pipelines.run_evaluation"
    assert all(call[1]["check"] is False for call in calls)
    assert all("shell" not in call[1] for call in calls)
    assert all(isinstance(call[0], list) for call in calls)


@pytest.mark.unit
def test_advisory_quality_gate_failure_is_reported_without_blocking(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="pipelines.orchestrate_evaluation")
    _preflight(monkeypatch)
    gates = load_config(
        "config/quality-gates-r5-development.yaml",
        QualityGateConfig,
    )
    report_path = tmp_path / f"r5_dev_gpt4o_20261201_{gates.proposal_id}.json"
    report_path.write_text(
        json.dumps({"overall_status": "fail"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        orchestration,
        "resolve_path",
        lambda value: tmp_path if value == gates.output_directory else Path(value),
    )

    result = orchestration.run_workflow(
        config_path="config/evaluation-r5-development-generation.yaml",
        stages=("quality-gates",),
        command_runner=lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )

    assert result == 0
    assert "RAGAS quality-gate outcome: fail | mode=advisory" in caplog.text


@pytest.mark.unit
def test_repository_config_validation_needs_no_local_execution_artifacts():
    from utils.validate_configs import validate_repository_configs

    validate_repository_configs()
