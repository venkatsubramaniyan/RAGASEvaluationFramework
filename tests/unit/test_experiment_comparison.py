import pytest

from config.experiment_comparison_schemas import ExperimentComparisonConfig
from evaluation.schemas import EvaluationSample
from utils.experiment_comparison import (
    METRICS,
    _load_telemetry,
    _compare_samples,
    _cost_comparison,
    _metric_summary,
    _score_run,
    validate_experiment_configuration,
)


def _sample(sample_id: str, *, response: str, context: str, chunk_id: str) -> EvaluationSample:
    return EvaluationSample.model_validate({
        "test_id": sample_id,
        "user_input": "Synthetic question",
        "reference": "Synthetic reference",
        "reference_contexts": ["Reference context"],
        "source": {
            "document": "policy.pdf",
            "uin": "SYNTHETIC",
            "pages": [1],
            "clauses": "1",
        },
        "category": "coverage",
        "scenario_type": "conditions",
        "severity": "critical" if sample_id == "INS_022" else "high",
        "split": "development",
        "response": response,
        "retrieved_contexts": [context],
        "retrieved_chunk_ids": [chunk_id],
    })


def _scores(value: float) -> dict[str, float]:
    return {metric: value for metric in METRICS}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("path", "expected_type", "strategy"),
    [
        ("config/experiment-comparison-r8-chunk-1000.yaml", "chunking", "new_isolated_index"),
        ("config/experiment-comparison-r9-top-k-5.yaml", "retrieval", "reuse_verified_baseline_index"),
    ],
)
def test_prepared_experiment_configs_isolate_the_intended_variable(path, expected_type, strategy):
    from config.quality_gate_schemas import QualityGateConfig
    from utils.config_loader import load_config

    config = load_config(path, ExperimentComparisonConfig)

    identity = validate_experiment_configuration(config)

    assert identity["experiment_type"] == expected_type
    assert identity["index_strategy"] == strategy
    assert identity["metrics"] == list(METRICS)
    assert identity["generation_run_id"] == config.experiment_generation_run_id
    assert identity["scoring_run_id"] == config.experiment_scoring_run_id
    baseline_gates = load_config(
        "config/quality-gates-r5-development.yaml", QualityGateConfig
    )
    experiment_gate_path = (
        "config/quality-gates-r8-chunk-1000.yaml"
        if expected_type == "chunking"
        else "config/quality-gates-r9-top-k-5.yaml"
    )
    experiment_gates = load_config(experiment_gate_path, QualityGateConfig)
    assert experiment_gates.sample.minimum_scores == baseline_gates.sample.minimum_scores
    assert experiment_gates.aggregate.minimum_scores == baseline_gates.aggregate.minimum_scores
    assert experiment_gates.critical.minimum_scores == baseline_gates.critical.minimum_scores
    assert experiment_gates.critical.severity_values == baseline_gates.critical.severity_values
    assert experiment_gates.critical.business_checks == baseline_gates.critical.business_checks
    assert experiment_gates.enforcement_enabled is False
    assert experiment_gates.approval.approved is False


@pytest.mark.unit
def test_pairs_samples_by_order_and_identifies_critical_regressions_and_context_changes():
    baseline = [
        _sample("INS_022", response="baseline answer", context="old evidence", chunk_id="old"),
        _sample("INS_023", response="same answer", context="same evidence", chunk_id="same"),
    ]
    experiment = [
        _sample("INS_022", response="changed answer", context="new evidence", chunk_id="new"),
        _sample("INS_023", response="same answer", context="same evidence", chunk_id="same"),
    ]

    rows = _compare_samples(
        baseline,
        experiment,
        {"INS_022": _scores(0.9), "INS_023": _scores(0.8)},
        {"INS_022": _scores(0.7), "INS_023": _scores(0.8)},
    )

    critical = rows[0]
    assert critical["critical_regressed"] is True
    assert critical["retrieved_contexts_changed"] is True
    assert critical["added_chunk_ids"] == ["new"]
    assert critical["removed_chunk_ids"] == ["old"]
    assert critical["evidence_assessment"] == "insufficient_evidence"
    assert rows[1]["metrics"]["faithfulness"]["status"] == "unchanged"
    assert "changed answer" not in str(rows)
    assert "new evidence" not in str(rows)


@pytest.mark.unit
def test_comparison_rejects_mismatched_pairs_and_reports_incomplete_metric_coverage():
    baseline = [_sample("INS_022", response="a", context="a", chunk_id="a")]
    wrong_id = [_sample("INS_023", response="b", context="b", chunk_id="b")]

    with pytest.raises(ValueError, match="IDs or ordering differ"):
        _compare_samples(baseline, wrong_id, {}, {})

    rows = _compare_samples(baseline, baseline, {}, {})
    summary = _metric_summary(rows, expected_count=1)
    assert summary["faithfulness"]["paired_sample_count"] == 0
    assert summary["faithfulness"]["mean_delta"] is None
    assert summary["faithfulness"]["delta_status"] == "incomplete_pair_coverage"


@pytest.mark.unit
def test_missing_scoring_artifacts_remain_incomplete_without_fabricated_scores(tmp_path):
    sample = _sample("INS_022", response="answer", context="evidence", chunk_id="chunk")

    result = _score_run(
        "missing-score",
        str(tmp_path / "missing-results"),
        "a" * 64,
        [sample],
        None,
        "gpt-4o",
        "text-embedding-3-small",
    )

    assert result["complete"] is False
    assert result["results_status"] == "missing"
    assert result["completed_samples"] == 0
    assert result["missing_samples"] == 1
    assert all(value is None for value in result["aggregate_scores"].values())
    assert result["telemetry"]["artifact_status"] == "missing"


@pytest.mark.unit
def test_telemetry_does_not_claim_complete_history_when_execution_events_are_missing(tmp_path):
    summary_path = tmp_path / "run.telemetry.summary.json"
    summary_path.write_text(
        '{"schema_version":1,"pipeline":"dataset_generation","run_id":"run-1",'
        '"status":"completed","history_complete":true,"totals":{}}',
        encoding="utf-8",
    )

    telemetry = _load_telemetry(
        summary_path, tmp_path / "run.telemetry.jsonl", "run-1", "dataset_generation"
    )

    assert telemetry["artifact_status"] == "available"
    assert telemetry["history_complete"] is False
    assert telemetry["events_status"] == "missing_or_invalid"
    assert telemetry["execution_duration_seconds"] is None


@pytest.mark.unit
def test_cost_comparison_excludes_reused_baseline_index_from_incremental_cost():
    def telemetry(amount: str) -> dict:
        return {"totals": {"cost_usd": amount, "cost_complete": True}}

    baseline_score = {"telemetry": telemetry("0.30")}
    experiment_score = {"telemetry": telemetry("0.60")}
    reused = _cost_comparison(
        telemetry("0.10"), telemetry("0.20"), baseline_score,
        telemetry("0.10"), telemetry("0.40"), experiment_score, True,
    )
    rebuilt = _cost_comparison(
        telemetry("0.10"), telemetry("0.20"), baseline_score,
        telemetry("0.50"), telemetry("0.40"), experiment_score, False,
    )

    assert reused["experiment"]["incremental_cost_usd"] == "1.00"
    assert reused["experiment"]["incremental_index_cost_usd"] == "0"
    assert reused["experiment"]["index_reused"] is True
    assert rebuilt["experiment"]["incremental_cost_usd"] == "1.50"
