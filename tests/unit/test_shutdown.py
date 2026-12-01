import signal

import pytest
from pydantic import ValidationError

from config.schemas import ScoringConfig
from utils.shutdown import ShutdownCoordinator, ShutdownInterrupted


def scoring_settings():
    return {
        "input_path": "input.jsonl",
        "output_directory": "output",
        "judge_model_env": "JUDGE_MODEL",
        "embedding_model_env": "EMBEDDING_MODEL",
        "metrics": ["faithfulness"],
        "sample_concurrency": 1,
        "metric_concurrency": 1,
        "max_concurrent_metric_tasks": 1,
    }


def test_signal_handlers_request_without_raising_and_are_restored():
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with pytest.raises(RuntimeError):
        with ShutdownCoordinator() as coordinator:
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)
            assert coordinator.requested
            assert coordinator.signal_number == signal.SIGINT
            with pytest.raises(ShutdownInterrupted) as interruption:
                coordinator.raise_if_requested()
            assert interruption.value.exit_code == 130
            raise RuntimeError("synthetic")
    assert {sig: signal.getsignal(sig) for sig in previous} == previous


def test_grace_period_default_and_zero():
    assert ScoringConfig.model_validate(scoring_settings()).shutdown_grace_seconds == 30
    settings = scoring_settings()
    settings["shutdown_grace_seconds"] = 0
    assert ScoringConfig.model_validate(settings).shutdown_grace_seconds == 0


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_grace_period_is_rejected(value):
    settings = scoring_settings()
    settings["shutdown_grace_seconds"] = value
    with pytest.raises(ValidationError):
        ScoringConfig.model_validate(settings)
