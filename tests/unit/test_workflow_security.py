from pathlib import Path
import re

import yaml


WORKFLOW_PATH = Path(".github/workflows/offline-ci.yml")
ACTION_SHA = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")


def test_offline_ci_is_pinned_secret_free_and_never_runs_live_evaluations():
    source = WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = yaml.load(source, Loader=yaml.BaseLoader)

    assert workflow["on"]["pull_request"]["branches"] == ["main"]
    assert workflow["on"]["push"]["branches"] == ["main"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "secrets." not in source
    assert "pull_request_target" not in source
    assert "RUN_LIVE_TESTS" not in source
    assert "OPENAI_API_KEY" not in source
    assert "ingest_documents" not in source
    assert "generate_evaluation_dataset" not in source
    assert "run_evaluation" not in source

    steps = workflow["jobs"]["offline"]["steps"]
    uses = [step["uses"] for step in steps if "uses" in step]
    assert uses
    assert all(ACTION_SHA.fullmatch(action) for action in uses)

    upload = next(step for step in steps if step.get("uses", "").startswith("actions/upload-artifact@"))
    assert upload["with"]["retention-days"] == "7"
    assert "dashboard/dist/" in upload["with"]["path"]
    assert "artifacts/python-tests.xml" in upload["with"]["path"]


def test_workflow_sources_are_not_processed_as_shell_arguments():
    workflow = yaml.load(WORKFLOW_PATH.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    commands = [
        step["run"]
        for step in workflow["jobs"]["offline"]["steps"]
        if "run" in step
    ]
    command_text = "\n".join(commands)

    assert "git diff --check" in command_text
    assert "npm ci" in command_text
    assert "pytest" in command_text and "not live" in command_text
    assert "utils.validate_configs" in command_text
    assert "npm run test" in command_text
    assert "npm run typecheck" in command_text
    assert "npm run lint" in command_text
    assert "npm run build" in command_text
