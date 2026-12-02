import asyncio
import json
import runpy
import signal
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import yaml

import pipelines.generate_evaluation_dataset as generation
import pipelines.run_evaluation as scoring
from utils.checkpoint import RunCheckpoint, atomic_json
from utils.shutdown import ShutdownCoordinator, ShutdownInterrupted
from utils.index_manifest import IndexManifest, _index_identity, validate_index as real_validate_index


pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def prevent_external_network(monkeypatch):
    connect = socket.socket.connect

    def offline_connect(sock, address):
        if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
            return connect(sock, address)
        raise AssertionError("External network is disabled")

    monkeypatch.setattr(socket.socket, "connect", offline_connect)


def write_yaml(path, value):
    path.write_text(yaml.safe_dump(value), encoding="utf-8")


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    samples = [
        {
            "test_id": f"sample-{index}",
            "user_input": f"question {index}",
            "reference": "reference",
            "reference_contexts": ["context"],
            "source": {"document": "doc", "uin": "id", "pages": [1], "clauses": "clause"},
            "category": "category",
            "scenario_type": "scenario",
            "severity": "low",
            "split": "development",
        }
        for index in range(1, 4)
    ]
    golden = tmp_path / "golden.jsonl"
    write_jsonl(golden, samples)
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("synthetic prompt", encoding="utf-8")
    dataset_config = tmp_path / "dataset.yaml"
    write_yaml(dataset_config, {
        "version": "1", "documents_dir": str(tmp_path),
        "datasets": {"development": {"path": str(golden), "expected_count": 3}},
    })
    rag_config = tmp_path / "rag.yaml"
    write_yaml(rag_config, {
        "version": "1", "documents_dir": str(tmp_path),
        "chunking": {"chunk_size": 100, "chunk_overlap": 10, "encoding": "cl100k_base"},
        "vector_store": {
            "persist_directory": str(tmp_path / "vectors"),
            "collection_name": "collection", "distance_metric": "cosine",
        },
        "retrieval": {"top_k": 3},
        "embedding": {"batch_size": 10},
        "generation": {"max_output_tokens": 50, "prompt_path": str(prompt)},
    })
    output = tmp_path / "generated"
    reports = tmp_path / "reports"
    config_path = tmp_path / "evaluation.yaml"
    config = {
        "version": "1", "dataset_config_path": str(dataset_config),
        "rag_config_path": str(rag_config),
        "generation": {
            "split": "development", "sample_limit": None, "output_directory": str(output),
            "run_id": "generation", "resume": False, "concurrency": 1,
        },
        "scoring": {
            "input_path": str(output / "generation.jsonl"), "output_directory": str(reports),
            "run_id": "scoring", "resume": False,
            "judge_model_env": "TEST_JUDGE", "embedding_model_env": "TEST_EMBEDDING",
            "metrics": ["faithfulness", "context_recall"],
            "sample_concurrency": 2, "metric_concurrency": 2, "max_concurrent_metric_tasks": 2,
        },
    }
    write_yaml(config_path, config)
    for key, value in {
        "EMBEDDING_MODEL": "embedding-model", "GENERATION_MODEL": "generation-model",
        "TEST_JUDGE": "judge-model", "TEST_EMBEDDING": "embedding-model",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(generation, "load_dotenv", lambda *_args: None)
    monkeypatch.setattr(scoring, "load_dotenv", lambda *_args: None)
    index_data = {
        "schema_version": 1, "collection_name": "collection", "collection_id": "test-collection",
        "source_documents": [{"name": "doc.pdf", "sha256": "a" * 64}],
        "embedding_model": "embedding-model", "embedding_dimensions": 3,
        "chunking": {"chunk_size": 100, "chunk_overlap": 10, "encoding": "cl100k_base"},
        "distance_metric": "cosine", "indexed_chunk_count": 1, "indexed_content_sha256": "b" * 64,
        "created_at": "2026-01-01T00:00:00Z", "ingestion_run_id": "ingest",
    }
    index_data["index_fingerprint"] = _index_identity(index_data)
    fake_index = IndexManifest.model_validate(index_data)
    fake_sources = {
        chunk_id: {"document": "doc.pdf", "page_number": 1}
        for chunk_id in ("1", "one", "two")
    }
    monkeypatch.setattr(generation, "validate_index", lambda *_args: (fake_index, fake_sources))
    monkeypatch.setattr("utils.index_manifest.validate_index", lambda *_args: (fake_index, fake_sources))

    state = SimpleNamespace(
        config=config, config_path=config_path, golden=golden, prompt=prompt,
        rag_config=rag_config, output=output / "generation.jsonl",
        results=reports / "scoring.jsonl", summary=reports / "scoring_summary.json",
        generated=[], scored=[], fail_generation=set(), fail_scoring=set(),
        rag_closed=0, clients=[],
    )

    class FakeRag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            state.generated.append(question)
            if question in state.fail_generation:
                raise RuntimeError("synthetic generation failure")
            return SimpleNamespace(
                response="synthetic", retrieved_contexts=["context"], retrieved_chunk_ids=["1"]
            )

    class FakeClient:
        closed = False

        async def close(self):
            self.closed = True

    async def build_judge(_settings):
        client = FakeClient()
        state.clients.append(client)
        return object(), object(), client

    class FakeEvaluator:
        def __init__(self, metrics, config):
            pass

        async def evaluate_sample(self, sample):
            state.scored.append(sample.test_id)
            if sample.test_id in state.fail_scoring:
                raise RuntimeError("synthetic scoring failure")
            value = float(sample.test_id[-1])
            return {"faithfulness": value, "context_recall": value / 2}

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: FakeRag())
    monkeypatch.setattr(scoring, "build_judge", build_judge)
    monkeypatch.setattr(scoring, "build_metrics", lambda *_args: {})
    monkeypatch.setattr(scoring, "Evaluator", FakeEvaluator)
    return state


def set_config(state, section, **changes):
    state.config[section].update(changes)
    write_yaml(state.config_path, state.config)


def generate(state):
    generation.generate_evaluation_dataset(str(state.config_path))


def evaluate(state):
    asyncio.run(scoring.run_evaluation(str(state.config_path)))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_checkpoint_unlocked(path):
    script = (
        "import json; from pathlib import Path; from utils.checkpoint import RunCheckpoint; "
        "p=Path(" + repr(str(path)) + "); "
        "m=json.loads(p.with_name(p.stem + '.manifest.json').read_text(encoding='utf-8')); "
        "c=RunCheckpoint(p, m, True); c.__enter__(); c.__exit__(None, None, None)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr


def test_generation_partial_resume_and_completed_noop(setup_run):
    state = setup_run
    state.fail_generation.add("question 2")
    with pytest.raises(RuntimeError):
        generate(state)
    assert state.generated == ["question 1", "question 2"]
    assert len(records(state.output)) == 1
    assert state.rag_closed == 1
    set_config(state, "generation", resume=True)
    state.fail_generation.clear()
    generate(state)
    assert state.generated == ["question 1", "question 2", "question 2", "question 3"]
    assert len(records(state.output)) == 3
    generate(state)
    assert len(state.generated) == 4
    assert state.rag_closed == 2
    assert state.output.with_name("generation.manifest.json").exists()


def test_scoring_partial_resume_aggregates_and_completed_noop(setup_run):
    state = setup_run
    generate(state)
    state.fail_scoring.add("sample-2")
    with pytest.raises(RuntimeError):
        evaluate(state)
    assert all(client.closed for client in state.clients)
    summary = json.loads(state.summary.read_text(encoding="utf-8"))
    assert (summary["evaluated_samples"], summary["failed_samples"]) == (2, 1)
    set_config(state, "scoring", resume=True, sample_concurrency=1)
    state.fail_scoring.clear()
    evaluate(state)
    assert state.scored.count("sample-1") == 1
    assert state.scored.count("sample-2") == 2
    assert state.scored.count("sample-3") == 1
    summary = json.loads(state.summary.read_text(encoding="utf-8"))
    assert (summary["evaluated_samples"], summary["failed_samples"]) == (3, 0)
    assert summary["aggregate_scores"] == {"faithfulness": 2.0, "context_recall": 1.0}
    evaluate(state)
    assert len(state.clients) == 2
    assert len(state.scored) == 4
    assert all(client.closed for client in state.clients)


def test_scoring_resume_rejects_changed_judge_completion_budget(setup_run):
    state = setup_run
    generate(state)
    set_config(state, "scoring", judge_max_completion_tokens=4096)
    evaluate(state)

    manifest_path = state.results.with_name("scoring.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["judge_max_completion_tokens"] == 4096

    scored_before_resume = list(state.scored)
    set_config(
        state,
        "scoring",
        resume=True,
        judge_max_completion_tokens=2048,
    )
    with pytest.raises(ValueError, match="manifest is incompatible"):
        evaluate(state)
    assert state.scored == scored_before_resume


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
def test_resume_disabled_rejects_existing_run(setup_run, pipeline):
    state = setup_run
    generate(state)
    if pipeline == "scoring":
        evaluate(state)
    with pytest.raises(FileExistsError, match="resume is disabled"):
        generate(state) if pipeline == "generation" else evaluate(state)


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
@pytest.mark.parametrize("change", ["input", "model"])
def test_manifest_rejects_input_or_model_change(setup_run, monkeypatch, pipeline, change):
    state = setup_run
    generate(state)
    if pipeline == "scoring":
        evaluate(state)
    set_config(state, pipeline, resume=True)
    if change == "input":
        path = state.golden if pipeline == "generation" else state.output
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    else:
        monkeypatch.setenv("GENERATION_MODEL" if pipeline == "generation" else "TEST_JUDGE", "changed-model")
    with pytest.raises(ValueError, match="manifest is incompatible|provenance does not match"):
        generate(state) if pipeline == "generation" else evaluate(state)


@pytest.mark.parametrize("change", ["rag", "prompt"])
def test_generation_manifest_rejects_rag_or_prompt_changes(setup_run, change):
    state = setup_run
    generate(state)
    set_config(state, "generation", resume=True)
    if change == "prompt":
        state.prompt.write_text("changed prompt", encoding="utf-8")
    else:
        rag = yaml.safe_load(state.rag_config.read_text(encoding="utf-8"))
        rag["retrieval"]["top_k"] += 1
        write_yaml(state.rag_config, rag)
    with pytest.raises(ValueError, match="manifest is incompatible"):
        generate(state)


def test_scoring_manifest_rejects_metric_change(setup_run):
    state = setup_run
    generate(state)
    evaluate(state)
    set_config(state, "scoring", resume=True, metrics=["faithfulness"])
    with pytest.raises(ValueError, match="manifest is incompatible"):
        evaluate(state)


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
@pytest.mark.parametrize("corruption", ["duplicate", "unexpected", "malformed", "bad-record"])
def test_checkpoint_rejects_corruption(setup_run, pipeline, corruption):
    state = setup_run
    generate(state)
    path = state.output
    if pipeline == "scoring":
        evaluate(state)
        path = state.results
    set_config(state, pipeline, resume=True)
    original = path.read_text(encoding="utf-8")
    first = json.loads(original.splitlines()[0])
    if corruption == "duplicate":
        path.write_text(original + json.dumps(first) + "\n", encoding="utf-8")
    elif corruption == "unexpected":
        first["test_id"] = "unexpected"
        path.write_text(original + json.dumps(first) + "\n", encoding="utf-8")
    elif corruption == "malformed":
        path.write_text(original + "{bad}\n", encoding="utf-8")
    else:
        first["test_id"] = 42
        path.write_text(original + json.dumps(first) + "\n", encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        generate(state) if pipeline == "generation" else evaluate(state)
    assert path.read_bytes() == before


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
@pytest.mark.parametrize("problem", ["missing", "incompatible"])
def test_missing_or_incompatible_manifest_rejected(setup_run, pipeline, problem):
    state = setup_run
    generate(state)
    path = state.output
    if pipeline == "scoring":
        evaluate(state)
        path = state.results
    set_config(state, pipeline, resume=True)
    manifest = path.with_name(path.stem + ".manifest.json")
    if problem == "missing":
        manifest.unlink()
    else:
        manifest.write_text('{"schema_version": 999}', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        generate(state) if pipeline == "generation" else evaluate(state)


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
def test_incomplete_tail_is_preserved_and_resume_succeeds(setup_run, pipeline):
    state = setup_run
    generate(state)
    path = state.output
    if pipeline == "scoring":
        evaluate(state)
        path = state.results
    set_config(state, pipeline, resume=True)
    with path.open("ab") as file:
        file.write(b'{"test_id": "unfinished')
    generate(state) if pipeline == "generation" else evaluate(state)
    saved = list(path.parent.glob(path.name + ".partial-*"))
    assert len(saved) == 1
    assert saved[0].read_bytes() == b'{"test_id": "unfinished'
    assert len(records(path)) == 3


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
@pytest.mark.parametrize("tail", [
    b"{not-json}",
    b'{"value": "\\u00x',
    b'{"value": "\\u00"',
    b'{"value": tru ',
    b'{"value": 1e+ ',
    b'{"value" tru',
    b'{"value": 1tru',
    b'{"value": - ',
    b'{"value" ? "\xc3',
])
def test_malformed_final_record_without_newline_is_rejected(setup_run, pipeline, tail):
    state = setup_run
    generate(state)
    path = state.output
    if pipeline == "scoring":
        evaluate(state)
        path = state.results
    set_config(state, pipeline, resume=True)
    with path.open("ab") as file:
        file.write(tail)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="malformed"):
        generate(state) if pipeline == "generation" else evaluate(state)
    assert path.read_bytes() == before
    assert not list(path.parent.glob(path.name + ".partial-*"))
    assert_checkpoint_unlocked(path)


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
def test_partial_unicode_escape_recovery_preserves_completed_samples(setup_run, pipeline):
    state = setup_run
    if pipeline == "generation":
        state.fail_generation.add("question 2")
        with pytest.raises(RuntimeError):
            generate(state)
        state.fail_generation.clear()
        path = state.output
    else:
        generate(state)
        state.fail_scoring.add("sample-2")
        with pytest.raises(RuntimeError):
            evaluate(state)
        state.fail_scoring.clear()
        path = state.results

    before = path.read_bytes()
    attempts = list(state.generated if pipeline == "generation" else state.scored)
    serialized = json.dumps({"test_id": "sample-2", "value": "\x00"}).encode("utf-8")
    tail = serialized[:serialized.index(b"\\u0000") + 4]
    with path.open("ab") as file:
        file.write(tail)

    set_config(state, pipeline, resume=True)
    generate(state) if pipeline == "generation" else evaluate(state)

    assert path.read_bytes().startswith(before)
    saved = list(path.parent.glob(path.name + ".partial-*"))
    assert len(saved) == 1
    assert saved[0].read_bytes() == tail
    successful = [record["test_id"] for record in records(path)
                  if record.get("status", "completed") == "completed"]
    assert sorted(successful) == ["sample-1", "sample-2", "sample-3"]
    new_attempts = (state.generated if pipeline == "generation" else state.scored)[len(attempts):]
    assert new_attempts == (["question 2", "question 3"] if pipeline == "generation"
                            else ["sample-2"])
    assert_checkpoint_unlocked(path)


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
def test_incomplete_unicode_escape_before_final_record_is_rejected(setup_run, pipeline):
    state = setup_run
    generate(state)
    path = state.output
    if pipeline == "scoring":
        evaluate(state)
        path = state.results
    set_config(state, pipeline, resume=True)
    with path.open("ab") as file:
        file.write(b'{"value": "\\u00\n{}\n')
    before = path.read_bytes()
    with pytest.raises(ValueError, match="malformed"):
        generate(state) if pipeline == "generation" else evaluate(state)
    assert path.read_bytes() == before
    assert not list(path.parent.glob(path.name + ".partial-*"))
    assert_checkpoint_unlocked(path)


def test_concurrent_process_cannot_acquire_run_lock(tmp_path):
    path = tmp_path / "run.jsonl"
    manifest = {"schema_version": 1, "run_id": "run"}
    script = (
        "from pathlib import Path; from utils.checkpoint import RunCheckpoint; "
        "p=Path(" + repr(str(path)) + "); "
        "c=RunCheckpoint(p, {'schema_version': 1, 'run_id': 'run'}, True); "
        "c.__enter__()"
    )
    with RunCheckpoint(path, manifest, False):
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=15
        )
    assert result.returncode != 0
    assert "locked by another execution" in result.stderr


def test_scoring_client_closed_when_metric_initialization_fails(setup_run, monkeypatch):
    state = setup_run
    generate(state)

    def fail(*_args):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(scoring, "build_metrics", fail)
    with pytest.raises(RuntimeError):
        evaluate(state)
    assert state.clients[0].closed


def test_scoring_retries_all_metrics_after_one_metric_failure(setup_run, monkeypatch):
    from evaluation.evaluator import Evaluator

    state = setup_run
    generate(state)
    calls = []
    fail = {"enabled": True}

    class Metric:
        def __init__(self, name):
            self.name = name

        async def ascore(self, **kwargs):
            question = kwargs["user_input"]
            calls.append((question, self.name))
            if fail["enabled"] and question == "question 2" and self.name == "faithfulness":
                raise ValueError("synthetic failure")
            return SimpleNamespace(value=1.0)

    monkeypatch.setattr(scoring, "Evaluator", Evaluator)
    monkeypatch.setattr(scoring, "build_metrics", lambda *_args: {
        name: Metric(name) for name in state.config["scoring"]["metrics"]
    })
    with pytest.raises(RuntimeError):
        evaluate(state)
    failures = [record for record in records(state.results) if record["status"] == "failed"]
    assert len(failures) == 1
    assert failures[0]["scores"] == {}
    fail["enabled"] = False
    set_config(state, "scoring", resume=True)
    evaluate(state)
    assert calls.count(("question 2", "faithfulness")) == 2
    assert calls.count(("question 2", "context_recall")) == 2
    assert calls.count(("question 1", "faithfulness")) == 1
    assert calls.count(("question 3", "faithfulness")) == 1


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
def test_incomplete_tail_repaired_before_retrying_pending_samples(setup_run, pipeline):
    state = setup_run
    if pipeline == "generation":
        state.fail_generation.add("question 2")
        with pytest.raises(RuntimeError):
            generate(state)
        state.fail_generation.clear()
        path = state.output
    else:
        generate(state)
        state.fail_scoring.add("sample-2")
        with pytest.raises(RuntimeError):
            evaluate(state)
        state.fail_scoring.clear()
        path = state.results
    with path.open("ab") as file:
        file.write(b'{"unfinished": ')
    set_config(state, pipeline, resume=True)
    generate(state) if pipeline == "generation" else evaluate(state)
    assert len([record for record in records(path) if record.get("status", "completed") == "completed"]) == 3
    assert len(list(path.parent.glob(path.name + ".partial-*"))) == 1


def test_summary_without_checkpoint_is_rejected(setup_run):
    state = setup_run
    generate(state)
    evaluate(state)
    state.results.unlink()
    before = state.summary.read_bytes()
    set_config(state, "scoring", resume=True)
    with pytest.raises(ValueError, match="summary exists without"):
        evaluate(state)
    assert state.summary.read_bytes() == before


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
def test_complete_final_record_without_newline_is_preserved(setup_run, pipeline):
    state = setup_run
    generate(state)
    path = state.output
    if pipeline == "scoring":
        evaluate(state)
        path = state.results
    original = path.read_bytes()
    path.write_bytes(original[:-1])
    set_config(state, pipeline, resume=True)
    generate(state) if pipeline == "generation" else evaluate(state)
    assert path.read_bytes() == original
    assert not list(path.parent.glob(path.name + ".partial-*"))


@pytest.mark.parametrize("tail", [
    b'{"value": -', b'{"value": 1e+', b'{"value": "abc',
    b'{"value": "\\u', b'{"value": "\\u0', b'{"value": "\\u00',
    b'{"value": "\\u000', b'{"value": "\\u0000',
    b'{"value": "\\uAf', b'{"value": "\xc3',
])
def test_truncated_json_tokens_are_preserved(tmp_path, tail):
    path = tmp_path / "run.jsonl"
    manifest = {"schema_version": 1}
    with RunCheckpoint(path, manifest, False):
        pass
    path.write_bytes(tail)
    with RunCheckpoint(path, manifest, True) as checkpoint:
        assert checkpoint.read_records() == []
        checkpoint.prepare_append()
    assert path.read_bytes() == b""
    assert next(tmp_path.glob("run.jsonl.partial-*")).read_bytes() == tail


def test_every_prefix_of_serialized_record_is_recoverable(tmp_path):
    path = tmp_path / "run.jsonl"
    manifest = {"schema_version": 1}
    complete = {"test_id": "previous"}
    record = {
        "text": "\u00e9\U0001d11e\x00\t\\",
        "values": [True, False, None, -1.23e-6, {"nested": "value"}],
    }
    with RunCheckpoint(path, manifest, False) as checkpoint:
        checkpoint.append(complete)
    original = path.read_bytes()
    encoded = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    for offset in range(1, len(encoded) - 1):
        path.write_bytes(original + encoded[:offset])
        with RunCheckpoint(path, manifest, True) as checkpoint:
            assert checkpoint.read_records() == [complete], offset
    assert_checkpoint_unlocked(path)


def test_manifests_do_not_include_key_prompt_or_sample_content(setup_run, monkeypatch):
    state = setup_run
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret-value")
    generate(state)
    evaluate(state)
    for path in (state.output, state.results):
        manifest = path.with_name(path.stem + ".manifest.json").read_text(encoding="utf-8")
        assert "synthetic-secret-value" not in manifest
        assert "synthetic prompt" not in manifest
        assert "question 1" not in manifest


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
def test_changed_checkpoint_sample_data_is_rejected(setup_run, pipeline):
    state = setup_run
    generate(state)
    path = state.output
    if pipeline == "scoring":
        evaluate(state)
        path = state.results
    existing = records(path)
    existing[0]["category"] = "changed"
    write_jsonl(path, existing)
    set_config(state, pipeline, resume=True)
    with pytest.raises(ValueError, match="does not match"):
        generate(state) if pipeline == "generation" else evaluate(state)


def test_atomic_summary_failure_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    atomic_json(path, {"status": "old"})
    before = path.read_bytes()

    def fail_replace(*_args):
        raise OSError("synthetic filesystem failure")

    monkeypatch.setattr("utils.checkpoint.os.replace", fail_replace)
    with pytest.raises(OSError):
        atomic_json(path, {"status": "new"})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_generation_concurrency_one_stays_on_coordinator_thread(setup_run, monkeypatch):
    state = setup_run
    thread_ids = []
    coordinator = threading.get_ident()

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, _question):
            thread_ids.append(threading.get_ident())
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    generate(state)
    assert thread_ids == [coordinator] * 3
    assert [item["test_id"] for item in records(state.output)] == [
        "sample-1", "sample-2", "sample-3"
    ]


def test_bounded_overlapping_generation_persists_and_restores_order(setup_run, monkeypatch):
    state = setup_run
    set_config(state, "generation", concurrency=2)
    barrier = threading.Barrier(3)
    first_release = threading.Event()
    second_release = threading.Event()
    second_saved = threading.Event()
    third_started = threading.Event()
    state_lock = threading.Lock()
    active = 0
    max_active = 0
    submitted = []
    writer_threads = []
    coordinator = []
    errors = []

    class Executor(ThreadPoolExecutor):
        def submit(self, fn, sample):
            submitted.append(sample.test_id)
            return super().submit(fn, sample)

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            with state_lock:
                assert active == 0
                state.rag_closed += 1

        def answer(self, question):
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                if question != "question 3":
                    barrier.wait(timeout=10)
                    gate = first_release if question == "question 1" else second_release
                    assert gate.wait(10)
                else:
                    third_started.set()
                return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])
            finally:
                with state_lock:
                    active -= 1

    original_append = RunCheckpoint.append

    def append(checkpoint, record):
        writer_threads.append(threading.get_ident())
        original_append(checkpoint, record)
        if record["test_id"] == "sample-2":
            second_saved.set()

    def run():
        coordinator.append(threading.get_ident())
        try:
            generate(state)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(generation, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    monkeypatch.setattr(RunCheckpoint, "append", append)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        barrier.wait(timeout=10)
        assert submitted == ["sample-1", "sample-2"]
        assert active == max_active == 2
        second_release.set()
        assert second_saved.wait(10)
        assert records(state.output)[0]["test_id"] == "sample-2"
        assert third_started.wait(10)
        assert state.rag_closed == 0
    finally:
        first_release.set()
        second_release.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert not errors
    assert max_active == 2
    assert submitted == ["sample-1", "sample-2", "sample-3"]
    assert writer_threads == [coordinator[0]] * 3
    assert [item["test_id"] for item in records(state.output)] == [
        "sample-1", "sample-2", "sample-3"
    ]
    assert state.rag_closed == 1
    evaluate(state)
    assert state.scored == ["sample-1", "sample-2", "sample-3"]


def test_concurrent_failure_drains_success_and_resumes_with_new_concurrency(setup_run, monkeypatch):
    state = setup_run
    set_config(state, "generation", concurrency=2)
    barrier = threading.Barrier(3)
    release_first = threading.Event()
    failure_observed = threading.Event()
    attempts = []
    errors = []

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            attempts.append(question)
            if not state.config["generation"]["resume"]:
                barrier.wait(timeout=10)
                if question == "question 2":
                    raise ValueError("synthetic failure")
                assert release_first.wait(10)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    def run():
        try:
            generate(state)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    monkeypatch.setattr(generation.logger, "error", lambda *_args, **_kwargs: failure_observed.set())
    thread = threading.Thread(target=run)
    thread.start()
    try:
        barrier.wait(timeout=10)
        assert failure_observed.wait(10)
        assert state.rag_closed == 0
        assert "question 3" not in attempts
    finally:
        release_first.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ValueError)
    assert [item["test_id"] for item in records(state.output)] == ["sample-1"]
    assert state.rag_closed == 1

    set_config(state, "generation", concurrency=1, resume=True)
    generate(state)
    assert attempts.count("question 1") == 1
    assert attempts.count("question 2") == 2
    assert attempts.count("question 3") == 1
    assert [item["test_id"] for item in records(state.output)] == [
        "sample-1", "sample-2", "sample-3"
    ]
    assert state.rag_closed == 2


def test_shared_real_pipeline_and_limiter_with_mocked_openai(setup_run, monkeypatch):
    import chromadb
    import httpx

    from rag.embedding import EmbeddingService
    from rag.generator import ResponseGenerator
    from rag.rag_pipeline import RAGPipeline
    from rag.retriever import Retriever
    from rag.vector_store import VectorStore
    from utils.openai_client_factory import OpenAIClientFactory

    state = setup_run
    set_config(state, "generation", concurrency=2, sample_limit=2)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("GENERATION_MODEL", "gpt-4o")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    chroma = chromadb.EphemeralClient()
    collection = chroma.create_collection(name="synthetic_concurrency", embedding_function=None)
    collection.add(
        ids=["one", "two"], embeddings=[[1.0, 0.0], [0.0, 1.0]],
        documents=["synthetic one", "synthetic two"],
    )
    store = VectorStore.__new__(VectorStore)
    store.collection = collection
    factory = OpenAIClientFactory()
    client = factory.create_sync_client()
    client._client._transport.close()
    for transport in client._client._mounts.values():
        if transport is not None:
            transport.close()
    client._client._mounts.clear()
    barrier = threading.Barrier(2)
    calls = []
    call_lock = threading.Lock()
    original_acquire = factory.rate_limiter.acquire

    def acquire(model, tokens):
        with call_lock:
            calls.append((threading.get_ident(), model))
        return original_acquire(model, tokens)

    def respond(request):
        if request.url.path.endswith("/embeddings"):
            barrier.wait(timeout=10)
            return httpx.Response(200, json={
                "object": "list", "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            })
        return httpx.Response(200, json={
            "id": "synthetic", "object": "response", "created_at": 0,
            "status": "completed", "model": "gpt-4o",
            "output": [{"id": "msg", "type": "message", "role": "assistant",
                        "status": "completed", "content": [
                            {"type": "output_text", "text": "synthetic answer", "annotations": []}
                        ]}],
        })

    client._client._transport = httpx.MockTransport(respond)
    embedding = EmbeddingService(client, "text-embedding-3-small", 10)
    rag = RAGPipeline(
        Retriever(embedding, store, 2),
        ResponseGenerator(client, "gpt-4o", 50, "synthetic prompt"), client,
    )
    monkeypatch.setattr(factory.rate_limiter, "acquire", acquire)
    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: rag)
    try:
        generate(state)
    finally:
        rag.close()
    assert client.is_closed()
    assert len({thread for thread, _model in calls}) == 2
    assert sorted(model for _thread, model in calls) == [
        "gpt-4o", "gpt-4o", "text-embedding-3-small", "text-embedding-3-small"
    ]
    assert [record["test_id"] for record in records(state.output)] == ["sample-1", "sample-2"]


def test_queued_work_does_not_start_after_failure(setup_run, monkeypatch):
    state = setup_run
    set_config(state, "generation", concurrency=2)
    queued = threading.Event()
    release = threading.Event()
    attempted = []
    errors = []

    class Executor(ThreadPoolExecutor):
        def __init__(self, max_workers):
            super().__init__(max_workers=1)

        def submit(self, fn, sample):
            future = super().submit(fn, sample)
            if sample.test_id == "sample-2":
                queued.set()
            return future

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            attempted.append(question)
            assert release.wait(10)
            raise ValueError("synthetic failure")

    def run():
        try:
            generate(state)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(generation, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert queued.wait(10)
    finally:
        release.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ValueError)
    assert attempted == ["question 1"]
    assert state.rag_closed == 1


def test_checkpoint_ordering_failure_preserves_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.jsonl"
    path.write_text('{"test_id": "two"}\n{"test_id": "one"}\n', encoding="utf-8")
    before = path.read_bytes()

    def fail_replace(*_args):
        raise OSError("synthetic filesystem failure")

    monkeypatch.setattr(generation.os, "replace", fail_replace)
    with pytest.raises(OSError):
        generation._order_checkpoint(
            path, {"two": {"test_id": "two"}, "one": {"test_id": "one"}}, ["one", "two"]
        )
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_checkpoint_write_failure_does_not_discard_written_records(setup_run, monkeypatch):
    state = setup_run
    set_config(state, "generation", concurrency=2)
    release_first = threading.Event()
    first_saved = threading.Event()
    failed_write = threading.Event()
    errors = []
    original_append = RunCheckpoint.append

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            if question == "question 1":
                assert release_first.wait(10)
            if question == "question 3":
                assert first_saved.wait(10)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    def append(checkpoint, record):
        original_append(checkpoint, record)
        if record["test_id"] == "sample-2":
            release_first.set()
        elif record["test_id"] == "sample-1":
            first_saved.set()
        elif record["test_id"] == "sample-3":
            failed_write.set()
            raise OSError("synthetic filesystem failure")

    def run():
        try:
            generate(state)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    monkeypatch.setattr(RunCheckpoint, "append", append)
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert failed_write.wait(10)
    finally:
        release_first.set()
        first_saved.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], OSError)
    assert [record["test_id"] for record in records(state.output)] == [
        "sample-2", "sample-1", "sample-3"
    ]
    assert state.rag_closed == 1


def test_sequential_generation_shutdown_checkpoints_and_resumes(setup_run, monkeypatch):
    state = setup_run
    shutdown = ShutdownCoordinator()
    attempts = []

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            attempts.append(question)
            if question == "question 1":
                shutdown.request(signal.SIGINT)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    with pytest.raises(ShutdownInterrupted) as interruption:
        generation.generate_evaluation_dataset(str(state.config_path), shutdown=shutdown)
    assert interruption.value.exit_code == 130
    assert attempts == ["question 1"]
    assert [item["test_id"] for item in records(state.output)] == ["sample-1"]
    assert state.rag_closed == 1
    set_config(state, "generation", resume=True)
    generate(state)
    assert attempts == ["question 1", "question 2", "question 3"]
    assert len(records(state.output)) == 3
    assert state.rag_closed == 2


def test_concurrent_generation_shutdown_drains_and_resumes(setup_run, monkeypatch):
    state = setup_run
    set_config(state, "generation", concurrency=2)
    shutdown = ShutdownCoordinator()
    barrier = threading.Barrier(3)
    release = threading.Event()
    attempts = []
    errors = []

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            attempts.append(question)
            if not state.config["generation"]["resume"]:
                barrier.wait(timeout=10)
                assert release.wait(10)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    def run():
        try:
            generation.generate_evaluation_dataset(str(state.config_path), shutdown=shutdown)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    thread = threading.Thread(target=run)
    thread.start()
    try:
        barrier.wait(timeout=10)
        shutdown.request(signal.SIGTERM)
        assert state.rag_closed == 0
    finally:
        release.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ShutdownInterrupted)
    assert errors[0].exit_code == 143
    assert set(attempts) == {"question 1", "question 2"}
    assert [item["test_id"] for item in records(state.output)] == ["sample-1", "sample-2"]
    assert state.rag_closed == 1
    assert_checkpoint_unlocked(state.output)
    set_config(state, "generation", resume=True, concurrency=1)
    generate(state)
    assert attempts.count("question 1") == attempts.count("question 2") == 1
    assert attempts.count("question 3") == 1
    assert len(records(state.output)) == 3


def test_generation_shutdown_cancels_queued_work(setup_run, monkeypatch):
    state = setup_run
    set_config(state, "generation", concurrency=2)
    shutdown = ShutdownCoordinator()
    queued = threading.Event()
    cancelled = threading.Event()
    release = threading.Event()
    attempts = []
    errors = []

    class Executor(ThreadPoolExecutor):
        def __init__(self, max_workers):
            super().__init__(max_workers=1)

        def submit(self, fn, sample):
            future = super().submit(fn, sample)
            if sample.test_id == "sample-2":
                future.add_done_callback(lambda result: cancelled.set() if result.cancelled() else None)
                queued.set()
            return future

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            attempts.append(question)
            assert release.wait(10)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    def run():
        try:
            generation.generate_evaluation_dataset(str(state.config_path), shutdown=shutdown)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(generation, "ThreadPoolExecutor", Executor)
    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert queued.wait(10)
        shutdown.request(signal.SIGINT)
        assert cancelled.wait(10)
        assert state.rag_closed == 0
    finally:
        release.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ShutdownInterrupted)
    assert attempts == ["question 1"]
    assert [record["test_id"] for record in records(state.output)] == ["sample-1"]
    assert state.rag_closed == 1


def test_scoring_shutdown_drains_active_samples_and_resumes(setup_run, monkeypatch):
    state = setup_run
    generate(state)
    set_config(state, "scoring", shutdown_grace_seconds=30)
    shutdown = ShutdownCoordinator()

    async def verify():
        started = asyncio.Event()
        release = asyncio.Event()
        attempts = []

        class Evaluator:
            def __init__(self, metrics, config):
                pass

            async def evaluate_sample(self, sample):
                attempts.append(sample.test_id)
                if len(attempts) == 2:
                    started.set()
                await release.wait()
                return {"faithfulness": 1.0, "context_recall": 0.5}

        monkeypatch.setattr(scoring, "Evaluator", Evaluator)
        task = asyncio.create_task(scoring.run_evaluation(str(state.config_path), shutdown=shutdown))
        await asyncio.wait_for(started.wait(), 10)
        shutdown.request(signal.SIGTERM)
        release.set()
        with pytest.raises(ShutdownInterrupted) as interruption:
            await asyncio.wait_for(task, 10)
        assert interruption.value.exit_code == 143
        assert set(attempts) == {"sample-1", "sample-2"}
        assert all(client.closed for client in state.clients)
        assert_checkpoint_unlocked(state.results)
        summary = json.loads(state.summary.read_text(encoding="utf-8"))
        assert summary["status"] == "interrupted"
        assert (summary["evaluated_samples"], summary["failed_samples"]) == (2, 0)
        assert len(records(state.results)) == 2
        set_config(state, "scoring", resume=True, shutdown_grace_seconds=0)
        await scoring.run_evaluation(str(state.config_path))
        assert attempts.count("sample-1") == attempts.count("sample-2") == 1
        assert attempts.count("sample-3") == 1
        summary = json.loads(state.summary.read_text(encoding="utf-8"))
        assert summary["status"] == "completed"
        assert summary["evaluated_samples"] == 3

    asyncio.run(verify())


def test_scoring_grace_expiry_cancels_and_resumes(setup_run, monkeypatch):
    state = setup_run
    generate(state)
    set_config(state, "scoring", shutdown_grace_seconds=0)
    shutdown = ShutdownCoordinator()

    async def verify():
        started = asyncio.Event()
        cancelled = []
        attempts = []
        should_block = [True]

        class Evaluator:
            def __init__(self, metrics, config):
                pass

            async def evaluate_sample(self, sample):
                attempts.append(sample.test_id)
                if should_block[0]:
                    if len(attempts) == 2:
                        started.set()
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        cancelled.append(sample.test_id)
                        raise
                return {"faithfulness": 1.0, "context_recall": 0.5}

        monkeypatch.setattr(scoring, "Evaluator", Evaluator)
        task = asyncio.create_task(scoring.run_evaluation(str(state.config_path), shutdown=shutdown))
        await asyncio.wait_for(started.wait(), 10)
        shutdown.request(signal.SIGINT)
        with pytest.raises(ShutdownInterrupted):
            await asyncio.wait_for(task, 10)
        assert set(cancelled) == {"sample-1", "sample-2"}
        assert attempts == ["sample-1", "sample-2"]
        assert state.results.read_text(encoding="utf-8") == ""
        summary = json.loads(state.summary.read_text(encoding="utf-8"))
        assert summary["status"] == "interrupted"
        assert (summary["evaluated_samples"], summary["failed_samples"]) == (0, 0)
        telemetry_path = state.results.with_name("scoring.telemetry.summary.json")
        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
        assert telemetry["status"] == "interrupted"
        assert all(telemetry["samples"][sample]["executions"][0]["status"] == "cancelled"
                   for sample in ("sample-1", "sample-2"))
        assert all(client.closed for client in state.clients)
        should_block[0] = False
        set_config(state, "scoring", resume=True, shutdown_grace_seconds=10)
        await scoring.run_evaluation(str(state.config_path))
        assert len(records(state.results)) == 3
        assert json.loads(state.summary.read_text(encoding="utf-8"))["status"] == "completed"
        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
        assert telemetry["status"] == "completed"
        assert [event["status"] for event in telemetry["samples"]["sample-1"]["executions"]] == [
            "cancelled", "completed",
        ]

    asyncio.run(verify())


def test_generation_worker_context_and_resume_telemetry(setup_run, monkeypatch):
    import httpx
    from utils.openai_client_factory import OpenAIClientFactory

    state = setup_run
    set_config(state, "generation", concurrency=2)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-key")
    factory = OpenAIClientFactory()
    barrier = threading.Barrier(2)
    clients = []

    class Rag:
        def __enter__(self):
            self.client = factory.create_sync_client()
            self.client._client._transport.close()
            for transport in self.client._client._mounts.values():
                if transport is not None:
                    transport.close()
            self.client._client._mounts.clear()
            self.client._client._transport = httpx.MockTransport(lambda request: httpx.Response(
                200, json={"object": "list", "model": "text-embedding-3-small",
                           "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
                           "usage": {"prompt_tokens": 2, "total_tokens": 2}},
            ))
            clients.append(self.client)
            return self

        def __exit__(self, *_args):
            self.client.close()

        def answer(self, question):
            if question != "question 3":
                barrier.wait(timeout=10)
            self.client.embeddings.create(model="text-embedding-3-small", input=question)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    generate(state)
    path = state.output.with_name("generation.telemetry.summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert set(summary["samples"]) == {"sample-1", "sample-2", "sample-3"}
    assert all(value["totals"]["embedding_calls"] == 1 for value in summary["samples"].values())
    assert summary["totals"]["input_tokens"] == 6
    assert clients[0].is_closed()
    set_config(state, "generation", resume=True, concurrency=1)
    generate(state)
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["totals"]["embedding_calls"] == 3
    assert len(clients) == 1
    assert_checkpoint_unlocked(state.output.with_name("generation.telemetry.jsonl"))


def test_scoring_preserves_generation_provenance_without_index(setup_run, monkeypatch):
    state = setup_run
    generate(state)
    sidecar = state.output.with_name("generation.provenance.json")
    provenance = json.loads(sidecar.read_text(encoding="utf-8"))
    assert provenance["retrieved_chunks"]["1"] == {"document": "doc.pdf", "page_number": 1}
    monkeypatch.setattr("utils.index_manifest.validate_index",
                        lambda *_args: (_ for _ in ()).throw(AssertionError("index accessed")))
    evaluate(state)
    summary = json.loads(state.summary.read_text(encoding="utf-8"))
    assert summary["dataset_provenance"] == provenance
    scoring_manifest = json.loads(state.results.with_name("scoring.manifest.json").read_text(encoding="utf-8"))
    assert scoring_manifest["dataset_provenance"]["index_fingerprint"] == provenance["index"]["index_fingerprint"]


def test_scoring_legacy_dataset_marks_provenance_unknown(setup_run):
    state = setup_run
    generate(state)
    state.output.with_name("generation.provenance.json").unlink()
    evaluate(state)
    assert json.loads(state.summary.read_text(encoding="utf-8"))["dataset_provenance"] is None


def test_scoring_rejects_mismatched_dataset_provenance(setup_run):
    state = setup_run
    generate(state)
    path = state.output.with_name("generation.provenance.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["dataset_sha256"] = "0" * 64
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        evaluate(state)


def test_generation_resume_rejects_changed_index_fingerprint(setup_run, monkeypatch):
    state = setup_run
    generate(state)
    set_config(state, "generation", resume=True)
    old_index, sources = generation.validate_index(None, None)
    changed = old_index.model_dump(mode="json")
    changed["indexed_content_sha256"] = "c" * 64
    changed["index_fingerprint"] = _index_identity(changed)
    monkeypatch.setattr(generation, "validate_index",
                        lambda *_args: (IndexManifest.model_validate(changed), sources))
    with pytest.raises(ValueError, match="manifest is incompatible"):
        generate(state)


def test_real_index_mutation_rejects_resume_but_not_scoring(setup_run, monkeypatch):
    from config.schemas import RAGConfig
    from rag.schemas import DocumentChunk
    from rag.vector_store import VectorStore
    from utils.config_loader import load_config, resolve_path
    from utils.index_manifest import create_index_manifest, fingerprint_documents

    state = setup_run
    config = load_config(state.rag_config, RAGConfig)
    (resolve_path(config.documents_dir) / "doc.pdf").write_bytes(b"synthetic pdf")
    chunks = [DocumentChunk(chunk_id="1", document="doc.pdf", page_number=1, text="context")]
    vectors = [[0.1, 0.2, 0.3]]
    store = VectorStore(config.vector_store, create_if_missing=True)
    store.upsert_chunks(chunks, vectors)
    index = create_index_manifest(
        config, store, fingerprint_documents(config), chunks, vectors, "embedding-model", "ingestion"
    )
    monkeypatch.setattr(generation, "validate_index", real_validate_index)
    generate(state)
    sidecar = json.loads(state.output.with_name("generation.provenance.json").read_text(encoding="utf-8"))
    assert sidecar["index"]["index_fingerprint"] == index.index_fingerprint
    store.collection.update(ids=["1"], embeddings=[[0.9, 0.2, 0.3]])
    set_config(state, "generation", resume=True)
    with pytest.raises(ValueError, match="Index contents"):
        generate(state)
    evaluate(state)
    summary = json.loads(state.summary.read_text(encoding="utf-8"))
    assert summary["dataset_provenance"]["index"]["index_fingerprint"] == index.index_fingerprint


def test_generation_rejects_missing_index_before_rag_execution(setup_run, monkeypatch):
    state = setup_run
    monkeypatch.setattr(generation, "validate_index", real_validate_index)
    with pytest.raises(ValueError, match="Index manifest is missing"):
        generate(state)
    assert state.generated == []
    assert not state.output.exists()


def test_generation_telemetry_failure_stops_admitting_work(setup_run, monkeypatch):
    from utils.execution_context import current_context
    from utils.telemetry import TelemetryError, TelemetryRun

    state = setup_run
    set_config(state, "generation", concurrency=2)
    barrier = threading.Barrier(2)
    release = threading.Event()
    started = []
    original_record = TelemetryRun.record

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, question):
            started.append(question)
            barrier.wait(timeout=10)
            if question == "question 2":
                assert release.wait(10)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    def fail_record(run, event, **fields):
        context = current_context.get()
        if event == "sample" and context.sample_id == "sample-1":
            run._failed = True
            release.set()
            raise TelemetryError("synthetic persistence failure")
        return original_record(run, event, **fields)

    monkeypatch.setattr(generation, "build_rag_pipeline", lambda _config: Rag())
    monkeypatch.setattr(TelemetryRun, "record", fail_record)
    with pytest.raises(TelemetryError):
        generate(state)
    assert set(started) == {"question 1", "question 2"}
    assert state.rag_closed == 1
    assert_checkpoint_unlocked(state.output)


def test_scoring_already_interrupted_creates_resumable_empty_checkpoint(setup_run):
    state = setup_run
    generate(state)
    shutdown = ShutdownCoordinator()
    shutdown.request(signal.SIGINT)
    with pytest.raises(ShutdownInterrupted):
        asyncio.run(scoring.run_evaluation(str(state.config_path), shutdown=shutdown))
    assert state.results.exists()
    assert not state.clients
    assert json.loads(state.summary.read_text(encoding="utf-8"))["status"] == "interrupted"
    set_config(state, "scoring", resume=True)
    evaluate(state)
    assert len(records(state.results)) == 3


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
@pytest.mark.parametrize("initial_status", ["failed", "interrupted"])
@pytest.mark.parametrize("retain_telemetry", [False, True])
def test_resume_failed_or_interrupted_without_successful_samples_tracks_history(
    setup_run, pipeline, initial_status, retain_telemetry
):
    state = setup_run
    set_config(state, "generation", sample_limit=1)
    if pipeline == "scoring":
        generate(state)

    if initial_status == "failed":
        if pipeline == "generation":
            state.fail_generation.add("question 1")
        else:
            state.fail_scoring.add("sample-1")
        with pytest.raises(RuntimeError):
            generate(state) if pipeline == "generation" else evaluate(state)
    else:
        shutdown = ShutdownCoordinator()
        shutdown.request(signal.SIGINT)
        with pytest.raises(ShutdownInterrupted):
            if pipeline == "generation":
                generation.generate_evaluation_dataset(str(state.config_path), shutdown=shutdown)
            else:
                asyncio.run(scoring.run_evaluation(str(state.config_path), shutdown=shutdown))

    output = state.output if pipeline == "generation" else state.results
    telemetry_path = output.with_name(output.stem + ".telemetry.jsonl")
    if not retain_telemetry:
        for path in (
            telemetry_path,
            telemetry_path.with_name(telemetry_path.stem + ".manifest.json"),
            telemetry_path.with_name(telemetry_path.stem + ".summary.json"),
        ):
            path.unlink()

    set_config(state, pipeline, resume=True)
    state.fail_generation.clear()
    state.fail_scoring.clear()
    generate(state) if pipeline == "generation" else evaluate(state)

    summary = json.loads(
        telemetry_path.with_name(telemetry_path.stem + ".summary.json").read_text(encoding="utf-8")
    )
    assert summary["history_complete"] is retain_telemetry
    assert summary["totals"]["usage_complete"] is retain_telemetry
    assert summary["totals"]["cost_complete"] is retain_telemetry
    assert summary["totals"]["cost_usd"] == ("0" if retain_telemetry else None)
    assert summary["executions"][summary["execution_id"]]["resumed"]


def test_scoring_resume_detects_missing_failed_sample_event(setup_run):
    state = setup_run
    set_config(state, "generation", sample_limit=1)
    generate(state)
    state.fail_scoring.add("sample-1")
    with pytest.raises(RuntimeError):
        evaluate(state)
    path = state.results.with_name("scoring.telemetry.jsonl")
    write_jsonl(path, [record for record in records(path) if record["event"] != "sample"])
    set_config(state, "scoring", resume=True)
    state.fail_scoring.clear()
    evaluate(state)
    summary = json.loads(path.with_name("scoring.telemetry.summary.json").read_text(
        encoding="utf-8"
    ))
    assert not summary["history_complete"]
    assert not summary["totals"]["cost_complete"]
    assert summary["totals"]["cost_usd"] is None


def test_scoring_signal_during_final_reporting_updates_summary(setup_run, monkeypatch):
    state = setup_run
    generate(state)
    shutdown = ShutdownCoordinator()
    original_info = scoring.logger.info

    def info(message, *args, **kwargs):
        if message.startswith("Newly completed:"):
            shutdown.request(signal.SIGINT)
        original_info(message, *args, **kwargs)

    monkeypatch.setattr(scoring.logger, "info", info)
    with pytest.raises(ShutdownInterrupted):
        asyncio.run(scoring.run_evaluation(str(state.config_path), shutdown=shutdown))
    summary = json.loads(state.summary.read_text(encoding="utf-8"))
    assert summary["status"] == "interrupted"
    assert summary["evaluated_samples"] == 3
    assert all(client.closed for client in state.clients)
    assert_checkpoint_unlocked(state.results)


def test_scoring_positive_grace_expiry_uses_deadline(setup_run, monkeypatch):
    state = setup_run
    generate(state)
    set_config(state, "scoring", shutdown_grace_seconds=5)
    shutdown = ShutdownCoordinator()
    original_time = scoring.time
    clock = [100.0]
    monkeypatch.setattr(
        scoring, "time",
        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=original_time.perf_counter),
    )

    async def verify():
        started = asyncio.Event()
        observed = asyncio.Event()
        cancelled = []
        attempts = []

        class Evaluator:
            def __init__(self, metrics, config):
                pass

            async def evaluate_sample(self, sample):
                attempts.append(sample.test_id)
                if len(attempts) == 2:
                    started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(sample.test_id)
                    raise

        monkeypatch.setattr(scoring, "Evaluator", Evaluator)
        monkeypatch.setattr(scoring.logger, "warning", lambda *_args, **_kwargs: observed.set())
        task = asyncio.create_task(scoring.run_evaluation(str(state.config_path), shutdown=shutdown))
        await asyncio.wait_for(started.wait(), 10)
        shutdown.request(signal.SIGINT)
        await asyncio.wait_for(observed.wait(), 10)
        assert cancelled == []
        clock[0] = 105.0
        with pytest.raises(ShutdownInterrupted):
            await asyncio.wait_for(task, 10)
        assert set(cancelled) == {"sample-1", "sample-2"}
        assert json.loads(state.summary.read_text(encoding="utf-8"))["status"] == "interrupted"

    asyncio.run(verify())


def test_scoring_grace_persists_finished_sample_before_cancelling_other(setup_run, monkeypatch):
    state = setup_run
    generate(state)
    set_config(state, "scoring", shutdown_grace_seconds=5)
    shutdown = ShutdownCoordinator()
    original_time = scoring.time
    clock = [100.0]
    monkeypatch.setattr(
        scoring, "time",
        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=original_time.perf_counter),
    )
    original_append = RunCheckpoint.append

    async def verify():
        started = asyncio.Event()
        observed = asyncio.Event()
        first_saved = asyncio.Event()
        release = asyncio.Event()
        attempts = []
        cancelled = []

        class Evaluator:
            def __init__(self, metrics, config):
                pass

            async def evaluate_sample(self, sample):
                attempts.append(sample.test_id)
                if len(attempts) == 2:
                    started.set()
                if sample.test_id == "sample-1":
                    await release.wait()
                    return {"faithfulness": 1.0, "context_recall": 0.5}
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(sample.test_id)
                    raise

        def append(checkpoint, record):
            original_append(checkpoint, record)
            if record["test_id"] == "sample-1":
                first_saved.set()

        monkeypatch.setattr(scoring, "Evaluator", Evaluator)
        monkeypatch.setattr(scoring.logger, "warning", lambda *_args, **_kwargs: observed.set())
        monkeypatch.setattr(RunCheckpoint, "append", append)
        task = asyncio.create_task(scoring.run_evaluation(str(state.config_path), shutdown=shutdown))
        await asyncio.wait_for(started.wait(), 10)
        shutdown.request(signal.SIGINT)
        await asyncio.wait_for(observed.wait(), 10)
        release.set()
        await asyncio.wait_for(first_saved.wait(), 10)
        clock[0] = 105.0
        with pytest.raises(ShutdownInterrupted):
            await asyncio.wait_for(task, 10)
        assert cancelled == ["sample-2"]
        assert attempts == ["sample-1", "sample-2"]
        assert [record["test_id"] for record in records(state.results)] == ["sample-1"]
        summary = json.loads(state.summary.read_text(encoding="utf-8"))
        assert (summary["status"], summary["evaluated_samples"]) == ("interrupted", 1)

    asyncio.run(verify())


@pytest.mark.parametrize("pipeline", ["generation", "scoring"])
@pytest.mark.parametrize("signum,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
def test_cli_signal_exit_codes_and_handler_restoration(setup_run, monkeypatch, pipeline, signum, code):
    state = setup_run
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    if pipeline == "scoring":
        generate(state)

    class Rag:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            state.rag_closed += 1

        def answer(self, _question):
            signal.raise_signal(signum)
            return SimpleNamespace(response="answer", retrieved_contexts=[], retrieved_chunk_ids=[])

    class Client:
        closed = False

        async def close(self):
            self.closed = True

    async def build_judge(_settings):
        client = Client()
        state.clients.append(client)
        return object(), object(), client

    class Evaluator:
        def __init__(self, metrics, config):
            pass

        async def evaluate_sample(self, _sample):
            signal.raise_signal(signum)
            return {"faithfulness": 1.0, "context_recall": 0.5}

    monkeypatch.setattr("rag.factory.build_rag_pipeline", lambda _config: Rag())
    monkeypatch.setattr("evaluation.judge.build_judge", build_judge)
    monkeypatch.setattr("evaluation.metrics.build_metrics", lambda *_args: {})
    monkeypatch.setattr("evaluation.evaluator.Evaluator", Evaluator)
    monkeypatch.setattr("utils.logger.setup_logging", lambda: None)
    module = "pipelines.generate_evaluation_dataset" if pipeline == "generation" else "pipelines.run_evaluation"
    monkeypatch.setattr(sys, "argv", [module, "--config", str(state.config_path)])
    with pytest.raises(SystemExit) as interruption:
        runpy.run_module(module, run_name="__main__")
    assert interruption.value.code == code
    assert {sig: signal.getsignal(sig) for sig in previous} == previous
    if pipeline == "generation":
        assert state.rag_closed == 1
        assert len(records(state.output)) == 1
    else:
        assert all(client.closed for client in state.clients)
        assert json.loads(state.summary.read_text(encoding="utf-8"))["status"] == "interrupted"
