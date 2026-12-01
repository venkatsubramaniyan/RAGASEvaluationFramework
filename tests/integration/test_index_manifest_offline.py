import json
import socket
import subprocess
import sys
from unittest.mock import patch

import pytest
import yaml

from config.schemas import RAGConfig
from rag.schemas import DocumentChunk
from rag.vector_store import VectorStore
from utils.index_manifest import (
    _index_identity, create_index_manifest, fingerprint_documents, manifest_path, validate_index,
)


pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def prevent_network(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("External network is disabled")

    monkeypatch.setattr(socket.socket, "connect", blocked)


@pytest.fixture
def index(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "source.pdf").write_bytes(b"synthetic pdf bytes")
    config = RAGConfig.model_validate({
        "version": "1", "documents_dir": str(source),
        "chunking": {"chunk_size": 500, "chunk_overlap": 20, "encoding": "cl100k_base"},
        "vector_store": {"persist_directory": str(tmp_path / "vectors"),
                         "collection_name": "collection-500", "distance_metric": "cosine"},
        "retrieval": {"top_k": 2}, "embedding": {"batch_size": 10},
        "generation": {"max_output_tokens": 10, "prompt_path": "unused"},
    })
    chunks = [
        DocumentChunk(chunk_id="chunk-1", document="source.pdf", page_number=1, text="first"),
        DocumentChunk(chunk_id="chunk-2", document="source.pdf", page_number=2, text="second"),
    ]
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    store = VectorStore(config.vector_store, create_if_missing=True)
    store.upsert_chunks(chunks, embeddings)
    manifest = create_index_manifest(
        config, store, fingerprint_documents(config), chunks, embeddings, "model", "ingestion-id"
    )
    return config, store, manifest, chunks, embeddings


def test_manifest_validates_actual_content_and_top_k_is_independent(index, monkeypatch):
    from utils.openai_client_factory import OpenAIClientFactory

    config, store, manifest, _, _ = index
    monkeypatch.setattr(OpenAIClientFactory, "create_sync_client",
                        lambda *_args: (_ for _ in ()).throw(AssertionError("API client created")))
    validated, sources = validate_index(config, "model")
    assert validated == manifest
    assert validated.embedding_dimensions == 3
    assert validated.indexed_chunk_count == 2
    assert sources["chunk-2"] == {"document": "source.pdf", "page_number": 2}
    config.retrieval.top_k = 10
    assert validate_index(config, "model")[0].index_fingerprint == manifest.index_fingerprint
    assert str(store.collection.id) == manifest.collection_id


def test_persistent_index_validates_in_new_process(index, tmp_path):
    config, _, manifest, _, _ = index
    config_path = tmp_path / "config.json"
    config_path.write_text(config.model_dump_json(), encoding="utf-8")
    script = (
        "import socket, sys; "
        "socket.socket.connect=lambda *a, **k: (_ for _ in ()).throw(AssertionError('network')); "
        "from config.schemas import RAGConfig; "
        "from utils.index_manifest import validate_index; "
        "c=RAGConfig.model_validate_json(open(sys.argv[1], encoding='utf-8').read()); "
        "print(validate_index(c, 'model')[0].index_fingerprint)"
    )
    result = subprocess.run([sys.executable, "-c", script, str(config_path)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == manifest.index_fingerprint


@pytest.mark.parametrize("change", ["document", "model", "chunk_size", "overlap", "tokenizer", "distance"])
def test_configuration_and_document_changes_rejected(index, change):
    config, _, _, _, _ = index
    if change == "document":
        resolve_document(config).write_bytes(b"changed")
    elif change == "chunk_size":
        config.chunking.chunk_size = 1000
    elif change == "overlap":
        config.chunking.chunk_overlap = 30
    elif change == "tokenizer":
        config.chunking.encoding = "other"
    elif change == "distance":
        config.vector_store.distance_metric = "l2"
    with pytest.raises(ValueError, match="incompatible"):
        validate_index(config, "other" if change == "model" else "model")


def resolve_document(config):
    from utils.config_loader import resolve_path
    return resolve_path(config.documents_dir) / "source.pdf"


@pytest.mark.parametrize("change", ["missing", "text", "metadata", "embedding", "extra"])
def test_missing_modified_or_unexpected_chunks_rejected(index, change):
    config, store, _, _, _ = index
    if change == "missing":
        store.collection.delete(ids=["chunk-1"])
    elif change == "extra":
        store.collection.add(ids=["unexpected"], documents=["extra"],
                             metadatas=[{"document": "source.pdf", "page_number": 3}],
                             embeddings=[[0.4, 0.5, 0.6]])
    else:
        fields = {
            "text": {"documents": ["changed"], "embeddings": [[0.1, 0.2, 0.3]]},
            "metadata": {"metadatas": [{"document": "source.pdf", "page_number": 9}]},
            "embedding": {"embeddings": [[0.9, 0.2, 0.3]]},
        }[change]
        store.collection.update(ids=["chunk-1"], **fields)
    with pytest.raises(ValueError, match="incompatible"):
        validate_index(config, "model")


@pytest.mark.parametrize("problem", ["missing", "malformed", "dimension"])
def test_missing_malformed_or_wrong_dimension_manifest_rejected(index, problem):
    config, _, _, _, _ = index
    path = manifest_path(config)
    if problem == "missing":
        path.unlink()
    elif problem == "malformed":
        path.write_text("{", encoding="utf-8")
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["embedding_dimensions"] = 4
        data["index_fingerprint"] = _index_identity(data)
        path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest|incompatible"):
        validate_index(config, "model")


def test_ingestion_validation_rejects_mismatched_written_embeddings(index, tmp_path):
    config, store, _, chunks, embeddings = index
    manifest_path(config).unlink()
    store.collection.update(ids=["chunk-1"], embeddings=[[0.9, 0.2, 0.3]])
    with pytest.raises(ValueError, match="does not match"):
        create_index_manifest(
            config, store, fingerprint_documents(config), chunks, embeddings, "model", "ingestion-id"
        )
    assert not manifest_path(config).exists()


def test_distinct_500_and_1000_token_collections(index):
    config, _, first, chunks, embeddings = index
    other = config.model_copy(deep=True)
    other.chunking.chunk_size = 1000
    other.vector_store.collection_name = "collection-1000"
    store = VectorStore(other.vector_store, create_if_missing=True)
    store.upsert_chunks(chunks, embeddings)
    second = create_index_manifest(
        other, store, fingerprint_documents(other), chunks, embeddings, "model", "ingestion-id"
    )
    assert first.index_fingerprint != second.index_fingerprint
    assert validate_index(config, "model")[0] == first
    assert validate_index(other, "model")[0] == second


def test_index_fingerprint_covers_all_chroma_pages(index):
    config, _, _, _, _ = index
    config = config.model_copy(deep=True)
    config.vector_store.collection_name = "pagination-test"
    chunks = [
        DocumentChunk(chunk_id=f"chunk-{number:04}", document="source.pdf",
                      page_number=1, text=f"content {number}")
        for number in range(501)
    ]
    embeddings = [[0.1, 0.2, 0.3] for _ in chunks]
    store = VectorStore(config.vector_store, create_if_missing=True)
    store.upsert_chunks(chunks, embeddings)
    create_index_manifest(
        config, store, fingerprint_documents(config), chunks, embeddings, "model", "ingestion-id"
    )
    store.collection.update(ids=["chunk-0500"], embeddings=[[0.9, 0.2, 0.3]])
    with pytest.raises(ValueError, match="Index contents"):
        validate_index(config, "model")


def test_ingestion_with_real_pdf_loader_and_chunking(index, tmp_path, monkeypatch):
    import pipelines.ingest_documents as ingestion
    import rag.chunker as chunker
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    config, _, _, _, _ = index
    config = config.model_copy(deep=True)
    config.vector_store.collection_name = "real-loader-index"
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (Synthetic document content) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    with resolve_document(config).open("wb") as file:
        writer.write(file)
    config_path = tmp_path / "real-ingestion.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump()), encoding="utf-8")
    closed = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            closed.append(True)

    class Factory:
        def create_sync_client(self):
            return Client()

    class Embedding:
        def __init__(self, **_kwargs):
            pass

        def embed_texts(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

    class Encoding:
        def encode(self, text, **_kwargs):
            return list(text.encode("utf-8"))

        def decode(self, tokens):
            return bytes(tokens).decode("utf-8")

    original_resolve = ingestion.resolve_path
    monkeypatch.setattr(ingestion, "resolve_path", lambda path: (
        tmp_path / "logs" if path == "logs" else original_resolve(path)
    ))
    monkeypatch.setenv("EMBEDDING_MODEL", "model")
    monkeypatch.setattr(ingestion, "load_dotenv", lambda *_args: None)
    monkeypatch.setattr(ingestion, "OpenAIClientFactory", Factory)
    monkeypatch.setattr(ingestion, "EmbeddingService", Embedding)
    monkeypatch.setattr(chunker.tiktoken, "get_encoding", lambda _name: Encoding())
    ingestion.ingest_documents(str(config_path))
    manifest, sources = validate_index(config, "model")
    assert manifest.indexed_chunk_count == 1
    assert list(sources.values()) == [{"document": "source.pdf", "page_number": 1}]
    assert closed == [True]


@pytest.mark.parametrize("failure", [
    None, "embedding", "upsert", "atomic", "interrupted", "telemetry", "document_changed", "stale_chunk",
])
def test_ingestion_creates_manifest_only_after_success(index, tmp_path, monkeypatch, failure):
    import pipelines.ingest_documents as ingestion
    import utils.index_manifest as index_module
    from utils.checkpoint import atomic_json
    from utils.telemetry import TelemetryError, TelemetryRun

    config, _, _, chunks, embeddings = index
    existing_manifest = manifest_path(config)
    config = config.model_copy(deep=True)
    config.vector_store.collection_name = "fresh-ingestion"
    config_path = tmp_path / "ingestion.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump()), encoding="utf-8")
    closed = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            closed.append(True)

    class Factory:
        def create_sync_client(self):
            return Client()

    class Embedding:
        def __init__(self, **_kwargs):
            pass

        def embed_texts(self, _texts):
            if failure == "embedding":
                raise RuntimeError("synthetic embedding failure")
            if failure == "interrupted":
                raise KeyboardInterrupt()
            if failure == "document_changed":
                resolve_document(config).write_bytes(b"changed during ingestion")
            return embeddings

    original_resolve = ingestion.resolve_path
    monkeypatch.setattr(ingestion, "resolve_path", lambda path: (
        tmp_path / "logs" if path == "logs" else original_resolve(path)
    ))
    monkeypatch.setenv("EMBEDDING_MODEL", "model")
    monkeypatch.setattr(ingestion, "load_dotenv", lambda *_args: None)
    monkeypatch.setattr(ingestion, "OpenAIClientFactory", Factory)
    monkeypatch.setattr(ingestion, "EmbeddingService", Embedding)
    monkeypatch.setattr(ingestion, "load_documents", lambda *_args: [])
    monkeypatch.setattr(ingestion, "chunk_documents", lambda *_args: chunks)
    if failure == "upsert":
        monkeypatch.setattr(VectorStore, "upsert_chunks",
                            lambda *_args: (_ for _ in ()).throw(RuntimeError("synthetic failure")))
    if failure == "stale_chunk":
        original_upsert = VectorStore.upsert_chunks

        def stale_upsert(store, values, vectors):
            original_upsert(store, values, vectors)
            store.collection.update(ids=["chunk-1"], documents=["stale"],
                                    embeddings=[[0.1, 0.2, 0.3]])
        monkeypatch.setattr(VectorStore, "upsert_chunks", stale_upsert)
    if failure == "atomic":
        def fail_atomic(path, data):
            with patch("utils.checkpoint.os.replace", side_effect=OSError("synthetic failure")):
                atomic_json(path, data)
        monkeypatch.setattr(index_module, "atomic_json", fail_atomic)
    if failure == "telemetry":
        original_summary = TelemetryRun._write_summary

        def fail_final_summary(run, status):
            if status == "completed":
                raise OSError("synthetic telemetry failure")
            return original_summary(run, status)
        monkeypatch.setattr(TelemetryRun, "_write_summary", fail_final_summary)
    if failure is None:
        ingestion.ingest_documents(str(config_path))
        assert validate_index(config, "model")[0].indexed_chunk_count == 2
    else:
        error = (KeyboardInterrupt if failure == "interrupted" else
                 TelemetryError if failure == "telemetry" else
                 OSError if failure == "atomic" else
                 ValueError if failure in ("document_changed", "stale_chunk") else RuntimeError)
        with pytest.raises(error):
            ingestion.ingest_documents(str(config_path))
        assert not manifest_path(config).exists()
        if manifest_path(config).parent.exists():
            assert set(manifest_path(config).parent.iterdir()) == {existing_manifest}
    assert closed == [True]
