import hashlib
import json
import math
import struct
from datetime import datetime, timezone
from pathlib import Path

from chromadb.errors import NotFoundError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config.schemas import ChunkingConfig, RAGConfig
from rag.vector_store import VectorStore
from utils.checkpoint import atomic_json
from utils.config_loader import resolve_path


_HASH = r"^[0-9a-f]{64}$"
_REMEDIATION = "Create a new collection and rerun document ingestion; do not reuse the incompatible index."


class SourceDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    sha256: str = Field(pattern=_HASH)


class IndexManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    collection_name: str = Field(min_length=1)
    collection_id: str = Field(min_length=1)
    source_documents: list[SourceDocument] = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    embedding_dimensions: int = Field(gt=0)
    chunking: ChunkingConfig
    distance_metric: str
    indexed_chunk_count: int = Field(gt=0)
    indexed_content_sha256: str = Field(pattern=_HASH)
    index_fingerprint: str = Field(pattern=_HASH)
    created_at: datetime
    ingestion_run_id: str = Field(min_length=1)


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _hash(value) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def manifest_path(config: RAGConfig) -> Path:
    name_hash = hashlib.sha256(config.vector_store.collection_name.encode("utf-8")).hexdigest()
    return resolve_path(config.vector_store.persist_directory) / "index_manifests" / (name_hash + ".json")


def fingerprint_documents(config: RAGConfig) -> list[dict]:
    directory = resolve_path(config.documents_dir)
    files = sorted(directory.glob("*.pdf"))
    if not files:
        raise ValueError("No source PDF documents found. " + _REMEDIATION)
    documents = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        documents.append({"name": path.name, "sha256": digest.hexdigest()})
    return documents


def _record_hash(chunk_id, text, metadata, embedding):
    if (not isinstance(chunk_id, str) or not chunk_id or not isinstance(text, str)
            or not isinstance(metadata, dict) or not isinstance(metadata.get("document"), str)
            or isinstance(metadata.get("page_number"), bool)
            or not isinstance(metadata.get("page_number"), int) or metadata["page_number"] < 1):
        raise ValueError("Index contains invalid chunk data. " + _REMEDIATION)
    values = [float(value) for value in embedding]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("Index contains invalid embeddings. " + _REMEDIATION)
    vector = struct.pack("<" + "f" * len(values), *values)
    return _hash({
        "id": chunk_id, "text": text, "metadata": metadata,
        "embedding_sha256": hashlib.sha256(vector).hexdigest(),
    }), len(values)


def inspect_index(store: VectorStore, expected=None) -> tuple[str, int, dict, dict]:
    count = store.count()
    records = {}
    sources = {}
    dimensions = set()
    for offset in range(0, count, 500):
        result = store.collection.get(
            limit=500, offset=offset, include=["documents", "metadatas", "embeddings"]
        )
        ids = result["ids"]
        texts, metadatas, embeddings = result["documents"], result["metadatas"], result["embeddings"]
        if texts is None or metadatas is None or embeddings is None or not (
            len(ids) == len(texts) == len(metadatas) == len(embeddings)
        ):
            raise ValueError("Index records are incomplete. " + _REMEDIATION)
        for chunk_id, text, metadata, embedding in zip(ids, texts, metadatas, embeddings):
            if chunk_id in records:
                raise ValueError("Index contains duplicate chunk IDs. " + _REMEDIATION)
            digest, dimension = _record_hash(chunk_id, text, metadata, embedding)
            if expected is not None:
                original = expected.get(chunk_id)
                if (original is None or original[0] != text or original[1] != metadata
                        or len(original[2]) != dimension
                        or any(not math.isclose(float(actual), float(wanted), rel_tol=1e-6, abs_tol=1e-7)
                               for actual, wanted in zip(embedding, original[2]))):
                    raise ValueError("Stored index does not match ingested chunks. " + _REMEDIATION)
            records[chunk_id] = digest
            sources[chunk_id] = {"document": metadata["document"], "page_number": metadata["page_number"]}
            dimensions.add(dimension)
    if count == 0 or count != len(records) or store.count() != count or len(dimensions) != 1:
        raise ValueError("Index contents or dimensions are inconsistent. " + _REMEDIATION)
    return _hash(records), dimensions.pop(), records, sources


def _index_identity(manifest: dict) -> str:
    return _hash({key: value for key, value in manifest.items()
                  if key not in ("index_fingerprint", "created_at", "ingestion_run_id")})


def create_index_manifest(config: RAGConfig, store: VectorStore, documents: list[dict],
                          chunks, embeddings, model: str, ingestion_run_id: str) -> IndexManifest:
    target = manifest_path(config)
    if target.exists():
        raise ValueError("An index manifest already exists. " + _REMEDIATION)
    if documents != fingerprint_documents(config):
        raise ValueError("Source documents changed during ingestion. " + _REMEDIATION)
    if len(chunks) != len(embeddings):
        raise ValueError("Index embeddings are incomplete. " + _REMEDIATION)
    expected = {}
    for chunk, embedding in zip(chunks, embeddings):
        if chunk.chunk_id in expected:
            raise ValueError("Expected index chunks are inconsistent. " + _REMEDIATION)
        expected[chunk.chunk_id] = (
            chunk.text, {"document": chunk.document, "page_number": chunk.page_number}, embedding,
        )
    content_hash, dimensions, actual, _ = inspect_index(store, expected)
    if set(actual) != set(expected):
        raise ValueError("Stored index does not match ingested chunks. " + _REMEDIATION)
    actual_metric = store.collection.configuration["hnsw"]["space"]
    if actual_metric != config.vector_store.distance_metric:
        raise ValueError("Index distance metric is incompatible. " + _REMEDIATION)
    data = {
        "schema_version": 1, "collection_name": config.vector_store.collection_name,
        "collection_id": str(store.collection.id), "source_documents": documents,
        "embedding_model": model, "embedding_dimensions": dimensions,
        "chunking": config.chunking.model_dump(), "distance_metric": actual_metric,
        "indexed_chunk_count": len(actual), "indexed_content_sha256": content_hash,
        "created_at": datetime.now(timezone.utc).isoformat(), "ingestion_run_id": ingestion_run_id,
    }
    data["index_fingerprint"] = _index_identity(data)
    manifest = IndexManifest.model_validate(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, manifest.model_dump(mode="json"))
    return manifest


def validate_index(config: RAGConfig, model: str) -> tuple[IndexManifest, dict]:
    target = manifest_path(config)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        manifest = IndexManifest.model_validate(data)
    except (OSError, ValueError, UnicodeError, ValidationError):
        raise ValueError("Index manifest is missing or malformed. " + _REMEDIATION) from None
    if _index_identity(manifest.model_dump(mode="json")) != manifest.index_fingerprint:
        raise ValueError("Index manifest fingerprint is invalid. " + _REMEDIATION)
    if (manifest.collection_name != config.vector_store.collection_name
            or manifest.embedding_model != model
            or manifest.chunking != config.chunking
            or manifest.distance_metric != config.vector_store.distance_metric
            or [item.model_dump() for item in manifest.source_documents] != fingerprint_documents(config)):
        raise ValueError("Index configuration or source documents are incompatible. " + _REMEDIATION)
    try:
        store = VectorStore(config.vector_store)
    except NotFoundError:
        raise ValueError("Index collection is missing. " + _REMEDIATION) from None
    content_hash, dimensions, records, sources = inspect_index(store)
    if (str(store.collection.id) != manifest.collection_id
            or store.collection.configuration["hnsw"]["space"] != manifest.distance_metric
            or dimensions != manifest.embedding_dimensions
            or len(records) != manifest.indexed_chunk_count
            or content_hash != manifest.indexed_content_sha256):
        raise ValueError("Index contents are incompatible with its manifest. " + _REMEDIATION)
    return manifest, sources
