import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from utils.checkpoint import atomic_json
from utils.index_manifest import IndexManifest, _index_identity


class ChunkSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str = Field(min_length=1)
    page_number: int = Field(gt=0)


class DatasetProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    generation_run_id: str = Field(min_length=1)
    index: IndexManifest
    retrieved_chunks: dict[str, ChunkSource]


def provenance_path(dataset_path: Path) -> Path:
    return dataset_path.with_name(dataset_path.stem + ".provenance.json")


def write_provenance(dataset_path: Path, run_id: str, index: IndexManifest,
                     sources: dict, completed: dict) -> None:
    chunk_ids = {
        chunk_id for record in completed.values() for chunk_id in record["retrieved_chunk_ids"]
    }
    if not chunk_ids.issubset(sources):
        raise ValueError("Retrieved chunks are absent from the validated index.")
    provenance = DatasetProvenance(
        schema_version=1, dataset_sha256=hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        generation_run_id=run_id, index=index,
        retrieved_chunks={chunk_id: sources[chunk_id] for chunk_id in sorted(chunk_ids)},
    )
    atomic_json(provenance_path(dataset_path), provenance.model_dump(mode="json"))


def read_provenance(dataset_path: Path, dataset_hash: str, samples) -> DatasetProvenance | None:
    path = provenance_path(dataset_path)
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError:
        raise ValueError("Dataset provenance could not be read.") from None
    try:
        provenance = DatasetProvenance.model_validate_json(content)
    except (OSError, ValueError, ValidationError):
        raise ValueError("Dataset provenance is malformed; use an intact dataset and sidecar.") from None
    chunk_ids = {chunk_id for sample in samples for chunk_id in sample.retrieved_chunk_ids}
    if (provenance.dataset_sha256 != dataset_hash
            or _index_identity(provenance.index.model_dump(mode="json")) != provenance.index.index_fingerprint
            or set(provenance.retrieved_chunks) != chunk_ids):
        raise ValueError("Dataset provenance does not match the captured dataset.")
    return provenance


def provenance_identity(provenance: DatasetProvenance) -> str:
    encoded = json.dumps(provenance.model_dump(mode="json"), sort_keys=True,
                         ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
