import argparse
import logging
import os

from dotenv import load_dotenv

from config.schemas import RAGConfig
from rag.document_loader import load_documents
from rag.chunker import chunk_documents
from rag.embedding import EmbeddingService
from rag.vector_store import VectorStore
from utils.config_loader import load_config, resolve_path
from utils.index_manifest import create_index_manifest, fingerprint_documents, manifest_path
from utils.logger import setup_logging
from utils.openai_client_factory import OpenAIClientFactory
from utils.telemetry import new_id, telemetry_run


logger = logging.getLogger(__name__)


def ingest_documents(config_path: str) -> None:
    run_id = new_id()
    path = resolve_path("logs") / "telemetry" / f"ingestion-{run_id}.jsonl"
    created_manifest = None
    try:
        with telemetry_run(path, "ingestion", run_id):
            config, vector_store, documents, chunks, embeddings, model = _ingest_documents(config_path)
            create_index_manifest(config, vector_store, documents, chunks, embeddings, model, run_id)
            created_manifest = manifest_path(config)
            logger.info("Document ingestion: PASSED")
    except BaseException:
        if created_manifest is not None:
            created_manifest.unlink(missing_ok=True)
        raise


def _ingest_documents(config_path: str):

    load_dotenv(resolve_path(".env"))

    config = load_config(config_path, RAGConfig)
    if manifest_path(config).exists():
        raise ValueError("An index manifest already exists; use a new collection for ingestion.")
    source_documents = fingerprint_documents(config)

    logger.info("Starting document ingestion")

    client_factory = OpenAIClientFactory()

    with client_factory.create_sync_client() as client:

        documents = load_documents(
            resolve_path(config.documents_dir)
        )

        chunks = chunk_documents(
            documents,
            config.chunking,
        )

        logger.info("Pages extracted: %s", len(documents))
        logger.info("Chunks generated: %s", len(chunks))

        vector_store = VectorStore(
            config.vector_store,
            create_if_missing=True,
        )

        if vector_store.count() > 0:
            raise RuntimeError(
                "Collection already contains documents. "
                "Use a new collection for fresh ingestion."
            )

        embedding_model = os.environ["EMBEDDING_MODEL"]
        embedding_service = EmbeddingService(
            client=client,
            model=embedding_model,
            batch_size=config.embedding.batch_size,
        )

        embeddings = embedding_service.embed_texts(
            [chunk.text for chunk in chunks]
        )

        logger.info("Embeddings generated: %s", len(embeddings))

        vector_store.upsert_chunks(chunks, embeddings)

        stored_count = vector_store.count()

        if stored_count != len(chunks):
            raise RuntimeError("Stored chunk count mismatch")

        logger.info("Chunks persisted: %s", stored_count)
        return config, vector_store, source_documents, chunks, embeddings, embedding_model


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config/rag.yaml",
    )

    args = parser.parse_args()

    setup_logging()

    try:
        ingest_documents(args.config)
    except Exception:
        logger.exception("Document ingestion failed")
        raise SystemExit(1) from None