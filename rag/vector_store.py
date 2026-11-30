import logging
import time

import chromadb

from config.schemas import VectorStoreConfig
from rag.schemas import DocumentChunk
from utils.config_loader import resolve_path


logger = logging.getLogger(__name__)


class VectorStore:

    def __init__(
        self,
        config: VectorStoreConfig,
        create_if_missing: bool = False,
    ):
        self.config = config

        self.client = chromadb.PersistentClient(
            path=str(resolve_path(config.persist_directory))
        )

        if create_if_missing:
            self.collection = self.client.get_or_create_collection(
                name=config.collection_name,
                embedding_function=None,
                configuration={
                    "hnsw": {
                        "space": config.distance_metric
                    }
                },
            )
        else:
            self.collection = self.client.get_collection(
                name=config.collection_name,
                embedding_function=None,
            )

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:

        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding count mismatch")

        if not chunks:
            raise ValueError("No chunks available for ingestion")

        start = time.perf_counter()
        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "document": chunk.document,
                    "page_number": chunk.page_number,
                }
                for chunk in chunks
            ],
        )
        logger.debug(
            "Vector upsert completed: %s chunks, %.3f seconds",
            len(chunks),
            time.perf_counter() - start,
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
    ):
        count = self.collection.count()

        if count == 0:
            raise RuntimeError("Vector collection is empty")

        start = time.perf_counter()
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        logger.debug(
            "Vector search completed: requested %s results, %.3f seconds",
            min(top_k, count),
            time.perf_counter() - start,
        )
        return result

    def count(self) -> int:
        return self.collection.count()