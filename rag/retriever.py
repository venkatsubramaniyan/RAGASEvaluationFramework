import logging
import time

from rag.embedding import EmbeddingService
from rag.vector_store import VectorStore


logger = logging.getLogger(__name__)


class Retriever:

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        top_k: int,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(
        self, question: str
    ) -> tuple[list[str], list[str]]:

        start = time.perf_counter()
        query_embedding = (
            self.embedding_service.embed_query(question)
        )

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.top_k,
        )

        contexts = results["documents"][0]
        chunk_ids = results["ids"][0]

        logger.debug(
            "Retrieval completed: %s contexts, %.3f seconds",
            len(contexts),
            time.perf_counter() - start,
        )

        return contexts, chunk_ids