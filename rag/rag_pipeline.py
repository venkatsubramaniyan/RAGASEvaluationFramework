import logging
import time

from rag.retriever import Retriever
from rag.generator import ResponseGenerator
from rag.schemas import RAGResponse


logger = logging.getLogger(__name__)


class RAGPipeline:

    def __init__(
        self,
        retriever: Retriever,
        generator: ResponseGenerator,
    ):
        self.retriever = retriever
        self.generator = generator

    def answer(self, question: str) -> RAGResponse:

        if not question.strip():
            raise ValueError("Question cannot be empty")

        start = time.perf_counter()
        contexts, chunk_ids = (
            self.retriever.retrieve(question)
        )

        response = self.generator.generate(
            question=question,
            contexts=contexts,
        )

        logger.debug(
            "RAG answer completed: %s contexts, %.3f seconds",
            len(contexts),
            time.perf_counter() - start,
        )

        return RAGResponse(
            response=response,
            retrieved_contexts=contexts,
            retrieved_chunk_ids=chunk_ids,
        )