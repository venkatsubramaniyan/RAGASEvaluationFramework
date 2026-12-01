import logging
import time

from openai import OpenAI

from rag.retriever import Retriever
from rag.generator import ResponseGenerator
from rag.schemas import RAGResponse
from utils.execution_context import execution_scope


logger = logging.getLogger(__name__)


class RAGPipeline:

    def __init__(
        self,
        retriever: Retriever,
        generator: ResponseGenerator,
        client: OpenAI | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self._client = client

    def close(self) -> None:

        if self._client is not None:
            self._client.close()
            self._client = None

            logger.debug("OpenAI RAG client closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def answer(self, question: str) -> RAGResponse:

        if not question.strip():
            raise ValueError("Question cannot be empty")

        start = time.perf_counter()

        with execution_scope(operation="retrieval"):
            contexts, chunk_ids = (
                self.retriever.retrieve(question)
            )

        with execution_scope(operation="generation"):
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