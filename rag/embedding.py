import logging
import time

from openai import OpenAI


logger = logging.getLogger(__name__)


class EmbeddingService:

    def __init__(
        self,
        client: OpenAI,
        model: str,
        batch_size: int,
    ):
        self.client = client
        self.model = model
        self.batch_size = batch_size

    def embed_texts(
        self, texts: list[str]
    ) -> list[list[float]]:

        start_time = time.perf_counter()
        embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            result = self.client.embeddings.create(
                model=self.model,
                input=batch,
            )

            ordered = sorted(
                result.data,
                key=lambda item: item.index,
            )

            if len(ordered) != len(batch):
                raise RuntimeError("Embedding count mismatch")

            embeddings.extend(
                item.embedding for item in ordered
            )

        logger.debug(
            "Embedding completed: %s vectors, %.3f seconds",
            len(embeddings),
            time.perf_counter() - start_time,
        )
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]