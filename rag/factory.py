import os

from dotenv import load_dotenv

from config.schemas import RAGConfig
from rag.embedding import EmbeddingService
from rag.vector_store import VectorStore
from rag.retriever import Retriever
from rag.generator import ResponseGenerator
from rag.rag_pipeline import RAGPipeline
from utils.config_loader import load_config, resolve_path
from utils.openai_client_factory import OpenAIClientFactory


def build_rag_pipeline(config_path: str) -> RAGPipeline:

    load_dotenv(resolve_path(".env"))

    config = load_config(config_path, RAGConfig)

    client_factory = OpenAIClientFactory()
    client = client_factory.create_sync_client()

    try:
        embedding_service = EmbeddingService(
            client=client,
            model=os.environ["EMBEDDING_MODEL"],
            batch_size=config.embedding.batch_size,
        )

        vector_store = VectorStore(config.vector_store)

        retriever = Retriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
            top_k=config.retrieval.top_k,
        )

        system_prompt = resolve_path(
            config.generation.prompt_path
        ).read_text(encoding="utf-8").strip()

        if not system_prompt:
            raise ValueError("Generation prompt cannot be empty")

        generator = ResponseGenerator(
            client=client,
            model=os.environ["GENERATION_MODEL"],
            max_output_tokens=config.generation.max_output_tokens,
            system_prompt=system_prompt,
        )

        return RAGPipeline(
            retriever=retriever,
            generator=generator,
            client=client,
        )

    except BaseException:
        client.close()
        raise