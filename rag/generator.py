import logging
import time

from openai import OpenAI


logger = logging.getLogger(__name__)


class ResponseGenerator:

    def __init__(
        self,
        client: OpenAI,
        model: str,
        max_output_tokens: int,
        system_prompt: str,
    ):
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.system_prompt = system_prompt

    def generate(
        self,
        question: str,
        contexts: list[str],
    ) -> str:

        context_text = "\n\n".join(contexts)

        user_prompt = (
            f"Context:\n{context_text}\n\n"
            f"Question:\n{question}"
        )

        start = time.perf_counter()
        result = self.client.responses.create(
            model=self.model,
            instructions=self.system_prompt,
            input=user_prompt,
            max_output_tokens=self.max_output_tokens,
        )

        logger.debug(
            "Response generation completed: %s contexts, %.3f seconds",
            len(contexts),
            time.perf_counter() - start,
        )
        return result.output_text