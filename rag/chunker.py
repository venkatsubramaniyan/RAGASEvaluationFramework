import hashlib

import tiktoken

from config.schemas import ChunkingConfig
from rag.schemas import DocumentPage, DocumentChunk


def chunk_documents(
    documents: list[DocumentPage],
    config: ChunkingConfig,
) -> list[DocumentChunk]:

    encoding = tiktoken.get_encoding(config.encoding)

    chunks = []
    step = config.chunk_size - config.chunk_overlap

    for document in documents:
        tokens = encoding.encode(
            document.text,
            disallowed_special=(),
        )

        for start in range(0, len(tokens), step):
            end = min(
                start + config.chunk_size,
                len(tokens),
            )

            text = encoding.decode(tokens[start:end]).strip()

            if text:
                identity = (
                    f"{document.document}:"
                    f"{document.page_number}:"
                    f"{start}:{text}"
                )

                chunk_id = hashlib.sha256(
                    identity.encode("utf-8")
                ).hexdigest()

                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document=document.document,
                        page_number=document.page_number,
                        text=text,
                    )
                )

            if end == len(tokens):
                break

    return chunks