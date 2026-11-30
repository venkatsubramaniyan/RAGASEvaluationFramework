from pydantic import BaseModel, Field, PositiveInt


class DocumentPage(BaseModel):
    document: str
    page_number: PositiveInt
    text: str


class DocumentChunk(BaseModel):
    chunk_id: str
    document: str
    page_number: PositiveInt
    text: str = Field(min_length=1)


class RAGResponse(BaseModel):
    response: str
    retrieved_contexts: list[str]
    retrieved_chunk_ids: list[str]