from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RetrievalMode = Literal["hybrid", "dense", "bm25"]


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    retrieval_mode: RetrievalMode = "hybrid"
    top_k: int = Field(default=4, ge=1, le=10)


class Source(BaseModel):
    chunk_id: int
    page: int
    citation: str
    text: str
    score: float


class Metrics(BaseModel):
    latency_sec: float
    chunks_retrieved: int
    retrieval_mode: RetrievalMode


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    metrics: Metrics


class IngestResponse(BaseModel):
    filename: str
    pages: int
    chunks: int
