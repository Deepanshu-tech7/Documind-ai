import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from groq import GroqError

from app.rag_engine import RAGEngine
from app.schemas import IngestResponse, QueryRequest, QueryResponse

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
logger = logging.getLogger("documind")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = RAGEngine()
    yield


app = FastAPI(title="DocuMind AI", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "indexed_chunks": len(request.app.state.engine.chunks)}


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: Request, file: UploadFile = File(...)) -> IngestResponse:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are supported.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds the 20 MB limit.")
    try:
        pages, chunks = request.app.state.engine.ingest(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return IngestResponse(filename=file.filename, pages=pages, chunks=chunks)


@app.post("/query", response_model=QueryResponse)
def query(request: Request, body: QueryRequest) -> QueryResponse:
    try:
        return request.app.state.engine.query(body.question, body.retrieval_mode, body.top_k)
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except GroqError as exc:
        logger.exception("Groq request failed")
        raise HTTPException(502, f"LLM request failed: {type(exc).__name__}") from exc
