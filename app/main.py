from contextlib import asynccontextmanager
from typing import Annotated, Any
import secrets

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.db import check_db, close_pool, init_db
from app.services.ingestion import ingest_document, ingest_text
from app.services.rag import answer_question


class HealthResponse(BaseModel):
    status: str
    database: bool


class UploadResponse(BaseModel):
    document_id: str
    title: str | None
    filename: str
    sha256: str
    chunk_count: int


class KnowledgeRequest(BaseModel):
    content: str = Field(min_length=1, max_length=500_000)
    title: str | None = Field(default=None, max_length=300)
    source_id: str | None = Field(default=None, max_length=500)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SourceResponse(BaseModel):
    document_id: str
    chunk_id: str
    title: str | None
    filename: str
    chunk_index: int
    similarity: float
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    confidence: float = Field(ge=0.0, le=1.0)
    model: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(init_db)
    try:
        yield
    finally:
        close_pool()


app = FastAPI(
    title="Sikh Pro RAG API",
    description="Gemini-powered RAG API for Sikhism document question answering.",
    version="0.1.0",
    lifespan=lifespan,
)


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    if x_api_key and secrets.compare_digest(x_api_key, settings.api_key):
        return
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key.",
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    database_ok = await run_in_threadpool(check_db)
    return HealthResponse(status="ok", database=database_ok)


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    dependencies=[Depends(require_api_key)],
)
async def upload_document(
    settings: Annotated[Settings, Depends(get_settings)],
    file: Annotated[UploadFile, File()],
    title: Annotated[str | None, Form()] = None,
    tags: Annotated[str | None, Form()] = None,
) -> UploadResponse:
    file_bytes = await file.read()
    if len(file_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds {settings.max_upload_bytes} bytes.",
        )

    metadata: dict[str, Any] = {}
    if tags:
        metadata["tags"] = [tag.strip() for tag in tags.split(",") if tag.strip()]

    try:
        result = await run_in_threadpool(
            ingest_document,
            file_bytes=file_bytes,
            filename=file.filename or "upload",
            content_type=file.content_type,
            title=title,
            metadata=metadata,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return UploadResponse(**result.__dict__)


@app.post(
    "/knowledge",
    response_model=UploadResponse,
    dependencies=[Depends(require_api_key)],
)
async def feed_knowledge(
    payload: KnowledgeRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> UploadResponse:
    try:
        result = await run_in_threadpool(
            ingest_text,
            text=payload.content,
            title=payload.title,
            source_id=payload.source_id,
            metadata=payload.metadata,
            settings=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return UploadResponse(**result.__dict__)


@app.post(
    "/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_api_key)],
)
async def ask_question(
    payload: AskRequest,
    settings: Annotated[Settings, Depends(get_settings)],
) -> AskResponse:
    result = await run_in_threadpool(
        answer_question,
        question=payload.question,
        top_k=payload.top_k,
        settings=settings,
    )
    return AskResponse(
        answer=result.answer,
        sources=result.sources,
        confidence=result.confidence,
        model=result.model,
    )
