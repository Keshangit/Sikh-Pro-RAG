from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.config import Settings, get_settings
from app.db import get_pool
from app.services.gemini import GeminiService


@dataclass(frozen=True)
class SourceChunk:
    document_id: str
    chunk_id: str
    title: str | None
    filename: str
    chunk_index: int
    content: str
    similarity: float


@dataclass(frozen=True)
class RagResult:
    answer: str
    sources: list[dict[str, Any]]
    confidence: float
    model: str


def answer_question(
    *,
    question: str,
    top_k: int | None = None,
    settings: Settings | None = None,
    gemini: GeminiService | None = None,
) -> RagResult:
    settings = settings or get_settings()
    gemini = gemini or GeminiService(settings)
    requested_top_k = top_k or settings.default_top_k
    bounded_top_k = max(1, min(requested_top_k, settings.max_top_k))

    query_embedding = gemini.embed_query(question)
    sources = search_chunks(query_embedding, top_k=bounded_top_k, settings=settings)

    if not sources:
        return RagResult(
            answer="I do not have enough uploaded document context to answer this question.",
            sources=[],
            confidence=0.0,
            model=settings.gemini_generation_model,
        )

    prompt = build_answer_prompt(question=question, sources=sources)
    payload = gemini.generate_json(prompt)
    answer = str(payload.get("answer") or "").strip()
    if not answer:
        answer = "I do not have enough uploaded document context to answer this question."

    return RagResult(
        answer=answer,
        sources=[_source_to_response(source) for source in sources],
        confidence=_normalize_confidence(payload.get("confidence")),
        model=settings.gemini_generation_model,
    )


def search_chunks(
    query_embedding: list[float],
    *,
    top_k: int,
    settings: Settings | None = None,
) -> list[SourceChunk]:
    settings = settings or get_settings()

    with get_pool(settings).connection() as conn:
        rows = conn.execute(
            """
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.title,
                d.filename,
                dc.chunk_index,
                dc.content,
                1 - (dc.embedding <=> %s) AS similarity
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            ORDER BY dc.embedding <=> %s
            LIMIT %s
            """,
            (query_embedding, query_embedding, top_k),
        ).fetchall()

    return [
        SourceChunk(
            document_id=str(row["document_id"]),
            chunk_id=str(row["chunk_id"]),
            title=row["title"],
            filename=row["filename"],
            chunk_index=row["chunk_index"],
            content=row["content"],
            similarity=float(row["similarity"]),
        )
        for row in rows
    ]


def build_answer_prompt(*, question: str, sources: list[SourceChunk]) -> str:
    context = "\n\n".join(
        (
            f"[source {index}]\n"
            f"title: {source.title or source.filename}\n"
            f"filename: {source.filename}\n"
            f"chunk_index: {source.chunk_index}\n"
            f"content:\n{source.content}"
        )
        for index, source in enumerate(sources, start=1)
    )

    return f"""
You are a Sikhism knowledge assistant for a mobile app.
Answer the user's question using only the uploaded document context below.
Be respectful, concise, and clear. If the context is insufficient, say that the
uploaded documents do not contain enough information to answer.

Return only a JSON object with this exact shape:
{{
  "answer": "string",
  "confidence": 0.0
}}

The confidence value must be a number from 0 to 1 based on how directly the
context supports the answer.

Question:
{question}

Uploaded document context:
{context}
""".strip()


def _source_to_response(source: SourceChunk) -> dict[str, Any]:
    return {
        "document_id": source.document_id,
        "chunk_id": source.chunk_id,
        "title": source.title,
        "filename": source.filename,
        "chunk_index": source.chunk_index,
        "similarity": round(source.similarity, 4),
        "snippet": source.content[:500],
    }


def _normalize_confidence(value: Any) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(confidence, 1.0))
