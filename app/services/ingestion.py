from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from psycopg.types.json import Jsonb
from pypdf import PdfReader

from app.config import Settings, get_settings
from app.db import get_pool
from app.services.gemini import GeminiService


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}
SUPPORTED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "text/x-markdown",
}


@dataclass(frozen=True)
class IngestionResult:
    document_id: str
    title: str | None
    filename: str
    sha256: str
    chunk_count: int


def ingest_document(
    *,
    file_bytes: bytes,
    filename: str,
    content_type: str | None,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
    settings: Settings | None = None,
    gemini: GeminiService | None = None,
) -> IngestionResult:
    settings = settings or get_settings()
    gemini = gemini or GeminiService(settings)
    metadata = metadata or {}

    normalized_content_type = _normalize_content_type(filename, content_type)
    text = extract_text(file_bytes, filename, normalized_content_type)
    chunks = chunk_text(
        text,
        chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars,
    )

    if not chunks:
        raise ValueError("No readable text was found in the uploaded document.")

    embeddings = gemini.embed_documents(chunks)
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    with get_pool(settings).connection() as conn:
        with conn.transaction():
            document = conn.execute(
                """
                INSERT INTO documents (title, filename, content_type, sha256, metadata)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (sha256) DO UPDATE
                SET title = EXCLUDED.title,
                    filename = EXCLUDED.filename,
                    content_type = EXCLUDED.content_type,
                    metadata = EXCLUDED.metadata
                RETURNING id, title, filename, sha256
                """,
                (
                    title,
                    filename,
                    normalized_content_type,
                    file_hash,
                    Jsonb(metadata),
                ),
            ).fetchone()

            conn.execute("DELETE FROM document_chunks WHERE document_id = %s", (document["id"],))
            conn.executemany(
                """
                INSERT INTO document_chunks
                    (document_id, chunk_index, content, char_count, embedding)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (document["id"], index, chunk, len(chunk), embedding)
                    for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
                ],
            )

    return IngestionResult(
        document_id=str(document["id"]),
        title=document["title"],
        filename=document["filename"],
        sha256=document["sha256"],
        chunk_count=len(chunks),
    )


def ingest_text(
    *,
    text: str,
    title: str | None = None,
    source_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    settings: Settings | None = None,
    gemini: GeminiService | None = None,
) -> IngestionResult:
    clean_text = text.strip()

    if not clean_text:
        raise ValueError("Knowledge text cannot be empty.")

    settings = settings or get_settings()
    gemini = gemini or GeminiService(settings)
    metadata = metadata or {}

    chunks = chunk_text(
        clean_text,
        chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars,
    )
    if not chunks:
        raise ValueError("Knowledge text did not produce any chunks.")

    embeddings = gemini.embed_documents(chunks)
    filename = source_id or title or "knowledge-text"
    text_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
    stored_metadata = {"source_type": "text", **metadata}

    with get_pool(settings).connection() as conn:
        with conn.transaction():
            document = conn.execute(
                """
                INSERT INTO documents (title, filename, content_type, sha256, metadata)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (sha256) DO UPDATE
                SET title = EXCLUDED.title,
                    filename = EXCLUDED.filename,
                    content_type = EXCLUDED.content_type,
                    metadata = EXCLUDED.metadata
                RETURNING id, title, filename, sha256
                """,
                (
                    title,
                    filename,
                    "text/plain",
                    text_hash,
                    Jsonb(stored_metadata),
                ),
            ).fetchone()

            conn.execute("DELETE FROM document_chunks WHERE document_id = %s", (document["id"],))
            conn.executemany(
                """
                INSERT INTO document_chunks
                    (document_id, chunk_index, content, char_count, embedding)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (document["id"], index, chunk, len(chunk), embedding)
                    for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
                ],
            )

    return IngestionResult(
        document_id=str(document["id"]),
        title=document["title"],
        filename=document["filename"],
        sha256=document["sha256"],
        chunk_count=len(chunks),
    )


def extract_text(file_bytes: bytes, filename: str, content_type: str | None = None) -> str:
    suffix = Path(filename).suffix.lower()
    content_type = _normalize_content_type(filename, content_type)

    if suffix not in SUPPORTED_EXTENSIONS and content_type not in SUPPORTED_CONTENT_TYPES:
        raise ValueError("Only PDF, TXT, and Markdown uploads are supported.")

    if content_type == "application/pdf" or suffix == ".pdf":
        return _extract_pdf_text(file_bytes)

    return _decode_text(file_bytes)


def chunk_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    normalized = "\n".join(line.strip() for line in text.splitlines())
    paragraphs = [paragraph.strip() for paragraph in normalized.split("\n\n") if paragraph.strip()]
    if not paragraphs:
        paragraphs = [normalized.strip()] if normalized.strip() else []

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_long_text(paragraph, chunk_size=chunk_size, overlap=overlap))
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            prefix = _overlap_prefix(current, overlap)
            current = f"{prefix}\n\n{paragraph}".strip() if prefix else paragraph

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk]


def _extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()


def _decode_text(file_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return file_bytes.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode text file.")


def _split_long_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    safe_overlap = min(max(overlap, 0), max(chunk_size - 1, 0))

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - safe_overlap

    return [chunk for chunk in chunks if chunk]


def _overlap_prefix(text: str, overlap: int) -> str:
    if overlap <= 0:
        return ""
    return text[-overlap:].strip()


def _normalize_content_type(filename: str, content_type: str | None) -> str:
    if content_type and content_type != "application/octet-stream":
        return content_type.split(";")[0].strip().lower()

    guessed_type, _ = mimetypes.guess_type(filename)
    return guessed_type or "application/octet-stream"
