from app.services.ingestion import chunk_text, extract_text, ingest_text
from app.services.rag import _normalize_confidence


def test_extract_text_supports_markdown() -> None:
    text = extract_text(b"# Sikhism\n\nSeva means selfless service.", "notes.md", None)

    assert "Seva means selfless service" in text


def test_chunk_text_uses_overlap_for_long_text() -> None:
    text = "A" * 120 + "\n\n" + "B" * 120

    chunks = chunk_text(text, chunk_size=150, overlap=20)

    assert len(chunks) == 2
    assert chunks[1].startswith("A" * 20)
    assert "B" * 120 in chunks[1]


def test_confidence_is_clamped() -> None:
    assert _normalize_confidence("1.5") == 1.0
    assert _normalize_confidence("-0.5") == 0.0
    assert _normalize_confidence("bad") == 0.5


def test_ingest_text_rejects_empty_content() -> None:
    try:
        ingest_text(text="   ")
    except ValueError as exc:
        assert "cannot be empty" in str(exc)
    else:
        raise AssertionError("Expected empty knowledge text to be rejected.")
