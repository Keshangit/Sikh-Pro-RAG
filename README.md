# Sikh Pro RAG API

FastAPI backend for a RAG API/AI engine. It accepts Sikh/Sikhism knowledge from another backend or document uploads, stores Gemini embeddings in Railway Postgres with pgvector, and answers questions as JSON.

## Stack

- FastAPI for the HTTP API
- Gemini `gemini-embedding-2` for document and query embeddings
- Gemini `gemini-2.5-flash` for grounded answer generation
- Railway Postgres pgvector for document chunks and vector search

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install ".[dev]"
cp .env.example .env
```

Update `.env` with your real `DATABASE_URL`, `GEMINI_API_KEY`, and `API_KEY`.

Start the API:

```bash
uvicorn app.main:app --reload
```

The app initializes `app/schema.sql` on startup. Your Postgres database must have pgvector installed.

## API

### Health

```bash
curl http://localhost:8000/health
```

### Upload A Document

Supported formats are PDF, TXT, and Markdown.

```bash
curl -X POST http://localhost:8000/documents/upload \
  -H "X-API-Key: $API_KEY" \
  -F "file=@./sample.md" \
  -F "title=Sample Sikhism Notes" \
  -F "tags=sikh,gurbani"
```

Example response:

```json
{
  "document_id": "7b6c4e0d-4d83-48d8-9e86-2e7a024ac81f",
  "title": "Sample Sikhism Notes",
  "filename": "sample.md",
  "sha256": "abc123...",
  "chunk_count": 8
}
```

### Feed Knowledge From Another Backend

Use this endpoint when your main backend already has the text and wants to feed this RAG engine directly.

```bash
curl -X POST http://localhost:8000/knowledge \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "title": "Seva Notes",
    "source_id": "cms:sikhism:seva",
    "content": "Seva means selfless service...",
    "metadata": {
      "category": "sikhism",
      "language": "en"
    }
  }'
```

Example response:

```json
{
  "document_id": "7b6c4e0d-4d83-48d8-9e86-2e7a024ac81f",
  "title": "Seva Notes",
  "filename": "cms:sikhism:seva",
  "sha256": "abc123...",
  "chunk_count": 1
}
```

### Ask A Question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"question":"What does the uploaded document say about seva?","top_k":5}'
```

Example response:

```json
{
  "answer": "The uploaded document describes seva as selfless service...",
  "sources": [
    {
      "document_id": "7b6c4e0d-4d83-48d8-9e86-2e7a024ac81f",
      "chunk_id": "0a7f4d0c-e15a-4f8f-8a9e-8de1495d271c",
      "title": "Sample Sikhism Notes",
      "filename": "sample.md",
      "chunk_index": 2,
      "similarity": 0.8123,
      "snippet": "Seva means selfless service..."
    }
  ],
  "confidence": 0.86,
  "model": "gemini-2.5-flash"
}
```

## Railway Deployment

1. Create a Railway project for this repository.
2. Add a Postgres service using Railway's pgvector template, not the standard Postgres service.
3. Set these environment variables on the FastAPI service:
   - `DATABASE_URL`
   - `GEMINI_API_KEY`
   - `API_KEY`
   - `GEMINI_EMBEDDING_MODEL`
   - `GEMINI_GENERATION_MODEL`
4. Deploy the app using the included `Dockerfile`.
5. Open `/health` after deploy and confirm `database` is `true`.

The backend does not need persistent upload storage for the MVP. Uploaded files are processed immediately, and extracted chunks plus embeddings are stored in Postgres.

## Notes

- Use the same embedding model and dimensions for all documents. If either changes, re-upload documents so embeddings live in one compatible vector space.
- `API_KEY` is a simple shared secret for the MVP. For production mobile apps, replace or layer this with user auth, rate limits, and admin-only upload authorization.
- The answer model is prompted to answer only from uploaded context. If the uploaded documents do not contain enough information, it should say so instead of guessing.
