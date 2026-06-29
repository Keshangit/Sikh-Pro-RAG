import json
from typing import Any

from google import genai
from google.genai import types

from app.config import Settings, get_settings


class GeminiService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = genai.Client(api_key=self.settings.gemini_api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        contents = [
            "Represent this Sikhism document passage for retrieval:\n\n" + text
            for text in texts
        ]
        return self._embed(contents)

    def embed_query(self, question: str) -> list[float]:
        embeddings = self._embed([
            "Represent this question for retrieving relevant Sikhism document passages:\n\n"
            + question
        ])
        return embeddings[0]

    def generate_json(self, prompt: str) -> dict[str, Any]:
        response = self.client.models.generate_content(
            model=self.settings.gemini_generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        return _loads_json(response.text or "{}")

    def _embed(self, contents: list[str]) -> list[list[float]]:
        response = self.client.models.embed_content(
            model=self.settings.gemini_embedding_model,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=self.settings.embedding_dimensions,
            ),
        )

        embeddings = getattr(response, "embeddings", None)
        if embeddings is None:
            single_embedding = getattr(response, "embedding", None)
            embeddings = [single_embedding] if single_embedding is not None else []

        vectors: list[list[float]] = []
        for embedding in embeddings:
            values = getattr(embedding, "values", None)
            if values is None and isinstance(embedding, dict):
                values = embedding.get("values")
            if values is None:
                raise RuntimeError("Gemini embedding response did not include values.")
            vectors.append([float(value) for value in values])

        if len(vectors) != len(contents):
            raise RuntimeError("Gemini returned an unexpected number of embeddings.")

        return vectors


def _loads_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        cleaned = cleaned.removesuffix("```").strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Gemini response must be a JSON object.")
    return parsed
