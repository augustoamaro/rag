"""Turn text into vectors.

Retrieval code depends on the ``Embedder`` protocol, not on Ollama, so tests can use a
fake and the model can change without touching the rest of the pipeline.
"""

from collections.abc import Sequence
from typing import Protocol

from rag.db.models import EMBEDDING_DIMENSIONS

# Qwen3-Embedding is asymmetric: queries carry a task instruction, passages do not.
# The model card recommends writing the instruction in English, whatever the language.
QUERY_INSTRUCTION = (
    "Instruct: Given a question, retrieve passages from personal notes that answer it\nQuery:"
)


class Embedder(Protocol):
    """Embeds passages for the index and questions for search, into the same space."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class EmbeddingResponse(Protocol):
    embeddings: Sequence[Sequence[float]]


class EmbeddingClient(Protocol):
    """The part of ``ollama.AsyncClient`` this module uses."""

    async def embed(self, model: str, input: list[str]) -> EmbeddingResponse: ...


class OllamaEmbedder:
    """Embeds through a local Ollama server, ``batch_size`` texts per request."""

    def __init__(self, client: EmbeddingClient, model: str, batch_size: int = 32) -> None:
        self._client = client
        self._model = model
        self._batch_size = batch_size

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(await self._embed(list(texts[start : start + self._batch_size])))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        [vector] = await self._embed([f"{QUERY_INSTRUCTION}{text}"])
        return vector

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embed(model=self._model, input=texts)
        vectors = [list(vector) for vector in response.embeddings]
        for vector in vectors:
            if len(vector) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"{self._model} returned {len(vector)} dimensions; the index expects "
                    f"{EMBEDDING_DIMENSIONS}. Changing models needs a migration and a reindex."
                )
        return vectors
