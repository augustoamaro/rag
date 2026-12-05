"""The Ollama embedder: batching, the query instruction and the dimension check."""

from dataclasses import dataclass, field

import pytest

from rag.db.models import EMBEDDING_DIMENSIONS
from rag.index.embed import QUERY_INSTRUCTION, OllamaEmbedder


@dataclass
class _EmbedResponse:
    embeddings: list[list[float]]


@dataclass
class _RecordingClient:
    """Stands in for ``ollama.AsyncClient``: records each call, returns unit vectors."""

    dimensions: int = EMBEDDING_DIMENSIONS
    calls: list[list[str]] = field(default_factory=list)

    async def embed(self, model: str, input: list[str]) -> _EmbedResponse:
        self.calls.append(list(input))
        return _EmbedResponse([[1.0] + [0.0] * (self.dimensions - 1) for _ in input])


async def test_documents_are_embedded_in_batches_without_instruction() -> None:
    client = _RecordingClient()
    embedder = OllamaEmbedder(client, model="qwen3-embedding:0.6b", batch_size=2)

    vectors = await embedder.embed_documents(["a", "b", "c"])

    assert client.calls == [["a", "b"], ["c"]]
    assert len(vectors) == 3


async def test_query_carries_the_retrieval_instruction() -> None:
    client = _RecordingClient()
    embedder = OllamaEmbedder(client, model="qwen3-embedding:0.6b")

    await embedder.embed_query("Como deixar o café menos amargo?")

    assert client.calls == [[f"{QUERY_INSTRUCTION}Como deixar o café menos amargo?"]]


async def test_wrong_dimensions_fail_loudly() -> None:
    embedder = OllamaEmbedder(_RecordingClient(dimensions=768), model="other-model")

    with pytest.raises(ValueError, match="768"):
        await embedder.embed_query("café")
