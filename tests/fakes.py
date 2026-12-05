"""Test doubles for the pipeline's external services. Unit tests never touch the network."""

import math
import re
import unicodedata
import zlib
from collections.abc import Sequence

from rag.db.models import EMBEDDING_DIMENSIONS


class FakeEmbedder:
    """Deterministic bag-of-words vectors: texts that share words end up close.

    Each word adds to one dimension chosen by a stable hash. Crude, but enough for
    tests to predict which passage is nearest to a question.
    """

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [_bag_of_words(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return _bag_of_words(text)


def _bag_of_words(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIMENSIONS
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    for word in re.findall(r"[a-z0-9]{3,}", plain):
        vector[zlib.crc32(word.encode()) % EMBEDDING_DIMENSIONS] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]
