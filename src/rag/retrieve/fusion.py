"""Reciprocal Rank Fusion: merge rankings from different retrievers.

A cosine similarity and a ts_rank_cd score live on different scales, so adding them
would mean calibrating one against the other. RRF ignores the scores and uses only
the positions: each list adds ``1 / (RRF_K + rank)`` to a chunk's score. A chunk
that both retrievers place reasonably high beats one that only a single list liked.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from rag.retrieve.hits import Hit

# From the original paper (Cormack et al., 2009). A larger constant flattens the gap
# between first and tenth place, so no single list can dominate with one top hit.
RRF_K = 60


def reciprocal_rank_fusion(rankings: Mapping[str, Sequence[Hit]], k: int) -> list[Hit]:
    """Merge the named rankings into one of up to ``k`` hits, best first.

    Each fused hit keeps its rank in every list that found it, plus its fused rank
    as ``"rrf"`` (``Hit.ranks``), so a later reranker can show where it moved from.
    Ties go to the chunk with the better single rank, then to the lower chunk id.
    """
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    hits: dict[int, Hit] = {}
    for name, ranking in rankings.items():
        for hit in ranking:
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1 / (RRF_K + hit.rank)
            ranks.setdefault(hit.chunk_id, {})[name] = hit.rank
            hits.setdefault(hit.chunk_id, hit)

    order = sorted(scores, key=lambda id_: (-scores[id_], min(ranks[id_].values()), id_))
    return [
        replace(
            hits[chunk_id],
            rank=position,
            score=scores[chunk_id],
            ranks={**ranks[chunk_id], "rrf": position},
        )
        for position, chunk_id in enumerate(order[:k], start=1)
    ]
