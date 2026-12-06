"""Reciprocal Rank Fusion: merging rankings by position, not by score."""

import pytest

from rag.retrieve.fusion import RRF_K, reciprocal_rank_fusion
from rag.retrieve.hits import Hit


def _hits(*chunk_ids: int) -> list[Hit]:
    return [
        Hit(
            chunk_id=chunk_id,
            path=f"n{chunk_id}.md",
            title="",
            heading_path="",
            text="",
            rank=rank,
            score=100.0 / rank,
        )
        for rank, chunk_id in enumerate(chunk_ids, start=1)
    ]


def test_a_chunk_found_by_both_lists_beats_one_found_by_a_single_list() -> None:
    fused = reciprocal_rank_fusion({"dense": _hits(1, 2), "fts": _hits(3, 2)}, k=3)

    assert [hit.chunk_id for hit in fused] == [2, 1, 3]


def test_the_score_sums_one_over_k_plus_rank_from_each_list() -> None:
    fused = reciprocal_rank_fusion({"dense": _hits(1, 2), "fts": _hits(3, 2)}, k=3)

    assert fused[0].score == pytest.approx(2 / (RRF_K + 2))
    assert fused[1].score == pytest.approx(1 / (RRF_K + 1))


def test_each_hit_records_its_rank_in_every_list_and_after_fusion() -> None:
    fused = reciprocal_rank_fusion({"dense": _hits(1, 2), "fts": _hits(3, 2)}, k=3)

    assert [hit.ranks for hit in fused] == [
        {"dense": 2, "fts": 2, "rrf": 1},
        {"dense": 1, "rrf": 2},
        {"fts": 1, "rrf": 3},
    ]


def test_fused_hits_are_cut_to_k_and_ranked_from_one() -> None:
    fused = reciprocal_rank_fusion({"dense": _hits(1, 2, 3), "fts": _hits(4, 5, 6)}, k=4)

    assert [hit.rank for hit in fused] == [1, 2, 3, 4]


def test_an_empty_list_leaves_the_other_ranking_as_it_was() -> None:
    fused = reciprocal_rank_fusion({"dense": _hits(7, 8, 9), "fts": []}, k=3)

    assert [hit.chunk_id for hit in fused] == [7, 8, 9]
