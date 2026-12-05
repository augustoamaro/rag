"""Retrieval metrics against the golden set's expected sources."""

import pytest

from rag.evaluation.metrics import covered_sources, hit_at_k, recall_at_k, reciprocal_rank
from rag.retrieve.dense import Hit

A, B, C = "cafe/extracao.md#amargor", "cafe/extracao.md#moagem", "ia/embeddings.md#limites"


def test_a_chunk_covers_its_starting_heading_and_every_heading_inside_it() -> None:
    hit = Hit(
        1,
        "cafe/extracao.md",
        "Extração do café",
        "Extração do café > Moagem",
        "Média.\n\n## Amargor\n\nMoa mais grosso.\n\n### Água quente\n",
        1,
        0.5,
    )

    assert covered_sources(hit) == {
        "cafe/extracao.md#moagem",
        "cafe/extracao.md#amargor",
        "cafe/extracao.md#agua-quente",
    }


def test_hit_at_k_is_one_when_any_expected_source_is_in_the_top_k() -> None:
    ranked = [{C}, {B}, {A}]

    assert hit_at_k(ranked, {A}, k=3) == 1.0
    assert hit_at_k(ranked, {A}, k=2) == 0.0


def test_recall_at_k_is_the_share_of_expected_sources_found() -> None:
    ranked = [{A}, {C}]

    assert recall_at_k(ranked, {A, B}, k=10) == 0.5
    assert recall_at_k(ranked, {A, C}, k=1) == 0.5


def test_reciprocal_rank_uses_the_first_relevant_position() -> None:
    ranked = [{C}, {B, A}, {A}]

    assert reciprocal_rank(ranked, {A}, k=10) == pytest.approx(1 / 2)
    assert reciprocal_rank(ranked, {A}, k=1) == 0.0
