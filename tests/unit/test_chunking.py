"""Chunking: fixed-size windows (Phase 1) and sections by heading (Phase 2)."""

from itertools import pairwise

import pytest

from rag.ingest.chunking import chunk_by_headings, chunk_fixed, count_tokens


def _words(count: int) -> str:
    return " ".join(f"w{i}" for i in range(count))


def test_tokens_are_words_and_punctuation_marks() -> None:
    assert count_tokens("Moa mais grosso, a 92 graus.") == 8


def test_short_body_becomes_one_chunk() -> None:
    chunks = chunk_fixed("# Café\n\nMoagem média.", size=500, overlap=75)

    assert len(chunks) == 1
    assert chunks[0].position == 0
    assert chunks[0].text == "# Café\n\nMoagem média."


def test_long_body_is_split_into_overlapping_windows() -> None:
    chunks = chunk_fixed(_words(25), size=10, overlap=2)

    assert [chunk.text for chunk in chunks] == [
        _words(10),
        " ".join(f"w{i}" for i in range(8, 18)),
        " ".join(f"w{i}" for i in range(16, 25)),
    ]
    assert [chunk.position for chunk in chunks] == [0, 1, 2]
    assert [chunk.token_count for chunk in chunks] == [10, 10, 9]


def test_chunk_text_keeps_the_original_formatting() -> None:
    body = "# Café\n\n- moagem média\n- água a 92 °C\n"

    assert chunk_fixed(body, size=500, overlap=0)[0].text == body.strip()


def test_each_chunk_knows_the_headings_where_it_starts() -> None:
    body = "# Café\n\n## Moagem\n\n" + _words(12) + "\n\n## Amargor\n\n" + _words(12)

    chunks = chunk_fixed(body, size=10, overlap=0)

    assert chunks[0].heading_path == ("Café",)
    assert chunks[1].heading_path == ("Café", "Moagem")
    assert chunks[-1].heading_path == ("Café", "Amargor")


def test_blank_body_has_no_chunks() -> None:
    assert chunk_fixed("  \n\n", size=10, overlap=2) == []


def test_overlap_must_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_fixed(_words(5), size=10, overlap=10)


# --- heading-based chunking (Phase 2) -------------------------------------------------


def _section(title: str, words: int, level: int = 2) -> str:
    return f"{'#' * level} {title}\n\n{_words(words)}\n\n"


def _headings(body: str, max_tokens: int = 800, min_tokens: int = 0) -> list[tuple[str, ...]]:
    return [c.heading_path for c in chunk_by_headings(body, max_tokens, min_tokens)]


def test_each_section_becomes_a_chunk_with_its_heading_path() -> None:
    body = "# Café\n\n" + _section("Moagem", 30) + _section("Amargor", 30)

    chunks = chunk_by_headings(body, max_tokens=800, min_tokens=0)

    assert [c.heading_path for c in chunks] == [
        ("Café",),
        ("Café", "Moagem"),
        ("Café", "Amargor"),
    ]
    assert chunks[1].text == "## Moagem\n\n" + _words(30)
    assert [c.position for c in chunks] == [0, 1, 2]
    assert chunks[1].token_count == count_tokens(chunks[1].text)


def test_level_four_headings_stay_inside_their_section() -> None:
    body = _section("Moagem", 5) + _section("Prensa", 5, level=3) + _section("Detalhe", 5, level=4)

    assert _headings(body) == [("Moagem",), ("Moagem", "Prensa")]


def test_text_before_the_first_heading_is_its_own_chunk() -> None:
    assert _headings("Intro solta.\n\n" + _section("Moagem", 5)) == [(), ("Moagem",)]


def test_a_short_section_merges_with_the_next_one() -> None:
    body = "# Café\n\nIntro curta.\n\n" + _section("Moagem", 5) + _section("Amargor", 200)

    chunks = chunk_by_headings(body, max_tokens=800, min_tokens=100)

    assert [c.heading_path for c in chunks] == [("Café",)]
    assert "## Moagem" in chunks[0].text and "## Amargor" in chunks[0].text


def test_a_short_last_section_joins_the_one_before() -> None:
    body = "# Café\n\n" + _section("Moagem", 200) + _section("Acidez", 5)

    chunks = chunk_by_headings(body, max_tokens=800, min_tokens=100)

    assert [c.heading_path for c in chunks] == [("Café",)]
    assert chunks[0].text.endswith(_words(5))


def test_a_short_section_stays_in_its_own_branch() -> None:
    body = _section("A", 200) + _section("A1", 5, level=3) + _section("B", 200)

    assert _headings(body, min_tokens=100) == [("A",), ("B",)]


def test_merging_stops_before_the_chunk_would_be_too_long() -> None:
    body = _section("Curta", 5) + _section("Longa", 115)

    assert _headings(body, max_tokens=120, min_tokens=50) == [("Curta",), ("Longa",)]


def test_a_long_section_is_split_on_paragraphs_with_overlap() -> None:
    paragraphs = [" ".join(f"p{p}w{i}" for i in range(25)) for p in range(20)]
    body = "## Longa\n\n" + "\n\n".join(paragraphs)

    chunks = chunk_by_headings(body, max_tokens=200, min_tokens=0)

    assert len(chunks) > 1
    assert all(c.token_count <= 200 for c in chunks)
    assert all(c.heading_path == ("Longa",) for c in chunks)
    for previous, current in pairwise(chunks):
        heading, repeated, *_ = current.text.split("\n\n")
        assert heading == "## Longa"
        assert repeated == previous.text.split("\n\n")[-1]


def test_every_piece_of_a_split_section_starts_with_its_heading() -> None:
    body = _section("Moagem", 150) + _section("Amargor", 150)

    chunks = chunk_by_headings(body, max_tokens=100, min_tokens=100)

    assert [c.heading_path for c in chunks] == [("Moagem",)] * 2 + [("Amargor",)] * 2
    assert all(c.text.startswith(f"## {c.heading_path[-1]}\n\n") for c in chunks)
    assert all(c.token_count <= 100 for c in chunks)


def test_a_paragraph_longer_than_the_limit_is_cut_into_windows() -> None:
    chunks = chunk_by_headings(_words(250), max_tokens=100, min_tokens=0)

    assert len(chunks) == 3
    assert all(c.token_count <= 100 for c in chunks)


def test_blank_body_has_no_heading_chunks() -> None:
    assert chunk_by_headings("\n\n", max_tokens=800, min_tokens=100) == []
