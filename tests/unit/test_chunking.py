"""Fixed-size chunking with overlap (Phase 1)."""

import pytest

from rag.ingest.chunking import chunk_fixed, count_tokens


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
