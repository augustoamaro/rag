"""Parsing one Markdown note into its title, metadata and body."""

import hashlib

import pytest

from rag.ingest.notes import parse_note

NOTE_WITH_FRONTMATTER = """---
tags: [cafe]
aliases: [coado]
---
# Extração do café

## Moagem

Moagem média para o coado.
"""


def test_frontmatter_is_read_and_removed_from_the_body() -> None:
    note = parse_note("cafe/extracao.md", NOTE_WITH_FRONTMATTER)

    assert note.frontmatter == {"tags": ["cafe"], "aliases": ["coado"]}
    assert note.body.startswith("# Extração do café")


def test_title_comes_from_the_first_level_one_heading() -> None:
    note = parse_note("cafe/extracao.md", NOTE_WITH_FRONTMATTER)

    assert note.title == "Extração do café"


def test_frontmatter_title_wins_over_the_heading() -> None:
    text = "---\ntitle: Café coado\n---\n# Extração do café\n"

    assert parse_note("cafe/extracao.md", text).title == "Café coado"


def test_title_falls_back_to_the_file_name() -> None:
    note = parse_note("corrida/treino-leve.md", "Só texto, sem título.\n")

    assert note.title == "treino-leve"
    assert note.frontmatter == {}


def test_content_hash_is_the_sha256_of_the_raw_text() -> None:
    note = parse_note("cafe/extracao.md", NOTE_WITH_FRONTMATTER)

    assert note.content_hash == hashlib.sha256(NOTE_WITH_FRONTMATTER.encode()).hexdigest()


def test_invalid_frontmatter_names_the_note() -> None:
    text = "---\ntags: [cafe\n---\n# Café\n"

    with pytest.raises(ValueError, match=r"cafe/extracao\.md"):
        parse_note("cafe/extracao.md", text)


def test_comment_inside_a_code_fence_is_not_the_title() -> None:
    text = "```python\n# setup\n```\n\n# Treino leve\n"

    assert parse_note("corrida/treino.md", text).title == "Treino leve"


def test_frontmatter_dates_become_iso_strings() -> None:
    text = "---\ncreated: 2026-11-20\nreviews: [2026-12-01]\n---\n# Café\n"

    note = parse_note("cafe/extracao.md", text)

    assert note.frontmatter == {"created": "2026-11-20", "reviews": ["2026-12-01"]}


def test_wikilinks_become_plain_text_and_are_kept_as_links() -> None:
    note = parse_note("ia/busca.md", "# Busca\n\nVer [[embeddings]] e [[reranking|o reranker]].")

    assert note.body == "# Busca\n\nVer embeddings e o reranker."
    assert note.links == ("embeddings", "reranking")


def test_tags_join_frontmatter_and_inline_tags() -> None:
    text = "---\ntags: [ia, busca]\n---\n# Busca\n\nRRF junta rankings. #fusao #ia"

    assert parse_note("ia/busca.md", text).tags == ("ia", "busca", "fusao")


def test_frontmatter_tags_may_be_a_single_string() -> None:
    text = '---\ntags: "ia, #busca"\n---\nTexto.'

    assert parse_note("ia/busca.md", text).tags == ("ia", "busca")
