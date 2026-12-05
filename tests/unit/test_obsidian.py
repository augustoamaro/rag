"""Obsidian syntax: wikilinks become plain text, links and tags become metadata."""

from rag.ingest.obsidian import find_tags, replace_wikilinks


def test_wikilink_becomes_the_note_name() -> None:
    text, links = replace_wikilinks("Ver também [[embeddings]].")

    assert text == "Ver também embeddings."
    assert links == ["embeddings"]


def test_aliased_wikilink_becomes_its_alias() -> None:
    text, links = replace_wikilinks("Ver [[reranking|o reranker]].")

    assert text == "Ver o reranker."
    assert links == ["reranking"]


def test_link_to_a_heading_reads_as_note_and_heading() -> None:
    text, links = replace_wikilinks("Ver [[busca-hibrida#Fusão RRF]] e [[#Moagem]].")

    assert text == "Ver busca-hibrida > Fusão RRF e Moagem."
    assert links == ["busca-hibrida"]


def test_embeds_are_dropped() -> None:
    text, links = replace_wikilinks("Antes\n![[diagrama.png]]\nDepois")

    assert text == "Antes\n\nDepois"
    assert links == []


def test_links_are_listed_once_in_order_of_appearance() -> None:
    _, links = replace_wikilinks("[[b]] [[a]] [[b|B]] [[pasta/c.md]]")

    assert links == ["b", "a", "pasta/c"]


def test_wikilinks_inside_code_fences_are_left_alone() -> None:
    body = "```\n[[not a link]]\n```\n[[link]]"

    text, links = replace_wikilinks(body)

    assert text == "```\n[[not a link]]\n```\nlink"
    assert links == ["link"]


def test_inline_tags_are_found_without_the_hash() -> None:
    assert find_tags("Treino leve. #corrida #saude/sono\n#fusao") == [
        "corrida",
        "saude/sono",
        "fusao",
    ]


def test_headings_numbers_and_url_fragments_are_not_tags() -> None:
    body = "# Título\n## Seção\nVolta #3 em https://example.com/page#section e C#."

    assert find_tags(body) == []


def test_tags_inside_code_fences_are_ignored() -> None:
    assert find_tags("```python\nx = 1  #comentario\n```\n#real") == ["real"]
