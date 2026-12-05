"""Headings and their anchors."""

from rag.ingest.markdown import anchor, find_headings, heading_path_at, split_code_fences

BODY = """# Extração do café

## Moagem

Média.

```bash
# not a heading
```

### Prensa francesa

Grossa.

## Fusão RRF
"""


def test_anchor_is_lowercase_ascii_with_hyphens() -> None:
    assert anchor("Fusão RRF") == "fusao-rrf"
    assert anchor("  Quanto guardar?  ") == "quanto-guardar"


def test_headings_are_found_with_level_and_offset_outside_code_fences() -> None:
    headings = find_headings(BODY)

    assert [(h.level, h.text) for h in headings] == [
        (1, "Extração do café"),
        (2, "Moagem"),
        (3, "Prensa francesa"),
        (2, "Fusão RRF"),
    ]
    assert BODY[headings[1].offset :].startswith("## Moagem")


def test_heading_path_lists_the_enclosing_headings_at_an_offset() -> None:
    headings = find_headings(BODY)

    assert heading_path_at(headings, BODY.index("Grossa")) == [
        "Extração do café",
        "Moagem",
        "Prensa francesa",
    ]
    assert heading_path_at(headings, BODY.index("## Fusão")) == ["Extração do café", "Fusão RRF"]
    assert heading_path_at(headings, 0) == ["Extração do café"]
    assert heading_path_at([], 10) == []


def test_code_fences_are_split_from_the_prose_around_them() -> None:
    body = "Antes\n```\n# código\n```\nDepois"

    assert split_code_fences(body) == [
        ("Antes\n", False),
        ("```\n# código\n```\n", True),
        ("Depois", False),
    ]
