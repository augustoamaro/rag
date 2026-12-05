"""Finding the notes to index under a corpus folder."""

from pathlib import Path

from rag.ingest.discovery import find_notes


def _write(root: Path, relative: str, text: str = "# Nota\n") -> None:
    file = root / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")


def test_markdown_files_are_found_recursively_in_sorted_order(tmp_path: Path) -> None:
    _write(tmp_path, "b.md")
    _write(tmp_path, "a/z.md")
    _write(tmp_path, "a/image.png")

    assert find_notes(tmp_path) == ["a/z.md", "b.md"]


def test_hidden_folders_are_skipped(tmp_path: Path) -> None:
    _write(tmp_path, ".obsidian/workspace.md")
    _write(tmp_path, ".trash/old.md")
    _write(tmp_path, "keep.md")

    assert find_notes(tmp_path) == ["keep.md"]


def test_ragignore_patterns_are_applied(tmp_path: Path) -> None:
    _write(tmp_path, ".ragignore", "templates/\n*.excalidraw.md\n")
    _write(tmp_path, "templates/daily.md")
    _write(tmp_path, "drawing.excalidraw.md")
    _write(tmp_path, "keep.md")

    assert find_notes(tmp_path) == ["keep.md"]
