"""Find the Markdown notes under a corpus folder.

Hidden folders (``.obsidian``, ``.trash``, ``.git``) are always skipped. A
``.ragignore`` file at the corpus root, with ``.gitignore`` syntax, excludes more.
"""

from pathlib import Path

import pathspec

IGNORE_FILE = ".ragignore"


def find_notes(root: Path) -> list[str]:
    """Return the paths of the notes to index, relative to ``root``, in sorted order."""
    ignored = _load_ignore_spec(root)
    notes = []
    for file in root.rglob("*.md"):
        relative = file.relative_to(root).as_posix()
        if _is_hidden(relative) or ignored.match_file(relative):
            continue
        notes.append(relative)
    return sorted(notes)


def _load_ignore_spec(root: Path) -> pathspec.GitIgnoreSpec:
    ignore_file = root / IGNORE_FILE
    lines = ignore_file.read_text(encoding="utf-8").splitlines() if ignore_file.exists() else []
    return pathspec.GitIgnoreSpec.from_lines(lines)


def _is_hidden(relative: str) -> bool:
    return any(part.startswith(".") for part in relative.split("/"))
