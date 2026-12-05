"""Parse one Markdown note into its title, frontmatter and body.

Pure functions: the caller reads the file and passes its text in.
"""

import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import PurePosixPath
from typing import Any

import yaml

from rag.ingest.markdown import find_headings

# Obsidian frontmatter: a YAML block between two "---" lines at the very top.
FRONTMATTER = re.compile(r"\A---\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)


@dataclass(frozen=True)
class Note:
    """A note as it will be stored: ``path`` is relative to its corpus root."""

    path: str
    title: str
    frontmatter: dict[str, Any]
    body: str
    content_hash: str


def parse_note(path: str, text: str) -> Note:
    """Split ``text`` into frontmatter and body and work out the note's title."""
    frontmatter, body = _split_frontmatter(path, text)
    return Note(
        path=path,
        title=_title(path, frontmatter, body),
        frontmatter=frontmatter,
        body=body,
        content_hash=hashlib.sha256(text.encode()).hexdigest(),
    )


def _split_frontmatter(path: str, text: str) -> tuple[dict[str, Any], str]:
    match = FRONTMATTER.match(text)
    if match is None:
        return {}, text

    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML frontmatter ({error})") from error

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: frontmatter must be a YAML mapping")
    return _json_safe(data), text[match.end() :]


def _json_safe(value: Any) -> Any:
    """YAML reads ``2026-11-20`` as a date; store it as the ISO string so it fits JSONB."""
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _title(path: str, frontmatter: dict[str, Any], body: str) -> str:
    """Frontmatter ``title``, else the first ``# heading``, else the file name."""
    if isinstance(frontmatter.get("title"), str) and frontmatter["title"].strip():
        return frontmatter["title"].strip()
    level_one = next((h for h in find_headings(body) if h.level == 1), None)
    if level_one is not None:
        return level_one.text
    return PurePosixPath(path).stem
