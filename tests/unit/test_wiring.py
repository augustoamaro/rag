"""Building the chunker the settings ask for."""

from rag.config import Settings
from rag.wiring import make_chunker

DATABASE_URL = "postgresql+asyncpg://rag:rag@localhost:5432/rag"
BODY = (
    "## Moagem\n\n" + " ".join(["média"] * 150) + "\n\n## Amargor\n\n" + " ".join(["amargo"] * 150)
)


def _settings(**values: object) -> Settings:
    return Settings(_env_file=None, database_url=DATABASE_URL, **values)


def test_headings_is_the_default_chunker() -> None:
    chunks = make_chunker(_settings())(BODY)

    assert [chunk.heading_path for chunk in chunks] == [("Moagem",), ("Amargor",)]


def test_fixed_chunker_cuts_windows_of_the_configured_size() -> None:
    chunker = make_chunker(_settings(chunker="fixed", chunk_tokens=100, chunk_overlap_tokens=0))

    assert [chunk.token_count for chunk in chunker(BODY)] == [100, 100, 100, 6]


def test_heading_chunker_uses_the_configured_limits() -> None:
    chunks = make_chunker(_settings(section_max_tokens=100))(BODY)

    assert [chunk.heading_path for chunk in chunks] == [
        ("Moagem",),
        ("Moagem",),
        ("Amargor",),
        ("Amargor",),
    ]
    assert all(chunk.token_count <= 100 for chunk in chunks)
