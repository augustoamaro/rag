"""SQLAlchemy models for the notes index.

A ``Document`` is one Markdown note; a ``Chunk`` is a passage of it, with the
embedding used for vector search. The tables themselves are created by Alembic
migrations, never by ``create_all``.
"""

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Set by the embedding model (qwen3-embedding:0.6b). Changing it needs a migration and a reindex.
EMBEDDING_DIMENSIONS = 1024

# The words of a chunk for full-text search, weighted by where they appear: headings
# count most (A), then the Phase 5 context (B), then the text (C). Postgres computes
# it on every write. The configuration ``pt_unaccent`` comes from migration 0003.
TSV_EXPRESSION = (
    "setweight(to_tsvector('pt_unaccent'::regconfig, heading_path), 'A') || "
    "setweight(to_tsvector('pt_unaccent'::regconfig, coalesce(context, '')), 'B') || "
    "setweight(to_tsvector('pt_unaccent'::regconfig, text), 'C')"
)


class Base(DeclarativeBase):
    """Declarative base: plain ``str`` maps to TEXT and ``datetime`` to TIMESTAMPTZ."""

    type_annotation_map = {  # noqa: RUF012 - SQLAlchemy reads this class attribute
        str: Text,
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB,
    }


class Document(Base):
    """One Markdown note, identified by its path relative to the corpus root."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    path: Mapped[str] = mapped_column(unique=True)
    title: Mapped[str]
    content_hash: Mapped[str]
    frontmatter: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # From the frontmatter and inline #tags, and the notes its [[wikilinks]] point to.
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    links: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    modified_at: Mapped[datetime]
    indexed_at: Mapped[datetime] = mapped_column(server_default=func.now())

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Chunk.position",
    )


class Chunk(Base):
    """A passage of a document: the unit that is searched, ranked and cited."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "position"),
        Index("chunks_tsv_gin", "tsv", postgresql_using="gin"),
        Index(
            "chunks_emb_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    position: Mapped[int]
    heading_path: Mapped[str]
    text: Mapped[str]
    context: Mapped[str | None]
    token_count: Mapped[int]
    content_hash: Mapped[str]
    embedding: Mapped[list[float] | None] = mapped_column(VECTOR(EMBEDDING_DIMENSIONS))
    # Deferred: only keyword search reads it, and it does so in SQL.
    tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed(TSV_EXPRESSION, persisted=True), deferred=True
    )

    document: Mapped[Document] = relationship(back_populates="chunks")
