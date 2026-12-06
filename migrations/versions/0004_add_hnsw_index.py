"""Add an HNSW index on chunk embeddings.

Until now every vector query compared the question with every chunk: exact, and
linear in the size of the index. HNSW is a layered graph of neighbours that finds
the nearest chunks in a few hops, almost always the same ones the exact search
finds. `rag eval --hnsw-recall` measures how often.

Built with pgvector's defaults (m = 16, ef_construction = 64).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-06
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "chunks_emb_hnsw",
        "chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("chunks_emb_hnsw", table_name="chunks")
