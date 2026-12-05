"""Add full-text search to chunks.

``pt_unaccent`` is Postgres's Portuguese configuration with accents stripped first,
so "atencao" matches "atenção" and "atenções". Each chunk gets a generated
``tsvector`` weighted by where the words are (headings A, context B, text C) and a
GIN index over it. Being generated, it stays in step with the text on every write.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Kept in step with Chunk.tsv in rag/db/models.py.
TSV_EXPRESSION = (
    "setweight(to_tsvector('pt_unaccent'::regconfig, heading_path), 'A') || "
    "setweight(to_tsvector('pt_unaccent'::regconfig, coalesce(context, '')), 'B') || "
    "setweight(to_tsvector('pt_unaccent'::regconfig, text), 'C')"
)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS unaccent")
    op.execute("CREATE TEXT SEARCH CONFIGURATION pt_unaccent (COPY = portuguese)")
    op.execute(
        "ALTER TEXT SEARCH CONFIGURATION pt_unaccent "
        "ALTER MAPPING FOR hword, hword_part, word WITH unaccent, portuguese_stem"
    )
    op.add_column(
        "chunks",
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed(TSV_EXPRESSION, persisted=True),
            nullable=False,
        ),
    )
    op.create_index("chunks_tsv_gin", "chunks", ["tsv"], postgresql_using="gin")


def downgrade() -> None:
    op.drop_index("chunks_tsv_gin", table_name="chunks")
    op.drop_column("chunks", "tsv")
    op.execute("DROP TEXT SEARCH CONFIGURATION pt_unaccent")
    op.execute("DROP EXTENSION IF EXISTS unaccent")
