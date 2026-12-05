"""Add tags and links to documents.

Phase 2 reads Obsidian metadata: the note's tags (frontmatter and inline #tags) and
the notes its [[wikilinks]] point to. Existing rows get empty arrays; run
``rag ingest --full`` to fill them.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-05
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    for column in ("tags", "links"):
        op.add_column(
            "documents",
            sa.Column(
                column,
                postgresql.ARRAY(sa.Text()),
                server_default=sa.text("'{}'"),
                nullable=False,
            ),
        )


def downgrade() -> None:
    op.drop_column("documents", "links")
    op.drop_column("documents", "tags")
