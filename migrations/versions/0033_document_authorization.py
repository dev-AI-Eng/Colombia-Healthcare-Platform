"""Whether staff confirmed the authorization for a scanned record when uploading it.

Revision ID: 0033
Revises: 0032
Create Date: 2026-12-26

A page is uploaded before anybody knows whose it is, so the patient's own consent cannot be
looked up yet. Records uploaded before this were never asked about: they start as not
confirmed, and are not sent to the OCR provider until linked to a patient who consents.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0033"
down_revision: str | None = "0032"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("authorization_confirmed", sa.Boolean(), server_default="false", nullable=False),
        schema="app",
    )


def downgrade() -> None:
    op.drop_column("documents", "authorization_confirmed", schema="app")
