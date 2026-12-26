"""Encrypt what a patient answers to a wellness check-in.

Revision ID: 0032
Revises: 0031
Create Date: 2026-12-26

The reply was stored as plain text inside `escalations.context`, and it may say how the
patient is. It moves to a column of its own, as ciphertext like every other identifier.

Adds a column and leaves `context` in place, so the previous release keeps working. The old
values stay in dead rows until PostgreSQL vacuums them, and in backups taken before this.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.crypto import decrypt, encrypt

revision: str = "0032"
down_revision: str | None = "0031"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("escalations", sa.Column("patient_reply", sa.LargeBinary()), schema="app")
    connection = op.get_bind()
    rows = connection.execute(
        sa.text(
            "SELECT id, context ->> 'reply' FROM app.escalations"
            " WHERE reason = 'wellness_reply' AND context ->> 'reply' IS NOT NULL"
        )
    ).all()
    if rows:
        connection.execute(
            sa.text(
                "UPDATE app.escalations"
                " SET patient_reply = :reply, context = context - 'reply' WHERE id = :id"
            ),
            [{"id": row_id, "reply": encrypt(reply)} for row_id, reply in rows],
        )


def downgrade() -> None:
    connection = op.get_bind()
    rows = connection.execute(
        sa.text("SELECT id, patient_reply FROM app.escalations WHERE patient_reply IS NOT NULL")
    ).all()
    if rows:
        connection.execute(
            sa.text(
                "UPDATE app.escalations SET context ="
                " context || jsonb_build_object('reply', CAST(:reply AS text)) WHERE id = :id"
            ),
            [{"id": row_id, "reply": decrypt(bytes(reply))} for row_id, reply in rows],
        )
    op.drop_column("escalations", "patient_reply", schema="app")
