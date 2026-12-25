"""Clinic protocol knowledge base (M10).

Revision ID: 0031
Revises: 0030
Create Date: 2026-12-26

Hand-written so the reviewed SQL is the SQL that runs. Mirrors
src/knowledge/models.py; the row-level-security policy and the grant are not
model metadata.

`clinic_protocols` holds a clinic's own protocol wording per topic, one row per
`(clinic_id, topic)`. `content` is plain text, not encrypted: it is the clinic's
own policy, shown to every patient, not patient data. It still lives behind
row-level security so one clinic cannot read another's.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0031"
down_revision: str | None = "0030"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def _runtime_role() -> str:
    role = get_settings().app_db_user
    if not _IDENTIFIER.match(role):
        raise ValueError(f"APP_DB_USER is not a plain SQL identifier: {role!r}")
    return role


def upgrade() -> None:
    role = _runtime_role()

    op.create_table(
        "clinic_protocols",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("topic", sa.String(12), nullable=False),
        sa.Column("title", sa.String(120), nullable=False),
        sa.Column("content", sa.String(200), nullable=False),
        sa.Column("active", sa.Boolean(), server_default="true", nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("clinic_id", "topic", name="uq_clinic_protocols_clinic_id_topic"),
        sa.CheckConstraint("topic IN ('confirmation')", name="clinic_protocols_topic_valid"),
        schema="app",
    )
    op.create_index(
        "ix_clinic_protocols_clinic_id", "clinic_protocols", ["clinic_id"], schema="app"
    )

    op.execute("ALTER TABLE app.clinic_protocols ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY clinic_isolation ON app.clinic_protocols
        FOR ALL TO "{role}"
        USING (clinic_id = app.current_clinic())
        WITH CHECK (clinic_id = app.current_clinic())
        """
    )
    op.execute(f'GRANT SELECT, INSERT, UPDATE, DELETE ON app.clinic_protocols TO "{role}"')


def downgrade() -> None:
    op.drop_table("clinic_protocols", schema="app")
