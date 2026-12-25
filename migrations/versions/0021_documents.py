"""Document management (M8): encrypted scanned records linked to patients by staff.

Revision ID: 0021
Revises: 0020
Create Date: 2026-12-25

Hand-written so the reviewed SQL is the SQL that runs. Mirrors
src/documents/models.py; the row-level-security policy and the grant are not
model metadata. `content_encrypted` and `ocr_text` are BYTEA holding AES-256-GCM
ciphertext, kept to the same standard as a cédula (ADR-09/ADR-10).

NUMBERING. Chains after M7's 0020. The Launch branch holds 0019-0026 from
M5/M11/M12; whichever feature branch merges into main after Launch renumbers, as
CLAUDE.md and test_migrations describe.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0021"
down_revision: str | None = "0020"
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
        "documents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("patient_id", sa.Uuid(), nullable=True),
        sa.Column("kind", sa.String(11), nullable=False),
        sa.Column("status", sa.String(9), server_default="uploaded", nullable=False),
        sa.Column("mime_type", sa.String(100), nullable=False),
        sa.Column("original_filename", sa.String(255), nullable=True),
        sa.Column("content_encrypted", sa.LargeBinary(), nullable=False),
        sa.Column("ocr_text", sa.LargeBinary(), nullable=True),
        sa.Column("document_date", sa.Date(), nullable=True),
        sa.Column("document_type", sa.String(100), nullable=True),
        sa.Column(
            "uploaded_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_documents_clinic_id_patient_id_patients",
        ),
        sa.CheckConstraint("kind IN ('typed', 'handwritten')", name="kind_valid"),
        sa.CheckConstraint("status IN ('uploaded', 'extracted', 'linked')", name="status_valid"),
        schema="app",
    )
    op.create_index("ix_documents_clinic_id", "documents", ["clinic_id"], schema="app")
    op.create_index("ix_documents_patient_id", "documents", ["patient_id"], schema="app")

    op.execute("ALTER TABLE app.documents ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY clinic_isolation ON app.documents
        FOR ALL TO "{role}"
        USING (clinic_id = app.current_clinic())
        WITH CHECK (clinic_id = app.current_clinic())
        """
    )
    op.execute(f'GRANT SELECT, INSERT, UPDATE, DELETE ON app.documents TO "{role}"')


def downgrade() -> None:
    op.drop_table("documents", schema="app")
