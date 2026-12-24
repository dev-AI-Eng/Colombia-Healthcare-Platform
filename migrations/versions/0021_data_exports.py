"""The controlled export of patient identifiers (ADR-13).

Revision ID: 0021
Revises: 0020
Create Date: 2026-12-23

One row per request, kept as a record. The file is a column of the row and not a path on a
disk: it is encrypted with the same key as the identifiers it holds, it is under the clinic
policy, and erasing it is an UPDATE in the transaction that hands it over, so it cannot be
downloaded twice.

The runtime role gets no DELETE.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0021"
down_revision: str | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _timestamp(name: str) -> sa.Column[object]:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=True)


def upgrade() -> None:
    op.create_table(
        "data_exports",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("requested_by", sa.Uuid(), nullable=False),
        sa.Column(
            "requested_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("starts_on", sa.Date(), nullable=False),
        sa.Column("ends_on", sa.Date(), nullable=False),
        sa.Column("format", sa.String(length=4), nullable=False),
        sa.Column("reason_code", sa.String(length=18), nullable=False),
        sa.Column("justification", sa.Text(), nullable=False),
        sa.Column("ticket_reference", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("decided_by", sa.Uuid(), nullable=True),
        _timestamp("decided_at"),
        _timestamp("generated_at"),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("sha256", sa.String(length=64), nullable=True),
        sa.Column("content", sa.LargeBinary(), nullable=True),
        _timestamp("expires_at"),
        sa.Column("link_token_hash", sa.LargeBinary(), nullable=True),
        _timestamp("link_expires_at"),
        _timestamp("downloaded_at"),
        sa.Column("failure", sa.String(length=100), nullable=True),
        sa.ForeignKeyConstraint(
            ["clinic_id", "requested_by"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_data_exports_clinic_id_requested_by_users",
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "decided_by"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_data_exports_clinic_id_decided_by_users",
        ),
        sa.CheckConstraint("ends_on >= starts_on", name="range_ordered"),
        sa.CheckConstraint(
            "decided_by IS NULL OR decided_by <> requested_by", name="approver_is_another_person"
        ),
        sa.CheckConstraint("format IN ('csv', 'xlsx')", name="format_valid"),
        sa.CheckConstraint(
            "reason_code IN ('patient_request', 'authority_request', 'system_migration', "
            "'continuity_of_care', 'internal_audit', 'other')",
            name="reason_code_valid",
        ),
        sa.CheckConstraint(
            "status IN ('pending_approval', 'approved', 'ready', 'downloaded', 'rejected', "
            "'expired', 'failed')",
            name="status_valid",
        ),
        schema="app",
    )
    op.create_index(
        "ix_data_exports_clinic_id_requested_at",
        "data_exports",
        ["clinic_id", "requested_at"],
        schema="app",
    )

    role = get_settings().app_db_user
    op.execute(f'GRANT SELECT, INSERT, UPDATE ON app.data_exports TO "{role}"')
    op.execute("ALTER TABLE app.data_exports ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY clinic_isolation ON app.data_exports
        FOR ALL TO "{role}"
        USING (clinic_id = app.current_clinic())
        WITH CHECK (clinic_id = app.current_clinic())
        """
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS clinic_isolation ON app.data_exports")
    op.drop_table("data_exports", schema="app")
