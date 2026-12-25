"""Wellness check-ins (M7): the scheduled-template table and a new escalation reason.

Revision ID: 0020
Revises: 0027
Create Date: 2026-12-25

Hand-written so the reviewed SQL is the SQL that runs. Mirrors
src/wellness/models.py; the row-level-security policy and the grant are not model
metadata. Also extends the `escalations.reason` CHECK with `wellness_reply`,
because a patient's reply to a check-in is raised into the existing staff queue
rather than a second one -- the same drop-and-recreate the no-reply ladder and
the menu-miss reason used.

NUMBERING. 0019 is M6 (surgical). This chains after it. The Launch branch holds
0019-0026 from M5/M11/M12; whichever of the feature branches merges into main
after Launch renumbers, as CLAUDE.md and test_migrations describe.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0028"
down_revision: str | None = "0027"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")

#: The escalation reasons before M7, in the order 0018 left them, plus the new one.
_REASONS_BEFORE = (
    "no_acceptable_slot",
    "attendance_unrecorded",
    "missing_consent",
    "unrecognised_sender",
    "clinical_concern",
    "evaluator_exhausted",
    "patient_asked_for_a_human",
    "no_response",
    "no_valid_answer",
)
_REASONS_AFTER = (*_REASONS_BEFORE, "wellness_reply")


def _runtime_role() -> str:
    role = get_settings().app_db_user
    if not _IDENTIFIER.match(role):
        raise ValueError(f"APP_DB_USER is not a plain SQL identifier: {role!r}")
    return role


def _replace_reason_check(values: tuple[str, ...]) -> None:
    quoted = ", ".join(f"'{value}'" for value in values)
    op.drop_constraint("reason_valid", "escalations", schema="app", type_="check")
    op.create_check_constraint("reason_valid", "escalations", f"reason IN ({quoted})", schema="app")


def upgrade() -> None:
    role = _runtime_role()

    op.create_table(
        "wellness_checkins",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("patient_id", sa.Uuid(), nullable=False),
        sa.Column("scheduled_for", sa.DateTime(timezone=True), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("replied_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("status", sa.String(9), server_default="scheduled", nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_wellness_checkins_clinic_id_patient_id_patients",
        ),
        sa.CheckConstraint(
            "status IN ('scheduled', 'sent', 'replied', 'cancelled')", name="status_valid"
        ),
        schema="app",
    )
    op.create_index(
        "ix_wellness_checkins_clinic_id", "wellness_checkins", ["clinic_id"], schema="app"
    )
    op.create_index(
        "ix_wellness_checkins_patient_id", "wellness_checkins", ["patient_id"], schema="app"
    )
    op.create_index(
        "ix_wellness_checkins_due",
        "wellness_checkins",
        ["clinic_id", "status", "scheduled_for"],
        schema="app",
    )

    op.execute("ALTER TABLE app.wellness_checkins ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY clinic_isolation ON app.wellness_checkins
        FOR ALL TO "{role}"
        USING (clinic_id = app.current_clinic())
        WITH CHECK (clinic_id = app.current_clinic())
        """
    )
    op.execute(f'GRANT SELECT, INSERT, UPDATE, DELETE ON app.wellness_checkins TO "{role}"')

    _replace_reason_check(_REASONS_AFTER)


def downgrade() -> None:
    op.execute("DELETE FROM app.escalations WHERE reason = 'wellness_reply'")
    _replace_reason_check(_REASONS_BEFORE)
    op.drop_table("wellness_checkins", schema="app")
