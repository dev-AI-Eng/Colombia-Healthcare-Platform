"""The no-reply ladder: when a reminder went out, whether the patient answered, the fallback.

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-15

Rev3, M4: "fallback-channel escalation logic (no response on primary channel after N
hours)". The ladder runs on a timer, so each step has to leave a time the next can be
measured from: `reminded_at` (the WhatsApp reminder), `patient_replied_at` (any message
from the patient while the appointment is upcoming, which stops the ladder) and
`fallback_sent_at` (the SMS or email). The last step is a staff case with its own reason,
one per appointment, enforced by a partial unique index as 0009 did for attendance.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS = ("reminded_at", "patient_replied_at", "fallback_sent_at")

_REASONS_BEFORE = (
    "no_acceptable_slot",
    "attendance_unrecorded",
    "missing_consent",
    "unrecognised_sender",
    "clinical_concern",
    "evaluator_exhausted",
    "patient_asked_for_a_human",
)
_REASONS_AFTER = (*_REASONS_BEFORE, "no_response")


def _replace_reason_check(values: tuple[str, ...]) -> None:
    quoted = ", ".join(f"'{value}'" for value in values)
    op.drop_constraint("reason_valid", "escalations", schema="app", type_="check")
    op.create_check_constraint("reason_valid", "escalations", f"reason IN ({quoted})", schema="app")


def upgrade() -> None:
    for column in _COLUMNS:
        op.add_column(
            "appointments",
            sa.Column(column, sa.DateTime(timezone=True), nullable=True),
            schema="app",
        )
    _replace_reason_check(_REASONS_AFTER)
    op.execute(
        """
        CREATE UNIQUE INDEX uq_escalations_no_response_per_appointment
        ON app.escalations (clinic_id, appointment_id)
        WHERE reason = 'no_response' AND appointment_id IS NOT NULL
        """
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS app.uq_escalations_no_response_per_appointment")
    # Cases carrying the reason this migration added would violate the narrower check.
    op.execute("DELETE FROM app.escalations WHERE reason = 'no_response'")
    _replace_reason_check(_REASONS_BEFORE)
    for column in reversed(_COLUMNS):
        op.drop_column("appointments", column, schema="app")
