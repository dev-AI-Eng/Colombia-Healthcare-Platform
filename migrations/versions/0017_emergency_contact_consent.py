"""Allow the patient's authorization to notify their emergency contact.

Revision ID: 0017
Revises: 0016
Create Date: 2026-12-15

Rev3, M4: an emergency-contact notice "limited to a 'please contact the clinic' notice
with no appointment or health details, sent only to patients whose recorded
authorization covers this use". The authorization is a consent with its own purpose, so
it is recorded, imported and revoked like every other consent (ADR-19).
`emergency_contact` is 17 characters, inside the column's VARCHAR(21).
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_BEFORE = ("appointment_messaging", "wellness_checkins", "sensitive_data", "telemedicine")
_AFTER = (*_BEFORE, "emergency_contact")


def _replace(values: tuple[str, ...]) -> None:
    quoted = ", ".join(f"'{value}'" for value in values)
    op.drop_constraint("purpose_valid", "consents", schema="app", type_="check")
    op.create_check_constraint("purpose_valid", "consents", f"purpose IN ({quoted})", schema="app")


def upgrade() -> None:
    _replace(_AFTER)


def downgrade() -> None:
    op.execute("DELETE FROM app.consents WHERE purpose = 'emergency_contact'")
    _replace(_BEFORE)
