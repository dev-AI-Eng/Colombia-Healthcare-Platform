"""Link the patients a spreadsheet brought to the phone on their record.

Revision ID: 0026
Revises: 0025
Create Date: 2026-12-23

An import stored a patient's phone and never bound it to them, so the agent answered every
imported patient as a stranger. The import now binds it; this binds the ones already there.
Nobody has checked these numbers, so `verified_at` stays empty.
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0026"
down_revision: str | None = "0025"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        INSERT INTO app.phone_bindings
            (id, clinic_id, phone_e164_bidx, patient_id, relationship_kind)
        SELECT gen_random_uuid(), clinic_id, phone_e164_bidx, id, 'self'
        FROM app.patients
        WHERE phone_e164_bidx IS NOT NULL AND deleted_at IS NULL
        ON CONFLICT (clinic_id, phone_e164_bidx, patient_id) DO NOTHING
        """
    )


def downgrade() -> None:
    """Nothing to undo: the links are true, and nothing marks which ones this added."""
