"""Record on whose side a cancellation came from: patient, doctor or clinic.

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-15

The client's doctor report (package agreed 9 December) splits cancellations by who
cancelled. `actor` cannot answer it: a receptionist cancelling because the doctor is
ill is actor `staff`, and so is one cancelling because the patient phoned. A nullable
column on the cancellation event holds the side; existing rows stay null, which the
report shows as "not stated" rather than inventing a side for history.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "appointment_events",
        sa.Column("cancelled_by", sa.String(length=7), nullable=True),
        schema="app",
    )
    op.create_check_constraint(
        "cancelled_by_valid",
        "appointment_events",
        "cancelled_by IN ('patient', 'doctor', 'clinic')",
        schema="app",
    )


def downgrade() -> None:
    op.drop_constraint("cancelled_by_valid", "appointment_events", schema="app", type_="check")
    op.drop_column("appointment_events", "cancelled_by", schema="app")
