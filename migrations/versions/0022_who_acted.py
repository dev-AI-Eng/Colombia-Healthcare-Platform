"""Which member of staff changed an appointment or closed a case.

Revision ID: 0022
Revises: 0021
Create Date: 2026-12-23

`appointment_events.actor` says patient, staff or system. With accounts there is a person
behind `staff`, and `actor_user_id` names them; it is null for the other two and for every
event written before accounts existed.

`booked` is a new kind: an appointment made in the dashboard had no event until something
else happened to it, so its history began with its first change. No report counts the new
kind (src/scheduling/reporting.py names the kinds it counts).

A case is closed with a note and by somebody. The columns are nullable because cases closed
before this have neither; the service requires both from now on.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0022"
down_revision: str | None = "0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KINDS_BEFORE = (
    "offered",
    "confirmed",
    "rescheduled",
    "cancelled",
    "checked_in",
    "started",
    "completed",
    "no_show",
)


def _replace_kind_check(values: tuple[str, ...]) -> None:
    quoted = ", ".join(f"'{value}'" for value in values)
    op.drop_constraint("kind_valid", "appointment_events", schema="app", type_="check")
    op.create_check_constraint(
        "kind_valid", "appointment_events", f"kind IN ({quoted})", schema="app"
    )


def upgrade() -> None:
    op.add_column("appointment_events", sa.Column("actor_user_id", sa.Uuid()), schema="app")
    op.create_foreign_key(
        "fk_appointment_events_clinic_id_actor_user_id_users",
        "appointment_events",
        "users",
        ["clinic_id", "actor_user_id"],
        ["clinic_id", "id"],
        source_schema="app",
        referent_schema="app",
    )
    _replace_kind_check((*_KINDS_BEFORE, "booked"))
    op.add_column("escalations", sa.Column("resolution_note", sa.String(length=500)), schema="app")
    op.add_column("escalations", sa.Column("resolved_by", sa.Uuid()), schema="app")
    op.create_foreign_key(
        "fk_escalations_clinic_id_resolved_by_users",
        "escalations",
        "users",
        ["clinic_id", "resolved_by"],
        ["clinic_id", "id"],
        source_schema="app",
        referent_schema="app",
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_escalations_clinic_id_resolved_by_users",
        "escalations",
        schema="app",
        type_="foreignkey",
    )
    op.drop_column("escalations", "resolved_by", schema="app")
    op.drop_column("escalations", "resolution_note", schema="app")
    # Events of the kind this migration added would violate the narrower check.
    op.execute("DELETE FROM app.appointment_events WHERE kind = 'booked'")
    _replace_kind_check(_KINDS_BEFORE)
    op.drop_constraint(
        "fk_appointment_events_clinic_id_actor_user_id_users",
        "appointment_events",
        schema="app",
        type_="foreignkey",
    )
    op.drop_column("appointment_events", "actor_user_id", schema="app")
