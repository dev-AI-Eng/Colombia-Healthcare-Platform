"""The first message, and which numbered menu a patient is answering.

Revision ID: 0018
Revises: 0017
Create Date: 2026-12-22

The client's flow of December 2026: a first message as soon as the appointment is in the
system, reminders with fewer options, and a menu repeated until the answer is one of its
options. A bare "2" means something different under each menu, so the appointment records
the last one sent (`last_menu`, `menu_sent_at`) and how many answers in a row were not on it
(`menu_misses`, null when no menu awaits an answer). A staff case for a patient who never
gives a valid answer gets its own reason, `no_valid_answer`.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REASONS_BEFORE = (
    "no_acceptable_slot",
    "attendance_unrecorded",
    "missing_consent",
    "unrecognised_sender",
    "clinical_concern",
    "evaluator_exhausted",
    "patient_asked_for_a_human",
    "no_response",
)
_REASONS_AFTER = (*_REASONS_BEFORE, "no_valid_answer")


def _replace_reason_check(values: tuple[str, ...]) -> None:
    quoted = ", ".join(f"'{value}'" for value in values)
    op.drop_constraint("reason_valid", "escalations", schema="app", type_="check")
    op.create_check_constraint("reason_valid", "escalations", f"reason IN ({quoted})", schema="app")


def upgrade() -> None:
    for column in (
        sa.Column("first_message_sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_menu", sa.String(length=8), nullable=True),
        sa.Column("menu_sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("menu_misses", sa.SmallInteger(), nullable=True),
    ):
        op.add_column("appointments", column, schema="app")
    op.create_check_constraint(
        "last_menu_valid",
        "appointments",
        "last_menu IN ('first', 'reminder', 'offer')",
        schema="app",
    )
    _replace_reason_check(_REASONS_AFTER)


def downgrade() -> None:
    # Cases carrying the reason this migration added would violate the narrower check.
    op.execute("DELETE FROM app.escalations WHERE reason = 'no_valid_answer'")
    _replace_reason_check(_REASONS_BEFORE)
    op.drop_constraint("last_menu_valid", "appointments", schema="app", type_="check")
    for column in ("menu_misses", "menu_sent_at", "last_menu", "first_message_sent_at"):
        op.drop_column("appointments", column, schema="app")
