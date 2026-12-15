"""Remember that a cancellation was asked about, so the next reply can answer it.

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-15

The client's rule (9 December): a cancellation is confirmed with a question before it
happens, because one number or one tap cancels and the agent cannot book a new
appointment afterwards. The question and its answer are two messages, so the first has
to leave a trace the second can find. A nullable timestamp on the appointment is that
trace: set when we ask, cleared when the patient answers, and ignored after ten minutes.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "appointments",
        sa.Column("cancel_asked_at", sa.DateTime(timezone=True), nullable=True),
        schema="app",
    )


def downgrade() -> None:
    op.drop_column("appointments", "cancel_asked_at", schema="app")
