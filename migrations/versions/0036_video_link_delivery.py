"""When each video link was e-mailed (M9).

Revision ID: 0036
Revises: 0035
Create Date: 2026-12-26

The worker sends each link once (`src/workers/video_links.py`), and staff see on the screen
which ones went out and which they still have to hand over.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0036"
down_revision: str | None = "0035"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS = ("patient_link_sent_at", "doctor_link_sent_at")


def upgrade() -> None:
    for name in _COLUMNS:
        op.add_column(
            "telemedicine_sessions",
            sa.Column(name, sa.DateTime(timezone=True), nullable=True),
            schema="app",
        )


def downgrade() -> None:
    for name in _COLUMNS:
        op.drop_column("telemedicine_sessions", name, schema="app")
