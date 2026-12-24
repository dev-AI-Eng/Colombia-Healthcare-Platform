"""What the monitoring needs to remember, in its own schema.

Revision ID: 0024
Revises: 0023
Create Date: 2026-12-23

`ops.events` counts things that are only alarming in number: a draft the evaluator refused,
a voice note nobody could trust, an unhandled error. One row each and not a counter, because
a counter is a row every conversation would wait on while another one talks to a model.

`ops.alerts` holds the alarms that are sounding, so a failing check sends one e-mail and not
one every five minutes.

Neither table holds anything about a clinic or a person, which is why there is no clinic
policy: the names are fixed words from the code, and `detail` is a number and a unit.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0024"
down_revision: str | None = "0023"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA ops")
    op.create_table(
        "events",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("name", sa.String(length=40), nullable=False),
        sa.Column(
            "occurred_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        schema="ops",
    )
    op.create_index("ix_events_name_occurred_at", "events", ["name", "occurred_at"], schema="ops")
    op.create_table(
        "alerts",
        sa.Column("name", sa.String(length=40), primary_key=True),
        sa.Column("detail", sa.String(length=300), nullable=False),
        sa.Column("since", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_sent_at", sa.DateTime(timezone=True), nullable=True),
        schema="ops",
    )
    role = get_settings().app_db_user
    op.execute(f'GRANT USAGE ON SCHEMA ops TO "{role}"')
    op.execute(f'GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA ops TO "{role}"')
    op.execute(f'GRANT USAGE, SELECT ON SEQUENCE ops.events_id_seq TO "{role}"')


def downgrade() -> None:
    op.drop_table("alerts", schema="ops")
    op.drop_table("events", schema="ops")
    op.execute("DROP SCHEMA ops")
