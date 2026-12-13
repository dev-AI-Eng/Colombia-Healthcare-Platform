"""Remember which provider messages were already handled.

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-14

M4's webhook is delivered at least once, so the handler needs "this message id from
this clinic's number was handled" to be a database fact: a unique constraint, claimed
with INSERT ... ON CONFLICT DO NOTHING. The table holds no patient identifier.

INSERT and SELECT only for the runtime role, with the clinic-isolation policy every
clinic table has.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "inbound_messages",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("provider_message_id", sa.String(length=128), nullable=False),
        sa.Column("kind", sa.String(length=8), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "clinic_id",
            "provider_message_id",
            name="uq_inbound_messages_clinic_id_provider_message_id",
        ),
        schema="app",
    )
    role = get_settings().app_db_user
    op.execute(f'GRANT SELECT, INSERT ON app.inbound_messages TO "{role}"')
    op.execute(f'GRANT USAGE, SELECT ON SEQUENCE app.inbound_messages_id_seq TO "{role}"')
    op.execute("ALTER TABLE app.inbound_messages ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY clinic_isolation ON app.inbound_messages
        FOR ALL TO "{role}"
        USING (clinic_id = app.current_clinic())
        WITH CHECK (clinic_id = app.current_clinic())
        """
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS clinic_isolation ON app.inbound_messages")
    op.drop_table("inbound_messages", schema="app")
