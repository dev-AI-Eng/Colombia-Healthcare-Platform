"""Staff accounts and their sessions.

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-23

Both tables carry the clinic policy. A request arrives with a cookie, an e-mail or an
activation link and no clinic, so row-level security would hide the very row that says
which clinic it is. Three SECURITY DEFINER functions answer that one question: given an
exact hash or blind index they return the clinic's id, or null. They read nothing else,
fix their search path, and only the runtime role may call them. Everything after that is
read under the ordinary policy.

The runtime role gets SELECT, INSERT and UPDATE. An account is disabled, never deleted.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_LOOKUPS = (
    ("clinic_of_session", "app.user_sessions", "token_hash"),
    ("clinic_of_user_email", "app.users", "email_bidx"),
    ("clinic_of_activation", "app.users", "activation_token_hash"),
)


def _timestamp(name: str, *, default_now: bool = False, nullable: bool = True) -> sa.Column[object]:
    return sa.Column(
        name,
        sa.DateTime(timezone=True),
        server_default=sa.func.now() if default_now else None,
        nullable=nullable,
    )


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("email", sa.LargeBinary(), nullable=False),
        sa.Column("email_bidx", sa.LargeBinary(), nullable=False),
        sa.Column("full_name", sa.String(length=200), nullable=False),
        sa.Column("role", sa.String(length=12), nullable=False),
        sa.Column("password_hash", sa.String(length=200), nullable=True),
        sa.Column("totp_secret", sa.LargeBinary(), nullable=True),
        _timestamp("totp_confirmed_at"),
        sa.Column("totp_last_step", sa.BigInteger(), nullable=True),
        sa.Column("failed_attempts", sa.SmallInteger(), server_default="0", nullable=False),
        _timestamp("locked_until"),
        sa.Column("activation_token_hash", sa.LargeBinary(), nullable=True),
        _timestamp("activation_expires_at"),
        _timestamp("disabled_at"),
        _timestamp("created_at", default_now=True, nullable=False),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("app.users.id"), nullable=True),
        _timestamp("last_sign_in_at"),
        sa.CheckConstraint("role IN ('clinic_admin', 'staff')", name="role_valid"),
        sa.UniqueConstraint("clinic_id", "id", name="uq_users_clinic_id_id"),
        schema="app",
    )
    op.create_index("uq_users_email_bidx", "users", ["email_bidx"], unique=True, schema="app")
    op.create_index(
        "uq_users_activation_token_hash",
        "users",
        ["activation_token_hash"],
        unique=True,
        schema="app",
        postgresql_where=sa.text("activation_token_hash IS NOT NULL"),
    )
    op.create_table(
        "user_sessions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("token_hash", sa.LargeBinary(), nullable=False),
        _timestamp("created_at", default_now=True, nullable=False),
        _timestamp("last_seen_at", nullable=False),
        _timestamp("expires_at", nullable=False),
        _timestamp("second_factor_at"),
        _timestamp("revoked_at"),
        sa.ForeignKeyConstraint(
            ["clinic_id", "user_id"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_user_sessions_clinic_id_user_id_users",
        ),
        schema="app",
    )
    op.create_index(
        "uq_user_sessions_token_hash", "user_sessions", ["token_hash"], unique=True, schema="app"
    )
    op.create_index("ix_user_sessions_user_id", "user_sessions", ["user_id"], schema="app")

    role = get_settings().app_db_user
    for table in ("users", "user_sessions"):
        op.execute(f'GRANT SELECT, INSERT, UPDATE ON app.{table} TO "{role}"')
        op.execute(f"ALTER TABLE app.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            CREATE POLICY clinic_isolation ON app.{table}
            FOR ALL TO "{role}"
            USING (clinic_id = app.current_clinic())
            WITH CHECK (clinic_id = app.current_clinic())
            """
        )
    for name, table, column in _LOOKUPS:
        op.execute(
            f"""
            CREATE FUNCTION app.{name}(lookup bytea) RETURNS uuid
            LANGUAGE sql STABLE STRICT SECURITY DEFINER
            SET search_path = pg_catalog, pg_temp AS $$
                SELECT clinic_id FROM {table} WHERE {column} = lookup
            $$
            """
        )
        op.execute(f"REVOKE ALL ON FUNCTION app.{name}(bytea) FROM PUBLIC")
        op.execute(f'GRANT EXECUTE ON FUNCTION app.{name}(bytea) TO "{role}"')


def downgrade() -> None:
    for name, _table, _column in _LOOKUPS:
        op.execute(f"DROP FUNCTION IF EXISTS app.{name}(bytea)")
    for table in ("user_sessions", "users"):
        op.execute(f"DROP POLICY IF EXISTS clinic_isolation ON app.{table}")
        op.drop_table(table, schema="app")
