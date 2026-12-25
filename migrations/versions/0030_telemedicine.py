"""Telemedicine (M9): video sessions tied to confirmed appointments.

Revision ID: 0030
Revises: 0029
Create Date: 2026-12-25

Hand-written so the reviewed SQL is the SQL that runs. Mirrors
src/telemedicine/models.py; the row-level-security policy and the grant are not
model metadata. `patient_url` and `doctor_url` are BYTEA holding AES-256-GCM
ciphertext (a join URL is sensitive), kept to the same standard as a cédula.

A session references its appointment and patient; the composite foreign key to
patients matches the documents table's shape. One session per appointment.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from src.core.config import get_settings

revision: str = "0030"
down_revision: str | None = "0029"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def _runtime_role() -> str:
    role = get_settings().app_db_user
    if not _IDENTIFIER.match(role):
        raise ValueError(f"APP_DB_USER is not a plain SQL identifier: {role!r}")
    return role


def upgrade() -> None:
    role = _runtime_role()

    op.create_table(
        "telemedicine_sessions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column(
            "appointment_id", sa.Uuid(), sa.ForeignKey("app.appointments.id"), nullable=False
        ),
        sa.Column("patient_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(9), server_default="scheduled", nullable=False),
        sa.Column("provider", sa.String(50), nullable=False),
        sa.Column("provider_room", sa.String(200), nullable=False),
        sa.Column("patient_url", sa.LargeBinary(), nullable=False),
        sa.Column("doctor_url", sa.LargeBinary(), nullable=False),
        sa.Column("patient_token", sa.String(64), nullable=False),
        sa.Column("doctor_token", sa.String(64), nullable=False),
        sa.Column("valid_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_until", sa.DateTime(timezone=True), nullable=False),
        sa.Column("patient_joined_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("doctor_joined_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_telemedicine_sessions_clinic_id_patient_id_patients",
        ),
        sa.UniqueConstraint("appointment_id", name="uq_telemedicine_sessions_appointment_id"),
        sa.UniqueConstraint("patient_token", name="uq_telemedicine_sessions_patient_token"),
        sa.UniqueConstraint("doctor_token", name="uq_telemedicine_sessions_doctor_token"),
        sa.CheckConstraint(
            "status IN ('scheduled', 'joined', 'completed')", name="telemedicine_status_valid"
        ),
        schema="app",
    )
    op.create_index(
        "ix_telemedicine_sessions_clinic_id", "telemedicine_sessions", ["clinic_id"], schema="app"
    )
    op.create_index(
        "ix_telemedicine_sessions_patient_id",
        "telemedicine_sessions",
        ["patient_id"],
        schema="app",
    )

    op.execute("ALTER TABLE app.telemedicine_sessions ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY clinic_isolation ON app.telemedicine_sessions
        FOR ALL TO "{role}"
        USING (clinic_id = app.current_clinic())
        WITH CHECK (clinic_id = app.current_clinic())
        """
    )
    op.execute(f'GRANT SELECT, INSERT, UPDATE, DELETE ON app.telemedicine_sessions TO "{role}"')


def downgrade() -> None:
    op.drop_table("telemedicine_sessions", schema="app")
