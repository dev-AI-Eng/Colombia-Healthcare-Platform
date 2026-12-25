"""Surgical scheduling (M6): rooms, roster, surgeries, approvals, checklist.

Revision ID: 0019
Revises: 0018
Create Date: 2026-12-25

Written by hand so the reviewed SQL is the SQL that runs. The exclusion
constraints, the row-level-security policies and the grants are not expressible
as model metadata; everything else mirrors src/surgical/models.py, and
tests/integration/test_migrations.py compares the two.

ADR-12 / ADR-16: a surgery is exclusive per resource (room, anaesthesiologist,
surgeon), so this adds three exclusion constraints with the same shape as the
one on `appointments`. `btree_gist` was enabled in 0001.

NOTE ON NUMBERING. The Launch branch (M5/M11/M12) already carries 0019-0026.
This migration also claims 0019 because it chains from main's 0018. Whichever of
the two branches merges into main second renumbers its 0019+ and chains after
the other, exactly as the M4/Launch 0011 collision was handled -- see CLAUDE.md
and test_migrations.py::test_the_migration_history_is_a_single_unambiguous_chain.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from src.core.config import get_settings

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")

#: The new clinic-scoped tables, in dependency order for creation.
_TABLES: Sequence[str] = (
    "operating_rooms",
    "anesthesiologists",
    "surgeries",
    "surgery_approvals",
    "surgery_supplies",
)

_ACTIVE = "('scheduled', 'confirmed')"


def _runtime_role() -> str:
    role = get_settings().app_db_user
    if not _IDENTIFIER.match(role):
        raise ValueError(f"APP_DB_USER is not a plain SQL identifier: {role!r}")
    return role


def _enum_check(column: str, values: Sequence[str], name: str) -> sa.CheckConstraint:
    quoted = ", ".join(f"'{value}'" for value in values)
    return sa.CheckConstraint(f"{column} IN ({quoted})", name=name)


def _clinic_fk() -> sa.Column[sa.Uuid]:
    return sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False)


def _created_at() -> sa.Column[sa.DateTime]:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )


def upgrade() -> None:
    role = _runtime_role()

    # ------------------------------------------------------------ operating rooms
    op.create_table(
        "operating_rooms",
        sa.Column("id", sa.Uuid(), primary_key=True),
        _clinic_fk(),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        _created_at(),
        sa.UniqueConstraint("clinic_id", "id", name="uq_operating_rooms_clinic_id_id"),
        sa.UniqueConstraint("clinic_id", "name", name="uq_operating_rooms_clinic_id_name"),
        schema="app",
    )
    op.create_index("ix_operating_rooms_clinic_id", "operating_rooms", ["clinic_id"], schema="app")

    # ---------------------------------------------------- anaesthesiologist roster
    op.create_table(
        "anesthesiologists",
        sa.Column("id", sa.Uuid(), primary_key=True),
        _clinic_fk(),
        sa.Column("doctor_id", sa.Uuid(), nullable=False),
        sa.Column("active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        _created_at(),
        sa.ForeignKeyConstraint(
            ["clinic_id", "doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_anesthesiologists_clinic_id_doctor_id_doctors",
        ),
        sa.UniqueConstraint(
            "clinic_id", "doctor_id", name="uq_anesthesiologists_clinic_id_doctor_id"
        ),
        schema="app",
    )
    op.create_index(
        "ix_anesthesiologists_clinic_id", "anesthesiologists", ["clinic_id"], schema="app"
    )

    # ------------------------------------------------------------------- surgeries
    op.create_table(
        "surgeries",
        sa.Column("id", sa.Uuid(), primary_key=True),
        _clinic_fk(),
        sa.Column("patient_id", sa.Uuid(), nullable=False),
        sa.Column("surgeon_id", sa.Uuid(), nullable=False),
        sa.Column("specialty", sa.String(100), nullable=False),
        sa.Column("priority", sa.String(9), nullable=False),
        sa.Column("anesthesiologist_id", sa.Uuid(), nullable=True),
        sa.Column("room_id", sa.Uuid(), nullable=True),
        sa.Column("during", postgresql.TSTZRANGE(), nullable=True),
        sa.Column("status", sa.String(9), server_default="requested", nullable=False),
        sa.Column(
            "requested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        _created_at(),
        sa.UniqueConstraint("clinic_id", "id", name="uq_surgeries_clinic_id_id"),
        sa.ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_surgeries_clinic_id_patient_id_patients",
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "surgeon_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgeries_clinic_id_surgeon_id_doctors",
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "anesthesiologist_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgeries_clinic_id_anesthesiologist_id_doctors",
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "room_id"],
            ["app.operating_rooms.clinic_id", "app.operating_rooms.id"],
            name="fk_surgeries_clinic_id_room_id_operating_rooms",
        ),
        _enum_check("priority", ["emergency", "urgent", "routine"], "priority_valid"),
        _enum_check(
            "status",
            ["requested", "scheduled", "confirmed", "completed", "cancelled"],
            "status_valid",
        ),
        sa.CheckConstraint(
            "status NOT IN ('scheduled', 'confirmed') "
            "OR (room_id IS NOT NULL AND anesthesiologist_id IS NOT NULL AND during IS NOT NULL)",
            name="scheduled_has_resources",
        ),
        sa.CheckConstraint(
            "during IS NULL "
            "OR (NOT isempty(during) AND NOT lower_inf(during) AND NOT upper_inf(during))",
            name="during_bounded",
        ),
        schema="app",
    )
    op.create_index("ix_surgeries_patient_id", "surgeries", ["patient_id"], schema="app")
    op.create_index(
        "ix_surgeries_clinic_id_waitlist",
        "surgeries",
        ["clinic_id", "status", "requested_at"],
        schema="app",
    )
    # Resource conflicts are refused by the database, not by application code.
    for column, name in (
        ("room_id", "no_overlapping_room"),
        ("anesthesiologist_id", "no_overlapping_anesthesiologist"),
    ):
        op.execute(
            f"""
            ALTER TABLE app.surgeries
            ADD CONSTRAINT {name}
            EXCLUDE USING gist ({column} WITH =, during WITH &&)
            WHERE ({column} IS NOT NULL AND status IN {_ACTIVE})
            """
        )
    op.execute(
        f"""
        ALTER TABLE app.surgeries
        ADD CONSTRAINT no_overlapping_surgeon
        EXCLUDE USING gist (surgeon_id WITH =, during WITH &&)
        WHERE (during IS NOT NULL AND status IN {_ACTIVE})
        """
    )

    # ------------------------------------------------------------------- approvals
    op.create_table(
        "surgery_approvals",
        sa.Column("id", sa.Uuid(), primary_key=True),
        _clinic_fk(),
        sa.Column("surgery_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("approver_doctor_id", sa.Uuid(), nullable=False),
        sa.Column(
            "approved_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "surgery_id"],
            ["app.surgeries.clinic_id", "app.surgeries.id"],
            name="fk_surgery_approvals_clinic_id_surgery_id_surgeries",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "approver_doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgery_approvals_clinic_id_approver_doctor_id_doctors",
        ),
        sa.UniqueConstraint("surgery_id", "role", name="uq_surgery_approvals_surgery_id_role"),
        _enum_check("role", ["surgeon", "anesthesiologist"], "role_valid"),
        schema="app",
    )
    op.create_index(
        "ix_surgery_approvals_clinic_id", "surgery_approvals", ["clinic_id"], schema="app"
    )

    # ------------------------------------------------------------------- checklist
    op.create_table(
        "surgery_supplies",
        sa.Column("id", sa.Uuid(), primary_key=True),
        _clinic_fk(),
        sa.Column("surgery_id", sa.Uuid(), nullable=False),
        sa.Column("item", sa.String(120), nullable=False),
        sa.Column("checked", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        _created_at(),
        sa.ForeignKeyConstraint(
            ["clinic_id", "surgery_id"],
            ["app.surgeries.clinic_id", "app.surgeries.id"],
            name="fk_surgery_supplies_clinic_id_surgery_id_surgeries",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("surgery_id", "item", name="uq_surgery_supplies_surgery_id_item"),
        schema="app",
    )
    op.create_index(
        "ix_surgery_supplies_clinic_id", "surgery_supplies", ["clinic_id"], schema="app"
    )

    # ----------------------------------------------------- isolation and privilege
    for table in _TABLES:
        op.execute(f"ALTER TABLE app.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            CREATE POLICY clinic_isolation ON app.{table}
            FOR ALL TO "{role}"
            USING (clinic_id = app.current_clinic())
            WITH CHECK (clinic_id = app.current_clinic())
            """
        )
        op.execute(f'GRANT SELECT, INSERT, UPDATE, DELETE ON app.{table} TO "{role}"')


def downgrade() -> None:
    for table in reversed(_TABLES):
        op.drop_table(table, schema="app")
