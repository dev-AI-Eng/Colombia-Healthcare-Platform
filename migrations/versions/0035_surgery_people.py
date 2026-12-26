"""Surgery: nobody is in two operations at once, whatever their role in each.

Revision ID: 0035
Revises: 0034
Create Date: 2026-12-26

0027 excluded overlaps per column: surgeon against surgeon, anaesthesiologist against
anaesthesiologist. A doctor who operates and is also on the anaesthesiology roster could so be
the surgeon in one room and the anaesthesiologist in another at the same hour, or both in the
same operation, and then sign the two approvals alone.

* `surgeon_is_not_anesthesiologist`: one operation, two people.
* `surgery_doctors`: a row per doctor of each active surgery, under one exclusion constraint.
  A constraint compares a column with itself, so the two columns of `surgeries` have to become
  one somewhere. A trigger owned by the database owner writes the table, and the runtime role
  may only read it: no code path can forget it or go around it.
* `no_overlapping_patient`: nor is a patient in two rooms at once.

A database that already holds such an overlap refuses this migration and names the rows: a
person decides which operation moves. No deployed release has these tables yet (the first is
0026).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from src.core.config import get_settings

revision: str = "0035"
down_revision: str | None = "0034"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_ACTIVE = "('scheduled', 'confirmed')"


def _runtime_role() -> str:
    role = get_settings().app_db_user
    if not _IDENTIFIER.match(role):
        raise ValueError(f"APP_DB_USER is not a plain SQL identifier: {role!r}")
    return role


def upgrade() -> None:
    role = _runtime_role()

    op.create_check_constraint(
        "surgeon_is_not_anesthesiologist",
        "surgeries",
        "surgeon_id <> anesthesiologist_id",
        schema="app",
    )
    op.execute(
        f"""
        ALTER TABLE app.surgeries
        ADD CONSTRAINT no_overlapping_patient
        EXCLUDE USING gist (patient_id WITH =, during WITH &&)
        WHERE (during IS NOT NULL AND status IN {_ACTIVE})
        """
    )

    op.create_table(
        "surgery_doctors",
        sa.Column("surgery_id", sa.Uuid(), primary_key=True),
        sa.Column("doctor_id", sa.Uuid(), primary_key=True),
        sa.Column("clinic_id", sa.Uuid(), sa.ForeignKey("app.clinics.id"), nullable=False),
        sa.Column("during", postgresql.TSTZRANGE(), nullable=False),
        sa.ForeignKeyConstraint(
            ["clinic_id", "surgery_id"],
            ["app.surgeries.clinic_id", "app.surgeries.id"],
            name="fk_surgery_doctors_clinic_id_surgery_id_surgeries",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["clinic_id", "doctor_id"],
            ["app.doctors.clinic_id", "app.doctors.id"],
            name="fk_surgery_doctors_clinic_id_doctor_id_doctors",
        ),
        schema="app",
    )
    op.create_index("ix_surgery_doctors_clinic_id", "surgery_doctors", ["clinic_id"], schema="app")
    op.execute(
        """
        ALTER TABLE app.surgery_doctors
        ADD CONSTRAINT no_overlapping_doctor
        EXCLUDE USING gist (doctor_id WITH =, during WITH &&)
        """
    )
    op.execute(
        f"""
        INSERT INTO app.surgery_doctors (surgery_id, doctor_id, clinic_id, during)
        SELECT s.id, d.doctor_id, s.clinic_id, s.during
        FROM app.surgeries s
        CROSS JOIN LATERAL (VALUES (s.surgeon_id), (s.anesthesiologist_id)) AS d(doctor_id)
        WHERE s.status IN {_ACTIVE}
        """
    )
    # SECURITY DEFINER: the runtime role writes surgeries and only reads this table.
    op.execute(
        f"""
        CREATE FUNCTION app.sync_surgery_doctors() RETURNS trigger
        LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
        BEGIN
            DELETE FROM app.surgery_doctors WHERE surgery_id = NEW.id;
            IF NEW.status IN {_ACTIVE} THEN
                INSERT INTO app.surgery_doctors (surgery_id, doctor_id, clinic_id, during)
                VALUES (NEW.id, NEW.surgeon_id, NEW.clinic_id, NEW.during),
                       (NEW.id, NEW.anesthesiologist_id, NEW.clinic_id, NEW.during);
            END IF;
            RETURN NULL;
        END
        $$
        """
    )
    op.execute("REVOKE ALL ON FUNCTION app.sync_surgery_doctors() FROM PUBLIC")
    op.execute(
        """
        CREATE TRIGGER surgery_doctors_follow
        AFTER INSERT OR UPDATE OF surgeon_id, anesthesiologist_id, during, status
        ON app.surgeries
        FOR EACH ROW EXECUTE FUNCTION app.sync_surgery_doctors()
        """
    )

    op.execute("ALTER TABLE app.surgery_doctors ENABLE ROW LEVEL SECURITY")
    op.execute(
        f"""
        CREATE POLICY clinic_isolation ON app.surgery_doctors
        FOR ALL TO "{role}"
        USING (clinic_id = app.current_clinic())
        WITH CHECK (clinic_id = app.current_clinic())
        """
    )
    op.execute(f'GRANT SELECT ON app.surgery_doctors TO "{role}"')


def downgrade() -> None:
    op.execute("DROP TRIGGER surgery_doctors_follow ON app.surgeries")
    op.execute("DROP FUNCTION app.sync_surgery_doctors()")
    op.drop_table("surgery_doctors", schema="app")
    op.drop_constraint("no_overlapping_patient", "surgeries", schema="app")
    op.drop_constraint("surgeon_is_not_anesthesiologist", "surgeries", schema="app", type_="check")
