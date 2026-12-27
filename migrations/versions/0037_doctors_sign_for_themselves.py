"""Each surgery approval is signed from the doctor's own account (M6).

Revision ID: 0037
Revises: 0036
Create Date: 2026-12-27

Until now an administrator recorded both approvals by naming the doctors, so one person could
give the two.

* `users.doctor_id`: the doctor an account belongs to, one account for each.
* `surgery_approvals.approved_by`: the account that signed. One account signs a surgery once,
  so moving an account from one doctor to the other between the two approvals gains nothing.

Null in `approved_by` is an approval recorded the old way. It is kept and does not count: the
doctor signs again.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0037"
down_revision: str | None = "0036"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("users", sa.Column("doctor_id", sa.Uuid(), nullable=True), schema="app")
    op.create_foreign_key(
        "fk_users_clinic_id_doctor_id_doctors",
        "users",
        "doctors",
        ["clinic_id", "doctor_id"],
        ["clinic_id", "id"],
        source_schema="app",
        referent_schema="app",
    )
    op.create_unique_constraint("uq_users_doctor_id", "users", ["doctor_id"], schema="app")

    op.add_column(
        "surgery_approvals", sa.Column("approved_by", sa.Uuid(), nullable=True), schema="app"
    )
    op.create_foreign_key(
        "fk_surgery_approvals_clinic_id_approved_by_users",
        "surgery_approvals",
        "users",
        ["clinic_id", "approved_by"],
        ["clinic_id", "id"],
        source_schema="app",
        referent_schema="app",
    )
    op.create_unique_constraint(
        "uq_surgery_approvals_surgery_id_approved_by",
        "surgery_approvals",
        ["surgery_id", "approved_by"],
        schema="app",
    )


def downgrade() -> None:
    op.drop_column("surgery_approvals", "approved_by", schema="app")
    op.drop_column("users", "doctor_id", schema="app")
