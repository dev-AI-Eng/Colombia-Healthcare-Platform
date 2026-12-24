"""Encrypt the name of a patient's second contact.

Revision ID: 0023
Revises: 0022
Create Date: 2026-12-23

A person's name still stored as plain text. It belongs to somebody who is not even the
clinic's patient, and M5 promises every identifier encrypted at rest.

Runs with the encryption key of the deployment, like the application. The old column is
dropped in the same transaction; its values stay readable in the table's dead rows until
PostgreSQL vacuums them, and in backups taken before this.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op

from src.core.crypto import decrypt, encrypt

revision: str = "0023"
down_revision: str | None = "0022"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMN = "secondary_contact_name"


def _convert(new_type: sa.types.TypeEngine[Any], convert: Callable[[Any], Any]) -> None:
    op.add_column("patients", sa.Column("converted", new_type), schema="app")
    connection = op.get_bind()
    rows = connection.execute(
        sa.text(f"SELECT id, {_COLUMN} FROM app.patients WHERE {_COLUMN} IS NOT NULL")
    ).all()
    for patient_id, value in rows:
        connection.execute(
            sa.text("UPDATE app.patients SET converted = :value WHERE id = :id"),
            {"value": convert(value), "id": patient_id},
        )
    op.drop_column("patients", _COLUMN, schema="app")
    op.alter_column("patients", "converted", new_column_name=_COLUMN, schema="app")


def upgrade() -> None:
    _convert(sa.LargeBinary(), encrypt)


def downgrade() -> None:
    _convert(sa.String(length=200), lambda value: decrypt(bytes(value)))
