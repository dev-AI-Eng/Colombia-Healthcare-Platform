"""Encrypt the name and the type of a scanned record.

Revision ID: 0034
Revises: 0033
Create Date: 2026-12-26

Clinics name a scan after the patient, and what kind of record it is says something about
their health. Both were plain text beside an encrypted file.

The columns are converted in place, as 0025 did, because no deployed release has this table
yet: `documents` arrived after 0026, the first one. The old values stay in dead rows until
PostgreSQL vacuums them, and in backups taken before this.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op

from src.core.crypto import decrypt, encrypt

revision: str = "0034"
down_revision: str | None = "0033"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS = (("original_filename", 255), ("document_type", 100))


def _convert(
    column: str, new_type: sa.types.TypeEngine[Any], convert: Callable[[Any], Any]
) -> None:
    op.add_column("documents", sa.Column("converted", new_type), schema="app")
    connection = op.get_bind()
    rows = connection.execute(
        sa.text(f"SELECT id, {column} FROM app.documents WHERE {column} IS NOT NULL")
    ).all()
    if rows:
        connection.execute(
            sa.text("UPDATE app.documents SET converted = :value WHERE id = :id"),
            [{"id": row_id, "value": convert(stored)} for row_id, stored in rows],
        )
    op.drop_column("documents", column, schema="app")
    op.alter_column("documents", "converted", new_column_name=column, schema="app")


def upgrade() -> None:
    for column, _ in _COLUMNS:
        _convert(column, sa.LargeBinary(), encrypt)


def downgrade() -> None:
    for column, length in _COLUMNS:
        # Cut to the old limit: a longer value could not have been stored before this.
        _convert(column, sa.String(length), lambda v, n=length: decrypt(bytes(v))[:n])
