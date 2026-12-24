"""Encrypt what a spreadsheet import holds, and what people type about a patient.

Revision ID: 0025
Revises: 0024
Create Date: 2026-12-23

An import keeps every cell of the clinic's file as evidence of what arrived: documents, names
and phones, stored as plain text while the same values were ciphertext in `app.patients`. The
reason written on an export, the note that closes a case and where a consent's evidence is
kept are free text about one patient, so they may name them. All of it is now ciphertext, like
every other identifier (M5).

Converts what is there with the deployment's key. The old columns are dropped in the same
transaction; their values stay in dead rows until PostgreSQL vacuums them, and in backups
taken before this.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from src.core.crypto import decrypt, encrypt

revision: str = "0025"
down_revision: str | None = "0024"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# (schema, table, column, may be null)
_JSON = (
    ("onboarding", "staging_rows", "raw", False),
    ("onboarding", "staging_rows", "normalized", True),
    ("onboarding", "staging_rows", "errors", True),
    ("onboarding", "import_sessions", "report", True),
)
_TEXT = (
    ("onboarding", "transform_log", "raw_value", True, sa.Text()),
    ("onboarding", "transform_log", "corrected_from_review", True, sa.Text()),
    ("onboarding", "transform_log", "normalized_value", True, sa.Text()),
    ("onboarding", "transform_log", "message", True, sa.Text()),
    ("app", "data_exports", "justification", False, sa.Text()),
    ("app", "escalations", "resolution_note", True, sa.String(length=500)),
    ("app", "consents", "evidence_ref", True, sa.String(length=500)),
)


def _convert(
    place: tuple[str, str, str, bool],
    new_type: sa.types.TypeEngine[Any],
    convert: Callable[[Any], Any],
    value: str = ":value",
) -> None:
    schema, table, column, nullable = place
    op.add_column(table, sa.Column("converted", new_type), schema=schema)
    connection = op.get_bind()
    rows = connection.execute(
        sa.text(f"SELECT id, {column} FROM {schema}.{table} WHERE {column} IS NOT NULL")
    ).all()
    if rows:
        connection.execute(
            sa.text(f"UPDATE {schema}.{table} SET converted = {value} WHERE id = :id"),
            [{"id": row_id, "value": convert(stored)} for row_id, stored in rows],
        )
    op.drop_column(table, column, schema=schema)
    op.alter_column(table, "converted", new_column_name=column, nullable=nullable, schema=schema)


def upgrade() -> None:
    for place in _JSON:
        _convert(place, sa.LargeBinary(), lambda v: encrypt(json.dumps(v, ensure_ascii=False)))
    for *place, _ in _TEXT:
        _convert(tuple(place), sa.LargeBinary(), encrypt)


def downgrade() -> None:
    for *place, text_type in _TEXT:
        _convert(tuple(place), text_type, lambda v: decrypt(bytes(v)))
    for place in _JSON:
        _convert(
            place, postgresql.JSONB(), lambda v: decrypt(bytes(v)), value="CAST(:value AS JSONB)"
        )
