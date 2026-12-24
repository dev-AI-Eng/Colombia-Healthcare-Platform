"""Say in the audit log what was refused, and why something sensitive was done.

Revision ID: 0020
Revises: 0019
Create Date: 2026-12-23

`outcome` marks an attempt that was refused; null means it was carried out. `detail` holds
what the fixed columns cannot: the justification of an unmasked export, the filters and hash
of a file, the case a patient's contact was shown for.

Both enter an entry's hash only when they are present (src/audit/service.py), so every entry
written before this migration still verifies. The index serves an administrator reading their
own clinic's entries, newest first.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("access_log", sa.Column("outcome", sa.String(length=20)), schema="audit")
    op.add_column("access_log", sa.Column("detail", JSONB()), schema="audit")
    op.create_index("ix_access_log_clinic_id_id", "access_log", ["clinic_id", "id"], schema="audit")


def downgrade() -> None:
    # An entry that used either column no longer verifies afterwards: its hash covered them.
    op.drop_index("ix_access_log_clinic_id_id", table_name="access_log", schema="audit")
    op.drop_column("access_log", "detail", schema="audit")
    op.drop_column("access_log", "outcome", schema="audit")
