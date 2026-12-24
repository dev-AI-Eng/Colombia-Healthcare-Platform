"""One request to take patient identifiers out of the system in full (ADR-13).

The row is the whole life of an export: who asked, why, who approved, what the file was and
when it was downloaded. It is never deleted. The file inside it is: `content` is erased when
it is downloaded or when its time runs out, so what stays is the record and not the data.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import StrEnum

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    String,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.core.crypto import EncryptedString
from src.core.db import Base, string_enum


class ExportStatus(StrEnum):
    #: Waits for a second administrator, in a clinic that asks for one.
    PENDING_APPROVAL = "pending_approval"
    #: Waits for the file to be generated.
    APPROVED = "approved"
    READY = "ready"
    DOWNLOADED = "downloaded"
    REJECTED = "rejected"
    #: Nobody approved it, or nobody downloaded it, in time.
    EXPIRED = "expired"
    FAILED = "failed"


class ExportFormat(StrEnum):
    CSV = "csv"
    XLSX = "xlsx"


class ExportReason(StrEnum):
    PATIENT_REQUEST = "patient_request"
    AUTHORITY_REQUEST = "authority_request"
    SYSTEM_MIGRATION = "system_migration"
    CONTINUITY_OF_CARE = "continuity_of_care"
    INTERNAL_AUDIT = "internal_audit"
    OTHER = "other"


class DataExport(Base):
    __tablename__ = "data_exports"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "requested_by"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_data_exports_clinic_id_requested_by_users",
        ),
        ForeignKeyConstraint(
            ["clinic_id", "decided_by"],
            ["app.users.clinic_id", "app.users.id"],
            name="fk_data_exports_clinic_id_decided_by_users",
        ),
        CheckConstraint("ends_on >= starts_on", name="range_ordered"),
        # ADR-13's second approver is a second person. Checked here as well as in the
        # service, because this is the one rule nobody should be able to code around.
        CheckConstraint(
            "decided_by IS NULL OR decided_by <> requested_by", name="approver_is_another_person"
        ),
        Index("ix_data_exports_clinic_id_requested_at", "clinic_id", "requested_at"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    requested_by: Mapped[uuid.UUID] = mapped_column()
    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # Colombian calendar days, both included.
    starts_on: Mapped[date] = mapped_column(Date)
    ends_on: Mapped[date] = mapped_column(Date)
    format: Mapped[ExportFormat] = mapped_column(string_enum(ExportFormat, "format_valid"))
    reason_code: Mapped[ExportReason] = mapped_column(
        string_enum(ExportReason, "reason_code_valid")
    )
    # Free text, so it may name the patient it is about.
    justification: Mapped[str] = mapped_column(EncryptedString)
    ticket_reference: Mapped[str] = mapped_column(String(100))
    status: Mapped[ExportStatus] = mapped_column(string_enum(ExportStatus, "status_valid"))
    decided_by: Mapped[uuid.UUID | None] = mapped_column()
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    generated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    row_count: Mapped[int | None] = mapped_column(Integer)
    # Of the file as downloaded, so whoever holds a copy can prove which export it came from.
    sha256: Mapped[str | None] = mapped_column(String(64))
    # Encrypted like every identifier (src/core/crypto.py).
    content: Mapped[bytes | None] = mapped_column(LargeBinary)
    # When a file nobody downloaded is erased, or a request nobody approved lapses.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    link_token_hash: Mapped[bytes | None] = mapped_column(LargeBinary)
    link_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    downloaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The kind of error, never its text: a database message can quote a patient's row.
    failure: Mapped[str | None] = mapped_column(String(100))
