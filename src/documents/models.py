"""The scanned-document record.

The file bytes are stored encrypted (`content_encrypted`, AES-256-GCM via
`core.crypto.encrypt_bytes`), and the OCR text is an `EncryptedString`: both are
patient data and are kept to the same standard as a cédula. `patient_id` is null
until a human confirms the link -- OCR only proposes -- so the composite foreign
key is checked only once both columns are set (MATCH SIMPLE).

A `typed` page is read by the OCR engine into `ocr_text`; a `handwritten` page is
not, and staff fill `document_date` and `document_type` by hand instead.

Storing the ciphertext in a column is the simplest thing that meets the
encryption and audit bar for a clinic's volume of historical records.
ponytail: bytea in Postgres; move to object storage if a clinic's scans outgrow it.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import StrEnum

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    LargeBinary,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.core.crypto import EncryptedString
from src.core.db import Base, string_enum


class DocumentKind(StrEnum):
    """Whether the page can be read by OCR at all."""

    TYPED = "typed"
    HANDWRITTEN = "handwritten"


class DocumentStatus(StrEnum):
    """Where a document is in the pipeline.

    `uploaded` is stored but not yet read; `extracted` has OCR text (typed pages
    only); `linked` has a staff-confirmed patient. A handwritten page goes from
    `uploaded` straight to `linked` once staff index and link it.
    """

    UPLOADED = "uploaded"
    EXTRACTED = "extracted"
    LINKED = "linked"


class DeletionReason(StrEnum):
    """Why a scanned record was erased. A clinical record has a legal retention period, so
    whoever erases one says which of these it is, and the audit log keeps it."""

    UPLOADED_BY_MISTAKE = "uploaded_by_mistake"
    DUPLICATE = "duplicate"
    RETENTION_EXPIRED = "retention_expired"
    SUPPRESSION_REQUEST = "suppression_request"


class Document(Base):
    """One scanned clinical record."""

    __tablename__ = "documents"
    __table_args__ = (
        ForeignKeyConstraint(
            ["clinic_id", "patient_id"],
            ["app.patients.clinic_id", "app.patients.id"],
            name="fk_documents_clinic_id_patient_id_patients",
        ),
        Index("ix_documents_clinic_id", "clinic_id"),
        Index("ix_documents_patient_id", "patient_id"),
        {"schema": "app"},
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    clinic_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("app.clinics.id"))
    #: Null until a human confirms the link. OCR proposes matches; it never sets this.
    patient_id: Mapped[uuid.UUID | None] = mapped_column()
    kind: Mapped[DocumentKind] = mapped_column(string_enum(DocumentKind, "kind_valid"))
    status: Mapped[DocumentStatus] = mapped_column(
        string_enum(DocumentStatus, "status_valid"), server_default=DocumentStatus.UPLOADED
    )
    mime_type: Mapped[str] = mapped_column(String(100))
    #: Encrypted: clinics name a scan after the patient.
    original_filename: Mapped[str | None] = mapped_column(EncryptedString)
    #: Staff confirmed on upload that the patient authorized keeping this record and having it
    #: read. Stands in for the patient's own consent until the document is linked to them.
    authorization_confirmed: Mapped[bool] = mapped_column(Boolean, server_default="false")
    #: AES-256-GCM ciphertext of the file bytes (version || nonce || ciphertext+tag).
    content_encrypted: Mapped[bytes] = mapped_column(LargeBinary)
    #: Extracted text, encrypted at rest. Null for an unread or handwritten page.
    ocr_text: Mapped[str | None] = mapped_column(EncryptedString)
    #: Staff-entered index fields, used mainly for handwritten pages.
    document_date: Mapped[date | None] = mapped_column(Date)
    #: Encrypted: what kind of record it is says something about the patient's health.
    document_type: Mapped[str | None] = mapped_column(EncryptedString)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
