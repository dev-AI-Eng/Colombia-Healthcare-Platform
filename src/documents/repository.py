"""Reads for documents: the staff list and one document's metadata.

A document is patient data (it is a clinical record, and once linked it names a
patient), so every read records an audit entry. The file bytes are not returned
here -- that is `service.retrieve`, which audits its own disclosure.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.documents.models import Document, DocumentStatus
from src.registry.models import Patient
from src.registry.repository import not_deleted


@dataclass(frozen=True, slots=True)
class DocumentView:
    document: Document
    patient_name: str | None


def _statement(clinic_id: uuid.UUID) -> Select[Any]:
    patient = aliased(Patient)
    return (
        select(Document, patient.given_names, patient.family_names)
        .outerjoin(patient, patient.id == Document.patient_id)
        .where(Document.clinic_id == clinic_id, not_deleted(Document.patient_id))
    )


def _to_view(row: Any) -> DocumentView:
    document, given, family = row
    name = f"{given} {family}".strip() if given is not None else None
    return DocumentView(document=document, patient_name=name)


async def list_documents(
    session: AsyncSession, *, clinic_id: uuid.UUID, status: DocumentStatus | None = None
) -> list[DocumentView]:
    statement = _statement(clinic_id).order_by(Document.uploaded_at.desc())
    if status is not None:
        statement = statement.where(Document.status == status)
    views = [_to_view(row) for row in (await session.execute(statement)).all()]
    if views:
        await record_accesses(
            session,
            AccessAction.READ,
            [
                Access(
                    resource="documents",
                    resource_id=str(v.document.id),
                    patient_id=v.document.patient_id,
                )
                for v in views
            ],
        )
    return views


async def get_document(
    session: AsyncSession, *, clinic_id: uuid.UUID, document_id: uuid.UUID
) -> DocumentView | None:
    row = (await session.execute(_statement(clinic_id).where(Document.id == document_id))).first()
    if row is None:
        return None
    view = _to_view(row)
    await record_access(
        session,
        AccessAction.READ,
        Access(
            resource="documents",
            resource_id=str(view.document.id),
            patient_id=view.document.patient_id,
        ),
    )
    return view
