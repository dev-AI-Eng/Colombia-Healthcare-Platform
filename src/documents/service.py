"""The document pipeline: ingest, read, propose, and the staff-confirmed link.

The two exit criteria this milestone can prove on its own live here:

* **No document is linked to a patient without staff confirmation.** `link_to_patient`
  is the only path that sets `patient_id`; `propose_matches` only returns
  candidates for a human to choose from, and OCR never links.
* **Every document access is audit-logged.** Ingest, OCR (a disclosure to the
  engine), proposing matches, linking, reading metadata and retrieving the bytes
  each record an audit entry, like every other patient-data path.

The accuracy exit criterion is not decidable here; see `src.documents.ocr`.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.core.crypto import blind_index, decrypt_bytes, encrypt_bytes
from src.documents.models import Document, DocumentKind, DocumentStatus
from src.documents.ocr import OcrEngine
from src.registry.models import Patient

#: A run of digits (6-10 after stripping dots and spaces) that could be a cédula.
_DIGIT_GROUP = re.compile(r"\d[\d.\s]{4,20}\d")


class DocumentError(Exception):
    """A document write refused on a rule. Carries Spanish for staff."""

    def __init__(self, detail_es: str) -> None:
        super().__init__(detail_es)
        self.detail_es = detail_es


class NotFound(DocumentError):
    def __init__(self) -> None:
        super().__init__("No existe ese documento.")


class OcrUnavailable(DocumentError):
    def __init__(self) -> None:
        super().__init__("No hay un motor de OCR configurado.")


class NotTyped(DocumentError):
    def __init__(self) -> None:
        super().__init__("Solo se puede leer por OCR un documento impreso o mecanografiado.")


class PatientNotFound(DocumentError):
    def __init__(self) -> None:
        super().__init__("No existe ese paciente en esta clínica.")


@dataclass(frozen=True, slots=True)
class ProposedMatch:
    patient_id: uuid.UUID
    given_names: str
    family_names: str
    document_number_masked: str


@dataclass(frozen=True, slots=True)
class Retrieved:
    content: bytes
    mime_type: str
    filename: str | None


def candidate_document_numbers(text: str) -> list[str]:
    """Digit runs in the text that could be a Colombian document number, de-duplicated."""
    found: list[str] = []
    for match in _DIGIT_GROUP.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 6 <= len(digits) <= 10 and digits not in found:
            found.append(digits)
    return found


async def ingest(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    kind: DocumentKind,
    mime_type: str,
    content: bytes,
    filename: str | None = None,
) -> Document:
    """Store a scanned page, encrypted. Not linked to a patient yet."""
    document = Document(
        clinic_id=clinic_id,
        kind=kind,
        mime_type=mime_type,
        original_filename=filename,
        content_encrypted=encrypt_bytes(content),
        status=DocumentStatus.UPLOADED,
    )
    session.add(document)
    await session.flush()
    await record_access(
        session,
        AccessAction.CREATE,
        Access(resource="documents", resource_id=str(document.id)),
    )
    await session.flush()
    return document


async def _require(
    session: AsyncSession, *, clinic_id: uuid.UUID, document_id: uuid.UUID
) -> Document:
    document = await session.scalar(
        select(Document).where(Document.id == document_id, Document.clinic_id == clinic_id)
    )
    if document is None:
        raise NotFound()
    return document


async def run_ocr(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    document_id: uuid.UUID,
    engine: OcrEngine | None,
) -> Document:
    """Read a typed page into `ocr_text`. Reading through the engine is a disclosure."""
    if engine is None:
        raise OcrUnavailable()
    document = await _require(session, clinic_id=clinic_id, document_id=document_id)
    if document.kind != DocumentKind.TYPED:
        raise NotTyped()

    text = engine.extract(decrypt_bytes(document.content_encrypted), mime_type=document.mime_type)
    document.ocr_text = text
    document.status = DocumentStatus.EXTRACTED
    # The page's bytes were disclosed to the engine (rule 8), attributed to the patient
    # if one is already linked.
    await record_access(
        session,
        AccessAction.DISCLOSE,
        Access(
            resource="documents",
            resource_id=str(document.id),
            patient_id=document.patient_id,
            processor="ocr",
            processor_model=engine.model,
            fields_disclosed=("image",),
        ),
    )
    await session.flush()
    return document


async def propose_matches(
    session: AsyncSession, *, clinic_id: uuid.UUID, document_id: uuid.UUID
) -> list[ProposedMatch]:
    """Patients whose document number appears in the OCR text. Proposals, not a link."""
    document = await _require(session, clinic_id=clinic_id, document_id=document_id)
    await record_access(
        session,
        AccessAction.READ,
        Access(resource="documents", resource_id=str(document.id), patient_id=document.patient_id),
    )
    if not document.ocr_text:
        return []
    numbers = candidate_document_numbers(document.ocr_text)
    if not numbers:
        return []
    indexes = [blind_index(number) for number in numbers]
    patients = (
        await session.scalars(
            select(Patient).where(
                Patient.clinic_id == clinic_id,
                Patient.deleted_at.is_(None),
                Patient.document_number_bidx.in_(indexes),
            )
        )
    ).all()
    if patients:
        await record_accesses(
            session,
            AccessAction.READ,
            [Access(resource="patients", resource_id=str(p.id), patient_id=p.id) for p in patients],
        )
    return [
        ProposedMatch(
            patient_id=p.id,
            given_names=p.given_names,
            family_names=p.family_names,
            document_number_masked="******" + p.document_number[-4:],
        )
        for p in patients
    ]


async def link_to_patient(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    document_id: uuid.UUID,
    patient_id: uuid.UUID,
) -> Document:
    """Attach a document to a patient. This is the staff confirmation (exit criterion)."""
    document = await _require(session, clinic_id=clinic_id, document_id=document_id)
    patient = await session.scalar(
        select(Patient.id).where(
            Patient.id == patient_id,
            Patient.clinic_id == clinic_id,
            Patient.deleted_at.is_(None),
        )
    )
    if patient is None:
        raise PatientNotFound()
    document.patient_id = patient_id
    document.status = DocumentStatus.LINKED
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="documents", resource_id=str(document.id), patient_id=patient_id),
    )
    await session.flush()
    return document


async def set_index_fields(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    document_id: uuid.UUID,
    document_date: date | None,
    document_type: str | None,
) -> Document:
    """Staff-entered index fields, used mainly for handwritten pages."""
    document = await _require(session, clinic_id=clinic_id, document_id=document_id)
    document.document_date = document_date
    document.document_type = document_type
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="documents", resource_id=str(document.id), patient_id=document.patient_id),
    )
    await session.flush()
    return document


async def retrieve(
    session: AsyncSession, *, clinic_id: uuid.UUID, document_id: uuid.UUID
) -> Retrieved:
    """Decrypt and return the file bytes. Retrieval is an access, so it is audited."""
    document = await _require(session, clinic_id=clinic_id, document_id=document_id)
    await record_access(
        session,
        AccessAction.READ,
        Access(resource="documents", resource_id=str(document.id), patient_id=document.patient_id),
    )
    return Retrieved(
        content=decrypt_bytes(document.content_encrypted),
        mime_type=document.mime_type,
        filename=document.original_filename,
    )
