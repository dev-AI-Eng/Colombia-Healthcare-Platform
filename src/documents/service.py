"""The document pipeline: ingest, read, propose, and the staff-confirmed link.

The two exit criteria this milestone can prove on its own live here:

* **No document is linked to a patient without staff confirmation.** `link_to_patient`
  is the only path that sets `patient_id`; `propose_matches` only returns
  candidates for a human to choose from, and OCR never links.
* **Every document access is audit-logged.** Ingest, OCR (a disclosure to the
  engine), proposing matches, linking, reading metadata and retrieving the bytes
  each record an audit entry, like every other patient-data path.

These are sensitive data, so the patient's authorization is asked for at each step: staff
confirm it on upload, when nobody has said yet whose page it is, and from the link onwards the
patient's own live `sensitive_data` consent decides, also before OCR.

The accuracy exit criterion is not decidable here; see `src.documents.ocr`.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.core.crypto import blind_index, decrypt_bytes, encrypt_bytes
from src.core.logging import get_logger
from src.documents.models import DeletionReason, Document, DocumentKind, DocumentStatus
from src.documents.ocr import OcrEngine
from src.identity.models import ConsentPurpose
from src.identity.repository import has_live_consent
from src.registry.models import Patient, PatientDeletionReason
from src.registry.repository import not_deleted

log = get_logger(__name__)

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


class OcrFailed(DocumentError):
    """The engine did not answer. The page was sent, so its disclosure stays on record."""

    def __init__(self) -> None:
        super().__init__("El motor de OCR no pudo leer el documento. Intente de nuevo más tarde.")


class UnsupportedFile(DocumentError):
    def __init__(self) -> None:
        super().__init__("El archivo debe ser una imagen (JPG, PNG o WebP) o un PDF.")


class NotTyped(DocumentError):
    def __init__(self) -> None:
        super().__init__("Solo se puede leer por OCR un documento impreso o mecanografiado.")


class PatientNotFound(DocumentError):
    def __init__(self) -> None:
        super().__init__("No existe ese paciente en esta clínica.")


class NotAuthorized(DocumentError):
    def __init__(self) -> None:
        super().__init__("Confirme que el paciente autorizó el tratamiento de sus datos sensibles.")


class ConsentMissing(DocumentError):
    def __init__(self) -> None:
        super().__init__(
            "El paciente no tiene una autorización vigente para el tratamiento de datos "
            "sensibles. Regístrela en su ficha."
        )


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


def sniff_type(content: bytes) -> str | None:
    """What a scan really is, from its first bytes. The browser's word for it is only a guess."""
    if content.startswith(b"\x89PNG"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "image/webp"
    if content.startswith(b"%PDF-"):
        return "application/pdf"
    return None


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
    content: bytes,
    authorization_confirmed: bool,
    filename: str | None = None,
) -> Document:
    """Store a scanned page, encrypted. Not linked to a patient yet."""
    if not authorization_confirmed:
        raise NotAuthorized()
    mime_type = sniff_type(content)
    if mime_type is None:
        raise UnsupportedFile()
    document = Document(
        clinic_id=clinic_id,
        kind=kind,
        mime_type=mime_type,
        original_filename=filename,
        content_encrypted=encrypt_bytes(content),
        authorization_confirmed=True,
        status=DocumentStatus.UPLOADED,
    )
    session.add(document)
    await session.flush()
    await record_access(
        session,
        AccessAction.CREATE,
        Access(
            resource="documents",
            resource_id=str(document.id),
            detail={"authorization_confirmed": True},
        ),
    )
    await session.flush()
    return document


async def _require(
    session: AsyncSession, *, clinic_id: uuid.UUID, document_id: uuid.UUID
) -> Document:
    document = await session.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.clinic_id == clinic_id,
            not_deleted(Document.patient_id),
        )
    )
    if document is None:
        raise NotFound()
    return document


async def _require_consent(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> None:
    if not await has_live_consent(
        session,
        clinic_id=clinic_id,
        patient_id=patient_id,
        purpose=ConsentPurpose.SENSITIVE_DATA,
    ):
        raise ConsentMissing()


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
    if document.patient_id is not None:
        await _require_consent(session, clinic_id=clinic_id, patient_id=document.patient_id)
    elif not document.authorization_confirmed:
        raise NotAuthorized()

    # The page's bytes go to the engine (rule 8), attributed to the patient if one is
    # already linked. Recorded first: a call that fails has still sent the page.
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
    try:
        document.ocr_text = await asyncio.to_thread(
            engine.extract, decrypt_bytes(document.content_encrypted), mime_type=document.mime_type
        )
    except Exception as error:
        # Its type only: a provider's message can quote the key or the page.
        log.warning("documents.ocr_failed", error=type(error).__name__)
        raise OcrFailed() from None
    if document.patient_id is None:
        document.status = DocumentStatus.EXTRACTED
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
    await _require_consent(session, clinic_id=clinic_id, patient_id=patient_id)
    if document.patient_id not in (None, patient_id):
        # A correction: whoever it was linked to by mistake has it on their record too.
        await record_access(
            session,
            AccessAction.UPDATE,
            Access(
                resource="documents",
                resource_id=str(document.id),
                patient_id=document.patient_id,
                detail={"unlinked": True},
            ),
        )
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


async def delete(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    document_id: uuid.UUID,
    reason: DeletionReason | PatientDeletionReason,
) -> None:
    """Erase the file, its text and its index fields. Backups keep them until they expire.

    Also finds a deleted patient's document, which no other function here does: erasing it is
    part of suppressing their data, and nothing about it is returned.
    """
    document = await session.scalar(
        select(Document)
        .where(Document.id == document_id, Document.clinic_id == clinic_id)
        .with_for_update()
    )
    if document is None:
        raise NotFound()
    await session.delete(document)
    await record_access(
        session,
        AccessAction.DELETE,
        Access(
            resource="documents",
            resource_id=str(document_id),
            patient_id=document.patient_id,
            detail={"reason_code": reason.value},
        ),
    )
    await session.flush()


async def delete_for_patient(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    patient_id: uuid.UUID,
    reason: PatientDeletionReason,
) -> None:
    """Erase every scan linked to this patient, with an entry for each."""
    documents = await session.scalars(
        select(Document.id).where(
            Document.clinic_id == clinic_id, Document.patient_id == patient_id
        )
    )
    for document_id in documents.all():
        await delete(session, clinic_id=clinic_id, document_id=document_id, reason=reason)
