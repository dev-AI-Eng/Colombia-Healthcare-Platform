"""Document management API, mounted at /documents.

Administrator-only (`require_admin`): 401 without a session, 403 for other staff. It serves patient data (a clinical record,
and once linked it names a patient), so the repository audits reads and the
service audits writes, including the disclosure of a page to the OCR engine and
every retrieval of the file bytes (M8 exit criterion 3).

A document is linked to a patient only here, by a staff POST to `/link`; the
`/matches` route proposes candidates and links nothing (exit criterion 2).
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Annotated, NoReturn
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api.dependencies import (
    ClinicScopeDep,
    SessionDep,
    SettingsDep,
    require_admin,
    require_found,
)
from src.core.config import Settings
from src.documents import ocr, repository, service
from src.documents.models import DeletionReason, DocumentKind, DocumentStatus
from src.documents.ocr import OcrEngine
from src.documents.repository import DocumentView

router = APIRouter(
    prefix="/documents",
    tags=["documents (administrator)"],
    dependencies=[Depends(require_admin)],
)

#: Largest scan accepted. The route reads the whole file into memory, so this
#: bounds it; the path is exempt from the global JSON body limit (see app.py).
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024

_STATUS = {
    service.NotFound: status.HTTP_404_NOT_FOUND,
    service.PatientNotFound: status.HTTP_404_NOT_FOUND,
    service.UnsupportedFile: status.HTTP_422_UNPROCESSABLE_CONTENT,
    service.NotTyped: status.HTTP_422_UNPROCESSABLE_CONTENT,
    service.NotAuthorized: status.HTTP_422_UNPROCESSABLE_CONTENT,
    service.ConsentMissing: status.HTTP_409_CONFLICT,
}


def _raise(error: service.DocumentError) -> NoReturn:
    raise HTTPException(
        status_code=_STATUS.get(type(error), status.HTTP_409_CONFLICT), detail=error.detail_es
    )


def _engine(request: Request, settings: Settings) -> OcrEngine | None:
    """The engine to read with: one installed on the app (tests), else the configured one."""
    installed: OcrEngine | None = getattr(request.app.state, "ocr_engine", None)
    return installed if installed is not None else ocr.engine_from(settings)


class DocumentOut(BaseModel):
    id: uuid.UUID
    kind: DocumentKind
    status: DocumentStatus
    mime_type: str
    original_filename: str | None
    patient_id: uuid.UUID | None
    patient_name: str | None
    document_date: date | None
    document_type: str | None
    uploaded_at: datetime
    ocr_text: str | None


class ProposedMatchOut(BaseModel):
    patient_id: uuid.UUID
    given_names: str
    family_names: str
    document_number_masked: str


class LinkIn(BaseModel):
    patient_id: uuid.UUID


class IndexIn(BaseModel):
    document_date: date | None = None
    document_type: Annotated[str | None, Field(max_length=100)] = None


def _to_out(view: DocumentView) -> DocumentOut:
    d = view.document
    return DocumentOut(
        id=d.id,
        kind=d.kind,
        status=d.status,
        mime_type=d.mime_type,
        original_filename=d.original_filename,
        patient_id=d.patient_id,
        patient_name=view.patient_name,
        document_date=d.document_date,
        document_type=d.document_type,
        uploaded_at=d.uploaded_at,
        ocr_text=d.ocr_text,
    )


async def _out(db: SessionDep, clinic_id: uuid.UUID, document_id: uuid.UUID) -> DocumentOut:
    view = require_found(
        await repository.get_document(db, clinic_id=clinic_id, document_id=document_id), "Document"
    )
    return _to_out(view)


@router.get("", response_model=list[DocumentOut], summary="Scanned documents")
async def list_documents(
    db: SessionDep, scope: ClinicScopeDep, status_filter: DocumentStatus | None = None
) -> list[DocumentOut]:
    views = await repository.list_documents(db, clinic_id=scope.clinic_id, status=status_filter)
    return [_to_out(v) for v in views]


@router.post(
    "",
    response_model=DocumentOut,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a scanned document",
)
async def upload(
    db: SessionDep,
    scope: ClinicScopeDep,
    kind: Annotated[DocumentKind, Form()],
    file: Annotated[UploadFile, File(description="A scanned page (image or PDF).")],
    authorization_confirmed: Annotated[
        bool,
        Form(description="The patient authorized the clinic to keep and read this record."),
    ] = False,
) -> DocumentOut:
    content = await file.read(MAX_DOCUMENT_BYTES + 1)
    if len(content) > MAX_DOCUMENT_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "El archivo supera el tamaño permitido."
        )
    try:
        document = await service.ingest(
            db,
            clinic_id=scope.clinic_id,
            kind=kind,
            content=content,
            authorization_confirmed=authorization_confirmed,
            filename=file.filename,
        )
    except service.DocumentError as error:
        _raise(error)
    return await _out(db, scope.clinic_id, document.id)


@router.get("/{document_id}", response_model=DocumentOut, summary="One document's metadata")
async def get_one(db: SessionDep, scope: ClinicScopeDep, document_id: uuid.UUID) -> DocumentOut:
    return await _out(db, scope.clinic_id, document_id)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Erase a scanned document, saying why (audited)",
)
async def delete(
    db: SessionDep, scope: ClinicScopeDep, document_id: uuid.UUID, reason: DeletionReason
) -> None:
    try:
        await service.delete(db, clinic_id=scope.clinic_id, document_id=document_id, reason=reason)
    except service.DocumentError as error:
        _raise(error)


@router.post("/{document_id}/ocr", response_model=DocumentOut, summary="Read a typed page by OCR")
async def run_ocr(
    request: Request,
    settings: SettingsDep,
    db: SessionDep,
    scope: ClinicScopeDep,
    document_id: uuid.UUID,
) -> DocumentOut | JSONResponse:
    try:
        await service.run_ocr(
            db,
            clinic_id=scope.clinic_id,
            document_id=document_id,
            engine=_engine(request, settings),
        )
    except service.OcrFailed as error:
        # Returned and not raised: raising would undo the entry that the page left the clinic.
        return JSONResponse({"detail": error.detail_es}, status.HTTP_409_CONFLICT)
    except service.DocumentError as error:
        _raise(error)
    return await _out(db, scope.clinic_id, document_id)


@router.get(
    "/{document_id}/matches",
    response_model=list[ProposedMatchOut],
    summary="Proposed patient matches from the OCR text (links nothing)",
)
async def matches(
    db: SessionDep, scope: ClinicScopeDep, document_id: uuid.UUID
) -> list[ProposedMatchOut]:
    try:
        found = await service.propose_matches(
            db, clinic_id=scope.clinic_id, document_id=document_id
        )
    except service.DocumentError as error:
        _raise(error)
    return [
        ProposedMatchOut(
            patient_id=m.patient_id,
            given_names=m.given_names,
            family_names=m.family_names,
            document_number_masked=m.document_number_masked,
        )
        for m in found
    ]


@router.post(
    "/{document_id}/link",
    response_model=DocumentOut,
    summary="Confirm the patient a document belongs to",
)
async def link(
    db: SessionDep, scope: ClinicScopeDep, document_id: uuid.UUID, body: LinkIn
) -> DocumentOut:
    try:
        await service.link_to_patient(
            db, clinic_id=scope.clinic_id, document_id=document_id, patient_id=body.patient_id
        )
    except service.DocumentError as error:
        _raise(error)
    return await _out(db, scope.clinic_id, document_id)


@router.post(
    "/{document_id}/index",
    response_model=DocumentOut,
    summary="Set the staff-entered index fields",
)
async def set_index(
    db: SessionDep, scope: ClinicScopeDep, document_id: uuid.UUID, body: IndexIn
) -> DocumentOut:
    try:
        await service.set_index_fields(
            db,
            clinic_id=scope.clinic_id,
            document_id=document_id,
            document_date=body.document_date,
            document_type=body.document_type,
        )
    except service.DocumentError as error:
        _raise(error)
    return await _out(db, scope.clinic_id, document_id)


@router.get("/{document_id}/content", summary="Download the decrypted file (audited)")
async def content(db: SessionDep, scope: ClinicScopeDep, document_id: uuid.UUID) -> Response:
    try:
        retrieved = await service.retrieve(db, clinic_id=scope.clinic_id, document_id=document_id)
    except service.DocumentError as error:
        _raise(error)
    disposition = "attachment"
    if retrieved.filename:
        # Percent-encoded: a header holds neither every letter nor a quote inside quotes.
        disposition = f"attachment; filename*=UTF-8''{quote(retrieved.filename, safe='')}"
    return Response(
        content=retrieved.content,
        media_type=retrieved.mime_type,
        headers={"Content-Disposition": disposition},
    )


__all__ = ["router"]
