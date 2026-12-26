"""The controlled export of patient identifiers in full (ADR-13). Administrators only.

Two refusals carry the weight: no request goes in without the person's password and a code
from their phone, and no file comes out except once, to whoever asked for it.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated, Final, Self

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, StringConstraints, model_validator

from src.accounts import service as accounts
from src.accounts.service import CurrentUser
from src.api.auth import STEP_UP_REFUSED, Code, Password
from src.api.dependencies import (
    AdminDep,
    Day,
    PageDep,
    SessionDep,
    download,
    refuse,
    require_admin,
    require_found,
)
from src.api.review.live import TOPIC_EXPORTS, notify
from src.api.review.schemas import Page
from src.audit.context import AccessAction
from src.audit.service import Access
from src.exports import service as exports
from src.exports.models import DataExport, ExportFormat, ExportReason, ExportStatus
from src.exports.service import ExportError

router = APIRouter(prefix="/exports", dependencies=[Depends(require_admin)])

OWN_REQUEST: Final = "Otra persona de la administración debe decidir sobre su solicitud."
NOT_YOURS: Final = "Solo quien pidió esta exportación puede descargarla."
NOT_READY: Final = "Esta exportación no tiene un archivo para descargar."
TOO_NEW: Final = (
    "Su acceso tenía menos de tres días cuando se hizo esta solicitud. Debe aprobarla otra "
    "persona de la administración, o pedirse de nuevo más adelante."
)
LINK_OVER: Final = "Este enlace ya se usó o venció. Pida uno nuevo desde la lista."


class StepUpIn(BaseModel):
    """Who is asking, proved again in the request itself. Nothing remembers it afterwards."""

    password: Password
    code: Code


class ExportIn(StepUpIn):
    starts_on: Day
    ends_on: Day
    format: ExportFormat
    reason_code: ExportReason
    justification: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=20, max_length=2000)
    ]
    #: The request, letter or case this answers.
    ticket_reference: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.ends_on < self.starts_on:
            raise ValueError("ends_on must not precede starts_on")
        return self


class ExportOut(BaseModel):
    id: uuid.UUID
    status: ExportStatus
    requested_by: uuid.UUID
    requested_by_name: str | None
    requested_at: dt.datetime
    starts_on: dt.date
    ends_on: dt.date
    format: ExportFormat
    reason_code: ExportReason
    justification: str
    ticket_reference: str
    decided_by_name: str | None
    decided_at: dt.datetime | None
    generated_at: dt.datetime | None
    row_count: int | None
    sha256: str | None
    expires_at: dt.datetime | None
    downloaded_at: dt.datetime | None
    #: Whether this account asked for it, and so may download it.
    mine: bool
    #: Whether this account may approve or reject it.
    can_decide: bool


async def _describe(
    session: SessionDep, user: CurrentUser, found: list[DataExport]
) -> list[ExportOut]:
    who = await accounts.names(session, clinic_id=user.clinic_id)
    return [
        ExportOut(
            id=export.id,
            status=export.status,
            requested_by=export.requested_by,
            requested_by_name=who.get(str(export.requested_by)),
            requested_at=export.requested_at,
            starts_on=export.starts_on,
            ends_on=export.ends_on,
            format=export.format,
            reason_code=export.reason_code,
            justification=export.justification,
            ticket_reference=export.ticket_reference,
            decided_by_name=who.get(str(export.decided_by)),
            decided_at=export.decided_at,
            generated_at=export.generated_at,
            row_count=export.row_count,
            sha256=export.sha256,
            expires_at=export.expires_at,
            downloaded_at=export.downloaded_at,
            mine=export.requested_by == user.id,
            can_decide=(
                export.status is ExportStatus.PENDING_APPROVAL and export.requested_by != user.id
            ),
        )
        for export in found
    ]


async def _afterwards(clinic_id: uuid.UUID, export_id: uuid.UUID) -> None:
    """Once the answer has gone out: make the file, if it is approved, and tell the open screens
    that the list changed. A file the worker makes instead reaches them by their timed refresh."""
    await exports.generate(clinic_id, export_id)
    notify(clinic_id, TOPIC_EXPORTS)


def _about(export_id: uuid.UUID | None = None) -> Access:
    return Access(resource=exports.RESOURCE, resource_id=str(export_id) if export_id else None)


async def _prove(
    session: SessionDep,
    user: CurrentUser,
    body: StepUpIn,
    *,
    action: AccessAction,
    access: Access,
    now: dt.datetime,
) -> None:
    """Go on only if the password and the code are this person's, and leave a record if not."""
    if not await accounts.verify_step_up(
        session, user, password=body.password, code=body.code, now=now
    ):
        await refuse(
            session, status.HTTP_403_FORBIDDEN, STEP_UP_REFUSED, action=action, access=access
        )


@router.get("", response_model=Page[ExportOut], summary="Every export asked for, newest first")
async def list_exports(session: SessionDep, admin: AdminDep, page: PageDep) -> Page[ExportOut]:
    found = await exports.list_exports(
        session, clinic_id=admin.clinic_id, page=page, now=dt.datetime.now(dt.UTC)
    )
    return Page[ExportOut](
        items=await _describe(session, admin, found.items),
        total=found.total,
        limit=found.limit,
        offset=found.offset,
    )


@router.post(
    "",
    response_model=ExportOut,
    status_code=status.HTTP_201_CREATED,
    summary="Ask for the full data of the patients of a range of dates",
    responses={
        403: {"description": "The password or the code is not right."},
        409: {"description": "The clinic asks for a second administrator and has none."},
    },
)
async def request_export(
    session: SessionDep, admin: AdminDep, body: ExportIn, afterwards: BackgroundTasks
) -> ExportOut:
    """The file is made after this answers. In a clinic with a second approver, after they
    approve."""
    now = dt.datetime.now(dt.UTC)
    await _prove(session, admin, body, action=AccessAction.EXPORT_REQUEST, access=_about(), now=now)
    try:
        export = await exports.request(
            session,
            admin,
            starts_on=body.starts_on,
            ends_on=body.ends_on,
            file_format=body.format,
            reason_code=body.reason_code,
            justification=body.justification,
            ticket_reference=body.ticket_reference,
            now=now,
        )
    except ExportError as error:
        # What was proved stays used: a code is good once, whatever the answer.
        await session.commit()
        raise HTTPException(status.HTTP_409_CONFLICT, error.detail_es) from error
    afterwards.add_task(_afterwards, admin.clinic_id, export.id)
    return (await _describe(session, admin, [export]))[0]


async def _to_decide(
    session: SessionDep, admin: CurrentUser, export_id: uuid.UUID, action: AccessAction
) -> None:
    export = require_found(
        await exports.find(session, clinic_id=admin.clinic_id, export_id=export_id), "Export"
    )
    if export.requested_by == admin.id:
        await refuse(
            session,
            status.HTTP_403_FORBIDDEN,
            OWN_REQUEST,
            action=action,
            access=_about(export_id),
        )
    if action is AccessAction.EXPORT_APPROVE and not await exports.may_approve(
        session, admin, export
    ):
        await refuse(
            session,
            status.HTTP_403_FORBIDDEN,
            TOO_NEW,
            action=action,
            access=_about(export_id),
        )


async def _decide(
    session: SessionDep, admin: CurrentUser, export_id: uuid.UUID, *, approve: bool
) -> ExportOut:
    try:
        export = require_found(
            await exports.decide(
                session, admin, export_id, approve=approve, now=dt.datetime.now(dt.UTC)
            ),
            "Export",
        )
    except ExportError as error:
        # What was proved stays used: a code is good once, whatever the answer.
        await session.commit()
        raise HTTPException(status.HTTP_409_CONFLICT, error.detail_es) from error
    return (await _describe(session, admin, [export]))[0]


@router.post(
    "/{export_id}/approve", response_model=ExportOut, summary="Approve somebody else's request"
)
async def approve_export(
    session: SessionDep,
    admin: AdminDep,
    export_id: uuid.UUID,
    body: StepUpIn,
    afterwards: BackgroundTasks,
) -> ExportOut:
    action = AccessAction.EXPORT_APPROVE
    await _to_decide(session, admin, export_id, action)
    await _prove(
        session,
        admin,
        body,
        action=action,
        access=_about(export_id),
        now=dt.datetime.now(dt.UTC),
    )
    approved = await _decide(session, admin, export_id, approve=True)
    afterwards.add_task(_afterwards, admin.clinic_id, export_id)
    return approved


@router.post(
    "/{export_id}/reject", response_model=ExportOut, summary="Reject somebody else's request"
)
async def reject_export(
    session: SessionDep, admin: AdminDep, export_id: uuid.UUID, afterwards: BackgroundTasks
) -> ExportOut:
    await _to_decide(session, admin, export_id, AccessAction.EXPORT_REJECT)
    rejected = await _decide(session, admin, export_id, approve=False)
    afterwards.add_task(_afterwards, admin.clinic_id, export_id)
    return rejected


class LinkOut(BaseModel):
    token: str
    expires_at: dt.datetime


async def _own(session: SessionDep, admin: CurrentUser, export_id: uuid.UUID) -> None:
    export = require_found(
        await exports.find(session, clinic_id=admin.clinic_id, export_id=export_id), "Export"
    )
    if export.requested_by != admin.id:
        await refuse(
            session,
            status.HTTP_403_FORBIDDEN,
            NOT_YOURS,
            action=AccessAction.EXPORT_DOWNLOAD,
            access=_about(export_id),
        )


@router.post(
    "/{export_id}/link", response_model=LinkOut, summary="A link to the file, for 15 minutes"
)
async def link_to_export(session: SessionDep, admin: AdminDep, export_id: uuid.UUID) -> LinkOut:
    """Replaces the previous link, if any."""
    await _own(session, admin, export_id)
    link = await exports.new_link(session, admin, export_id, now=dt.datetime.now(dt.UTC))
    if link is None:
        raise HTTPException(status.HTTP_409_CONFLICT, NOT_READY)
    return LinkOut(token=link.token, expires_at=link.expires_at)


@router.get(
    "/{export_id}/download",
    response_class=Response,
    summary="The file, once",
    responses={410: {"description": "The link was used, replaced or has expired."}},
)
async def download_export(
    session: SessionDep,
    admin: AdminDep,
    export_id: uuid.UUID,
    token: Annotated[str, Query(min_length=20, max_length=100)],
) -> Response:
    """Handing it over erases it here. A copy that was lost on the way is asked for again."""
    await _own(session, admin, export_id)
    file = await exports.take(session, admin, export_id, token, now=dt.datetime.now(dt.UTC))
    if file is None:
        await refuse(
            session,
            status.HTTP_410_GONE,
            LINK_OVER,
            action=AccessAction.EXPORT_DOWNLOAD,
            access=_about(export_id),
        )
    return download(file.content, name=file.name)
