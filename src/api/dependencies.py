"""Reusable FastAPI dependency declarations: the session, who is asking, and which clinic.

Who is asking comes first. `current_user` resolves the session cookie, and everything else
follows from it: the clinic is the account's, never the request's; the audit log is told the
account; and the role decides what may be asked. Every router that serves the dashboard
depends on it, so a route that forgets to ask for its clinic still refuses a stranger.
"""

from __future__ import annotations

import dataclasses
import uuid
from datetime import UTC, date, datetime
from typing import Annotated, Final, NoReturn

from fastapi import Cookie, Depends, HTTPException, Query, Request, Response, status
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts import service as accounts
from src.accounts.service import CurrentUser
from src.audit.context import DENIED, AccessAction, ActorKind, AuditContext, set_context
from src.audit.service import Access, record_access
from src.core.config import Settings, get_settings
from src.core.db import get_session
from src.core.pagination import PageRequest
from src.core.tenancy import ClinicScope

MAX_PAGE_SIZE = 200

#: The dashboard forwards this cookie from the browser. `src/lib/constants.ts` there names it too.
SESSION_COOKIE: Final = "clinic_session"
STAFF_PURPOSE: Final = "staff_dashboard"
SIGN_IN_FIRST: Final = "Inicie sesión para continuar."
ADMIN_ONLY: Final = "Esta sección es solo para la administración de la clínica."


#: A calendar day somebody may ask about. Bounded so that the day after it exists too.
Day = Annotated[date, Field(ge=date(2000, 1, 1), le=date(2100, 12, 31))]

_FILE_TYPES: Final = {
    "csv": "text/csv; charset=utf-8",
    "pdf": "application/pdf",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def download(content: bytes, *, name: str) -> Response:
    """A file to save, of the type its name says."""
    return Response(
        content=content,
        media_type=_FILE_TYPES[name.rpartition(".")[2]],
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


def page_request(
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE, description="Page size")] = 50,
    offset: Annotated[int, Query(ge=0, description="Rows to skip")] = 0,
) -> PageRequest:
    return PageRequest(limit=limit, offset=offset)


# scope="function" (FastAPI >= 0.121) closes the session when the endpoint returns,
# before the response is sent. With the default scope it would close after the
# response, so a failed commit could lose audit entries for data already delivered.
SessionDep = Annotated[AsyncSession, Depends(get_session, scope="function")]
SettingsDep = Annotated[Settings, Depends(get_settings)]
PageDep = Annotated[PageRequest, Depends(page_request)]


async def current_user(
    request: Request,
    session: SessionDep,
    token: Annotated[str | None, Cookie(alias=SESSION_COOKIE)] = None,
) -> CurrentUser:
    """The signed-in member of staff, with their clinic bound to this transaction.

    Binding the clinic here, from the account, is what row-level security compares against.
    A session still waiting for its second factor is not a session.
    """
    user = (
        await accounts.authenticate(session, token=token, now=datetime.now(UTC)) if token else None
    )
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, SIGN_IN_FIRST)
    # Replaces the middleware's default context for the rest of this request; the middleware
    # restores the variable afterwards, which discards this one as well.
    set_context(
        AuditContext(
            actor_kind=ActorKind.STAFF,
            actor_id=str(user.id),
            clinic_id=user.clinic_id,
            purpose=STAFF_PURPOSE,
            channel=accounts.STAFF_CHANNEL,
            request_id=request.state.request_id,
            ip=request.client.host if request.client else None,
        )
    )
    return user


UserDep = Annotated[CurrentUser, Depends(current_user)]


async def refuse(
    session: AsyncSession,
    status_code: int,
    detail: str,
    *,
    action: AccessAction,
    access: Access,
) -> NoReturn:
    """Answer no, and leave a record of it.

    Commits before raising, because the exception rolls back whatever the request had
    pending and the record would go with it. Call it before writing anything else.
    """
    await record_access(session, action, dataclasses.replace(access, outcome=DENIED))
    await session.commit()
    raise HTTPException(status_code, detail)


async def require_admin(request: Request, session: SessionDep, user: UserDep) -> CurrentUser:
    """A clinic administrator, or 403 with a record of the attempt."""
    if not user.is_admin:
        await refuse(
            session,
            status.HTTP_403_FORBIDDEN,
            ADMIN_ONLY,
            action=AccessAction.READ if request.method == "GET" else AccessAction.UPDATE,
            access=Access(resource="admin_route", resource_id=request.url.path[:100]),
        )
    return user


AdminDep = Annotated[CurrentUser, Depends(require_admin)]


async def clinic_scope(
    user: UserDep,
    clinic_id: Annotated[
        uuid.UUID | None,
        Query(description="Optional. If sent, it must be the clinic of the signed-in account"),
    ] = None,
) -> ClinicScope:
    """The clinic of the account that is asking.

    `clinic_id` is accepted because callers written before accounts existed send it. It can
    only agree: another clinic, real or not, is a 404, so an id does not say which exist.
    """
    if clinic_id is not None and clinic_id != user.clinic_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "clinic not found")
    return ClinicScope(clinic_id=user.clinic_id)


ClinicScopeDep = Annotated[ClinicScope, Depends(clinic_scope)]


def synthetic_only(settings: SettingsDep) -> None:
    """404 where the data is not synthetic: a developer's convenience, not part of the product."""
    if not settings.synthetic_data_mode:
        raise HTTPException(status.HTTP_404_NOT_FOUND)


def no_real_patients(settings: SettingsDep) -> None:
    """404 once real patients are allowed.

    The simulator types a patient's words for them, and what it does to an appointment is real.
    """
    if settings.allow_real_patient_data:
        raise HTTPException(status.HTTP_404_NOT_FOUND)


def require_found[T](value: T | None, what: str) -> T:
    """Return the value, or raise 404. Also covers rows hidden by clinic scope."""
    if value is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"{what} not found")
    return value
