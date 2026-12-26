"""Telemedicine API (M9).

Two routers, both mounted at /telemedicine:

* `router` -- administrator-only (`require_admin`): 401 without a session, 403
  for other staff. Staff enable a session on a confirmed appointment, see when the
  worker e-mailed each link, copy the ones to hand over, and close the session. Every
  read and write is audited against the patient.
* `public_router` -- the token-gated join link itself. It carries no session:
  the unguessable token is the authority, the clinic id scopes the lookup, and
  the route enforces the time box before redirecting to the provider's room. The
  disclosure is audited under the request's default (system) context.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import NoReturn

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from src.api.dependencies import (
    ClinicScopeDep,
    SessionDep,
    SettingsDep,
    require_admin,
    require_found,
)
from src.core.config import Settings
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.core.timezones import BOGOTA
from src.telemedicine import repository, service
from src.telemedicine.models import TelemedicineSession, TelemedicineStatus
from src.telemedicine.provider import VideoProvider, provider_from
from src.telemedicine.repository import SessionView

router = APIRouter(
    prefix="/telemedicine",
    tags=["telemedicine (administrator)"],
    dependencies=[Depends(require_admin)],
)
public_router = APIRouter(prefix="/telemedicine", tags=["telemedicine (public link)"])

_STATUS = {
    service.NotFound: status.HTTP_404_NOT_FOUND,
    service.AppointmentNotFound: status.HTTP_404_NOT_FOUND,
    service.NotConfirmed: status.HTTP_409_CONFLICT,
    service.ConsentMissing: status.HTTP_409_CONFLICT,
    service.ProviderMissing: status.HTTP_409_CONFLICT,
    service.LinkExpired: status.HTTP_410_GONE,
}


def _raise(error: service.TelemedicineError) -> NoReturn:
    raise HTTPException(
        status_code=_STATUS.get(type(error), status.HTTP_409_CONFLICT), detail=error.detail_es
    )


def _provider(request: Request, settings: Settings) -> VideoProvider | None:
    """The provider to mint rooms with: one installed on the app (tests), else the configured one."""
    installed: VideoProvider | None = getattr(request.app.state, "video_provider", None)
    return installed if installed is not None else provider_from(settings)


class EnableIn(BaseModel):
    appointment_id: uuid.UUID


class SessionOut(BaseModel):
    id: uuid.UUID
    appointment_id: uuid.UUID
    patient_id: uuid.UUID
    patient_name: str | None
    status: TelemedicineStatus
    provider: str
    valid_from: datetime
    valid_until: datetime
    patient_joined_at: datetime | None
    doctor_joined_at: datetime | None
    created_at: datetime
    #: When each link was e-mailed. Null: staff hand it over.
    patient_link_sent_at: datetime | None
    doctor_link_sent_at: datetime | None
    #: The time-boxed join links.
    patient_link: str
    doctor_link: str


def _out(
    telemedicine: TelemedicineSession, settings: Settings, patient_name: str | None
) -> SessionOut:
    base = settings.app_base_url
    return SessionOut(
        id=telemedicine.id,
        appointment_id=telemedicine.appointment_id,
        patient_id=telemedicine.patient_id,
        patient_name=patient_name,
        status=telemedicine.status,
        provider=telemedicine.provider,
        valid_from=telemedicine.valid_from,
        valid_until=telemedicine.valid_until,
        patient_joined_at=telemedicine.patient_joined_at,
        doctor_joined_at=telemedicine.doctor_joined_at,
        created_at=telemedicine.created_at,
        patient_link_sent_at=telemedicine.patient_link_sent_at,
        doctor_link_sent_at=telemedicine.doctor_link_sent_at,
        patient_link=service.join_link(base, telemedicine.clinic_id, telemedicine.patient_token),
        doctor_link=service.join_link(base, telemedicine.clinic_id, telemedicine.doctor_token),
    )


def _view_out(view: SessionView, settings: Settings) -> SessionOut:
    return _out(view.session, settings, view.patient_name)


@router.get("/sessions", response_model=list[SessionOut], summary="Telemedicine sessions")
async def list_sessions(
    db: SessionDep, scope: ClinicScopeDep, settings: SettingsDep
) -> list[SessionOut]:
    views = await repository.list_sessions(db, clinic_id=scope.clinic_id)
    return [_view_out(v, settings) for v in views]


@router.post(
    "/sessions",
    response_model=SessionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Enable telemedicine on a confirmed appointment",
)
async def enable(
    request: Request,
    db: SessionDep,
    scope: ClinicScopeDep,
    settings: SettingsDep,
    body: EnableIn,
) -> SessionOut:
    try:
        telemedicine = await service.enable(
            db,
            clinic_id=scope.clinic_id,
            appointment_id=body.appointment_id,
            provider=_provider(request, settings),
            now=datetime.now(tz=BOGOTA),
        )
    except service.TelemedicineError as error:
        _raise(error)
    view = require_found(
        await repository.get_session(db, clinic_id=scope.clinic_id, session_id=telemedicine.id),
        "Telemedicine session",
    )
    return _view_out(view, settings)


@router.get("/sessions/{session_id}", response_model=SessionOut, summary="One telemedicine session")
async def get_one(
    db: SessionDep, scope: ClinicScopeDep, settings: SettingsDep, session_id: uuid.UUID
) -> SessionOut:
    view = require_found(
        await repository.get_session(db, clinic_id=scope.clinic_id, session_id=session_id),
        "Telemedicine session",
    )
    return _view_out(view, settings)


@router.post(
    "/sessions/{session_id}/complete",
    response_model=SessionOut,
    summary="Close a telemedicine session",
)
async def complete(
    db: SessionDep, scope: ClinicScopeDep, settings: SettingsDep, session_id: uuid.UUID
) -> SessionOut:
    try:
        await service.complete(db, clinic_id=scope.clinic_id, session_id=session_id)
    except service.TelemedicineError as error:
        _raise(error)
    view = require_found(
        await repository.get_session(db, clinic_id=scope.clinic_id, session_id=session_id),
        "Telemedicine session",
    )
    return _view_out(view, settings)


@public_router.get(
    "/join/{clinic_id}/{token}",
    summary="Follow a time-boxed join link (public, token-gated)",
)
async def join(db: SessionDep, clinic_id: uuid.UUID, token: str) -> RedirectResponse:
    # No session: the token is the authority and the clinic id scopes the lookup.
    await apply_clinic_scope(db, ClinicScope(clinic_id=clinic_id))
    try:
        joined = await service.join(
            db, clinic_id=clinic_id, token=token, now=datetime.now(tz=BOGOTA)
        )
    except service.TelemedicineError as error:
        _raise(error)
    return RedirectResponse(joined.url, status_code=status.HTTP_302_FOUND)


__all__ = ["public_router", "router"]
