"""Surgical scheduling API, mounted at /surgical.

Behind the same gate as the review and onboarding APIs: synthetic-data mode
only, loopback-only while that is on. It serves patient data (a surgery names
its patient), so the repository audits every read and the service audits every
write.

The dual-approval confirmation, the resource-conflict refusal and the
night-shift rule are enforced in `src.surgical.service`; this layer only maps a
refused rule to an HTTP status.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.dialects.postgresql import Range

from src.api.dependencies import ClinicScopeDep, SessionDep, require_found
from src.api.review.access import require_synthetic_review
from src.core.timezones import BOGOTA
from src.surgical import repository, service
from src.surgical.models import ApprovalRole, SurgeryPriority, SurgeryStatus
from src.surgical.repository import SurgeryView

router = APIRouter(
    prefix="/surgical",
    tags=["surgical (synthetic data only)"],
    dependencies=[Depends(require_synthetic_review)],
)

#: A refused rule's HTTP status. Everything is a conflict except the night-shift
#: rule, which is a rejected input.
_STATUS: dict[type[service.SurgicalError], int] = {
    service.NightShiftRestricted: status.HTTP_422_UNPROCESSABLE_CONTENT
}


def _raise(error: service.SurgicalError) -> None:
    code = _STATUS.get(type(error), status.HTTP_409_CONFLICT)
    raise HTTPException(status_code=code, detail=error.detail_es)


# --------------------------------------------------------------------- schemas


class SupplyOut(BaseModel):
    item: str
    checked: bool


class SurgeryOut(BaseModel):
    id: uuid.UUID
    status: SurgeryStatus
    priority: SurgeryPriority
    specialty: str
    patient_name: str
    surgeon_name: str
    room_name: str | None
    anesthesiologist_id: uuid.UUID | None
    starts_at: datetime | None
    ends_at: datetime | None


class RoomOut(BaseModel):
    id: uuid.UUID
    name: str
    active: bool


class AnesthesiologistOut(BaseModel):
    doctor_id: uuid.UUID
    name: str
    active: bool


class RequestSurgeryIn(BaseModel):
    patient_id: uuid.UUID
    surgeon_id: uuid.UUID
    specialty: str = Field(min_length=1, max_length=100)
    priority: SurgeryPriority
    supplies: list[str] = Field(default_factory=list)


class ScheduleIn(BaseModel):
    room_id: uuid.UUID
    starts_at: datetime
    ends_at: datetime
    anesthesiologist_id: uuid.UUID | None = None


class ApproveIn(BaseModel):
    role: ApprovalRole
    approver_doctor_id: uuid.UUID


class ChecklistIn(BaseModel):
    item: str
    checked: bool


def _to_out(view: SurgeryView) -> SurgeryOut:
    during = view.surgery.during
    return SurgeryOut(
        id=view.surgery.id,
        status=view.surgery.status,
        priority=view.surgery.priority,
        specialty=view.surgery.specialty,
        patient_name=f"{view.patient_given_names} {view.patient_family_names}".strip(),
        surgeon_name=view.surgeon_name,
        room_name=view.room_name,
        anesthesiologist_id=view.surgery.anesthesiologist_id,
        starts_at=during.lower if during is not None else None,
        ends_at=during.upper if during is not None else None,
    )


# ---------------------------------------------------------------------- routes


@router.get("/rooms", response_model=list[RoomOut], summary="Operating rooms")
async def list_rooms(db: SessionDep, scope: ClinicScopeDep) -> list[RoomOut]:
    rooms = await repository.list_operating_rooms(db, clinic_id=scope.clinic_id)
    return [RoomOut(id=r.id, name=r.name, active=r.active) for r in rooms]


@router.get(
    "/anesthesiologists",
    response_model=list[AnesthesiologistOut],
    summary="The anaesthesiologist roster",
)
async def list_anesthesiologists(
    db: SessionDep, scope: ClinicScopeDep
) -> list[AnesthesiologistOut]:
    roster = await repository.list_anesthesiologists(db, clinic_id=scope.clinic_id)
    return [
        AnesthesiologistOut(doctor_id=a.doctor_id, name=name, active=a.active) for a, name in roster
    ]


@router.get(
    "/waitlist",
    response_model=list[SurgeryOut],
    summary="Requested surgeries, by priority then arrival",
)
async def waitlist(
    db: SessionDep, scope: ClinicScopeDep, specialty: str | None = None
) -> list[SurgeryOut]:
    views = await repository.list_waitlist(db, clinic_id=scope.clinic_id, specialty=specialty)
    return [_to_out(v) for v in views]


@router.get("/surgeries/{surgery_id}", response_model=SurgeryOut, summary="One surgery")
async def get_one(db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID) -> SurgeryOut:
    view = require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    return _to_out(view)


@router.post(
    "/surgeries",
    response_model=SurgeryOut,
    status_code=status.HTTP_201_CREATED,
    summary="Request a surgery (onto the waitlist)",
)
async def request_surgery(
    db: SessionDep, scope: ClinicScopeDep, body: RequestSurgeryIn
) -> SurgeryOut:
    surgery = await service.request_surgery(
        db,
        clinic_id=scope.clinic_id,
        patient_id=body.patient_id,
        surgeon_id=body.surgeon_id,
        specialty=body.specialty,
        priority=body.priority,
        supplies=body.supplies,
    )
    view = require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery.id),
        "Surgery",
    )
    return _to_out(view)


@router.post(
    "/surgeries/{surgery_id}/schedule",
    response_model=SurgeryOut,
    summary="Assign a room, time and anaesthesiologist",
)
async def schedule(
    db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID, body: ScheduleIn
) -> SurgeryOut:
    require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    during = Range(body.starts_at, body.ends_at, bounds="[)")
    try:
        await service.schedule(
            db,
            clinic_id=scope.clinic_id,
            surgery_id=surgery_id,
            room_id=body.room_id,
            during=during,
            anesthesiologist_id=body.anesthesiologist_id,
        )
    except service.SurgicalError as error:
        _raise(error)
    return await get_one(db, scope, surgery_id)


@router.post(
    "/surgeries/{surgery_id}/approvals",
    response_model=SurgeryOut,
    summary="Record a surgeon or anaesthesiologist sign-off",
)
async def approve(
    db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID, body: ApproveIn
) -> SurgeryOut:
    require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    try:
        await service.approve(
            db,
            clinic_id=scope.clinic_id,
            surgery_id=surgery_id,
            role=body.role,
            approver_doctor_id=body.approver_doctor_id,
            now=datetime.now(tz=BOGOTA),
        )
    except service.SurgicalError as error:
        _raise(error)
    return await get_one(db, scope, surgery_id)


@router.post(
    "/surgeries/{surgery_id}/checklist",
    response_model=SurgeryOut,
    summary="Tick or un-tick a supply",
)
async def set_checklist(
    db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID, body: ChecklistIn
) -> SurgeryOut:
    require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    try:
        await service.set_supply_checked(
            db,
            clinic_id=scope.clinic_id,
            surgery_id=surgery_id,
            item=body.item,
            checked=body.checked,
        )
    except service.SurgicalError as error:
        _raise(error)
    return await get_one(db, scope, surgery_id)


@router.post(
    "/surgeries/{surgery_id}/confirm",
    response_model=SurgeryOut,
    summary="Confirm (requires both approvals and a complete checklist)",
)
async def confirm(db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID) -> SurgeryOut:
    require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    try:
        await service.confirm(db, clinic_id=scope.clinic_id, surgery_id=surgery_id)
    except service.SurgicalError as error:
        _raise(error)
    return await get_one(db, scope, surgery_id)


__all__ = ["router"]
