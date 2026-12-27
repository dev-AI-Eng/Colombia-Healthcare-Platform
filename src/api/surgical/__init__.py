"""Surgical scheduling API, mounted at /surgical.

Administrator-only (`require_admin`): 401 without a session, 403 for other staff. The two
approvals are the exception (`approvals`): each doctor sees and signs their own from their
own account, of either role, and an administrator signs for nobody. It serves patient data (a
surgery names its patient), so the repository audits every read and the service audits every
write.

The dual-approval confirmation, the resource-conflict refusal and the
night-shift rule are enforced in `src.surgical.service`; this layer only maps a
refused rule to an HTTP status.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, NoReturn, Self

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import AwareDatetime, BaseModel, Field, StringConstraints, model_validator
from sqlalchemy.dialects.postgresql import Range

from src.api.dependencies import (
    ClinicScopeDep,
    SessionDep,
    UserDep,
    refuse,
    require_admin,
    require_found,
)
from src.audit.context import AccessAction
from src.audit.service import Access
from src.core.timezones import BOGOTA
from src.surgical import repository, service
from src.surgical.models import ApprovalRole, SurgeryPriority, SurgeryStatus
from src.surgical.repository import SurgeryView

router = APIRouter(
    prefix="/surgical",
    tags=["surgical (administrator)"],
    dependencies=[Depends(require_admin)],
)

#: The doctors' own part. Who may ask is decided by the account's doctor, not by its role.
approvals = APIRouter(prefix="/surgical", tags=["surgical (doctors)"])

#: A refused rule's HTTP status. Everything else is a conflict.
_STATUS: dict[type[service.SurgicalError], int] = {
    service.NightShiftRestricted: status.HTTP_422_UNPROCESSABLE_CONTENT,
    service.NotFound: status.HTTP_404_NOT_FOUND,
}


def _raise(error: service.SurgicalError) -> NoReturn:
    code = _STATUS.get(type(error), status.HTTP_409_CONFLICT)
    raise HTTPException(status_code=code, detail=error.detail_es)


# --------------------------------------------------------------------- schemas


#: One line of a checklist, as long as its column.
Item = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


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
    surgeon_id: uuid.UUID
    room_name: str | None
    anesthesiologist_id: uuid.UUID | None
    anesthesiologist_name: str | None
    starts_at: datetime | None
    ends_at: datetime | None


class ApprovalOut(BaseModel):
    role: ApprovalRole
    approver_name: str
    approved_at: datetime


class SurgeryDetailOut(SurgeryOut):
    supplies: list[SupplyOut]
    approvals: list[ApprovalOut]


class RoomIn(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    active: bool = True


class RosterIn(BaseModel):
    active: bool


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
    specialty: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]
    priority: SurgeryPriority
    supplies: list[Item] = Field(default_factory=list, max_length=100)


class ScheduleIn(BaseModel):
    room_id: uuid.UUID
    starts_at: AwareDatetime
    ends_at: AwareDatetime
    anesthesiologist_id: uuid.UUID | None = None

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if self.ends_at <= self.starts_at:
            raise ValueError("ends_at must be after starts_at")
        return self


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
        surgeon_id=view.surgery.surgeon_id,
        room_name=view.room_name,
        anesthesiologist_id=view.surgery.anesthesiologist_id,
        anesthesiologist_name=view.anesthesiologist_name,
        starts_at=during.lower if during is not None else None,
        ends_at=during.upper if during is not None else None,
    )


# ---------------------------------------------------------------------- routes


@router.get("/rooms", response_model=list[RoomOut], summary="Operating rooms")
async def list_rooms(db: SessionDep, scope: ClinicScopeDep) -> list[RoomOut]:
    rooms = await repository.list_operating_rooms(db, clinic_id=scope.clinic_id)
    return [RoomOut(id=r.id, name=r.name, active=r.active) for r in rooms]


@router.post(
    "/rooms",
    response_model=RoomOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add an operating room",
)
async def add_room(db: SessionDep, scope: ClinicScopeDep, body: RoomIn) -> RoomOut:
    try:
        room = await service.save_room(
            db, clinic_id=scope.clinic_id, name=body.name, active=body.active
        )
    except service.SurgicalError as error:
        _raise(error)
    return RoomOut(id=room.id, name=room.name, active=room.active)


@router.put(
    "/rooms/{room_id}", response_model=RoomOut, summary="Rename, close or reopen an operating room"
)
async def save_room(
    db: SessionDep, scope: ClinicScopeDep, room_id: uuid.UUID, body: RoomIn
) -> RoomOut:
    try:
        room = await service.save_room(
            db, clinic_id=scope.clinic_id, room_id=room_id, name=body.name, active=body.active
        )
    except service.SurgicalError as error:
        _raise(error)
    return RoomOut(id=room.id, name=room.name, active=room.active)


@router.put(
    "/anesthesiologists/{doctor_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Put a doctor on the anaesthesiologist roster, or take them off it",
)
async def set_anesthesiologist(
    db: SessionDep, scope: ClinicScopeDep, doctor_id: uuid.UUID, body: RosterIn
) -> None:
    try:
        await service.set_anesthesiologist(
            db, clinic_id=scope.clinic_id, doctor_id=doctor_id, active=body.active
        )
    except service.SurgicalError as error:
        _raise(error)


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


@router.get(
    "/surgeries",
    response_model=list[SurgeryOut],
    summary="Surgeries with a room and a time, newest first",
)
async def list_surgeries(db: SessionDep, scope: ClinicScopeDep) -> list[SurgeryOut]:
    return [_to_out(v) for v in await repository.list_surgeries(db, clinic_id=scope.clinic_id)]


@router.get(
    "/surgeries/{surgery_id}",
    response_model=SurgeryDetailOut,
    summary="One surgery, with its checklist and approvals",
)
async def get_one(db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID) -> SurgeryDetailOut:
    view = require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    supplies = await repository.list_supplies(db, clinic_id=scope.clinic_id, surgery_id=surgery_id)
    approvals = await repository.list_approvals(
        db, clinic_id=scope.clinic_id, surgery_id=surgery_id
    )
    return SurgeryDetailOut(
        **_to_out(view).model_dump(),
        supplies=[SupplyOut(item=s.item, checked=s.checked) for s in supplies],
        approvals=[
            ApprovalOut(role=a.role, approver_name=name, approved_at=a.approved_at)
            for a, name in approvals
        ],
    )


@router.post(
    "/surgeries",
    response_model=SurgeryOut,
    status_code=status.HTTP_201_CREATED,
    summary="Request a surgery (onto the waitlist)",
)
async def request_surgery(
    db: SessionDep, scope: ClinicScopeDep, body: RequestSurgeryIn
) -> SurgeryOut:
    try:
        surgery = await service.request_surgery(
            db,
            clinic_id=scope.clinic_id,
            patient_id=body.patient_id,
            surgeon_id=body.surgeon_id,
            specialty=body.specialty,
            priority=body.priority,
            supplies=body.supplies,
        )
    except service.SurgicalError as error:
        _raise(error)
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
    "/surgeries/{surgery_id}/cancel",
    response_model=SurgeryOut,
    summary="Cancel a surgery and free its room",
)
async def cancel(db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID) -> SurgeryOut:
    require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    try:
        await service.cancel(db, clinic_id=scope.clinic_id, surgery_id=surgery_id)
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


@router.post(
    "/surgeries/{surgery_id}/complete",
    response_model=SurgeryOut,
    summary="Record that a confirmed surgery took place",
)
async def complete(db: SessionDep, scope: ClinicScopeDep, surgery_id: uuid.UUID) -> SurgeryOut:
    require_found(
        await repository.get_surgery(db, clinic_id=scope.clinic_id, surgery_id=surgery_id),
        "Surgery",
    )
    try:
        await service.complete(db, clinic_id=scope.clinic_id, surgery_id=surgery_id)
    except service.SurgicalError as error:
        _raise(error)
    return await get_one(db, scope, surgery_id)


# ------------------------------------------------------------------- approvals


@approvals.get(
    "/approvals",
    response_model=list[SurgeryOut],
    summary="The surgeries waiting for the approval of whoever is asking",
)
async def list_to_approve(db: SessionDep, user: UserDep) -> list[SurgeryOut]:
    """Empty for an account that is not a doctor's."""
    if user.doctor_id is None:
        return []
    views = await repository.list_to_approve(db, clinic_id=user.clinic_id, doctor_id=user.doctor_id)
    return [_to_out(v) for v in views]


@approvals.post(
    "/surgeries/{surgery_id}/approvals",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Approve a surgery, as the doctor who is asking",
)
async def approve(db: SessionDep, user: UserDep, surgery_id: uuid.UUID) -> None:
    try:
        if user.doctor_id is None:
            raise service.NotTheirs()
        await service.approve(
            db,
            clinic_id=user.clinic_id,
            surgery_id=surgery_id,
            doctor_id=user.doctor_id,
            account_id=user.id,
            now=datetime.now(tz=BOGOTA),
        )
    except service.NotTheirs as error:
        await refuse(
            db,
            status.HTTP_403_FORBIDDEN,
            error.detail_es,
            action=AccessAction.UPDATE,
            access=Access(resource="surgeries", resource_id=str(surgery_id)),
        )
    except service.SurgicalError as error:
        _raise(error)


__all__ = ["approvals", "router"]
