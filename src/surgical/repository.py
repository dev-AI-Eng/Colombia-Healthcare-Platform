"""Reads for surgical scheduling: the waitlist, a surgery, the rooms.

A surgery carries the patient's name, so every read that returns one records an
audit entry per surgery returned, like the appointment repository. Soft-deleted
patients are excluded, as everywhere.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Select, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.registry.models import Doctor, Patient
from src.surgical.models import (
    ACTIVE_STATUSES,
    Anesthesiologist,
    OperatingRoom,
    Surgery,
    SurgeryApproval,
    SurgeryPriority,
    SurgeryStatus,
    SurgerySupply,
)

#: Clinical priority as a sort key: emergency first, then urgent, then routine.
_PRIORITY_RANK = case(
    (Surgery.priority == SurgeryPriority.EMERGENCY, 0),
    (Surgery.priority == SurgeryPriority.URGENT, 1),
    else_=2,
)


@dataclass(frozen=True, slots=True)
class SurgeryView:
    """A surgery with the display names of the records it references."""

    surgery: Surgery
    patient_given_names: str
    patient_family_names: str
    surgeon_name: str
    room_name: str | None
    anesthesiologist_name: str | None


def _surgery_statement(clinic_id: uuid.UUID) -> Select[Any]:
    surgeon = aliased(Doctor)
    anesthesiologist = aliased(Doctor)
    room = aliased(OperatingRoom)
    return (
        select(
            Surgery,
            Patient.given_names,
            Patient.family_names,
            surgeon.full_name,
            room.name,
            anesthesiologist.full_name,
        )
        .join(Patient, Patient.id == Surgery.patient_id)
        .join(surgeon, surgeon.id == Surgery.surgeon_id)
        .outerjoin(room, room.id == Surgery.room_id)
        .outerjoin(anesthesiologist, anesthesiologist.id == Surgery.anesthesiologist_id)
        .where(Surgery.clinic_id == clinic_id, Patient.deleted_at.is_(None))
    )


def _to_view(row: Any) -> SurgeryView:
    surgery, given, family, surgeon_name, room_name, anesthesiologist_name = row
    return SurgeryView(
        surgery=surgery,
        patient_given_names=given,
        patient_family_names=family,
        surgeon_name=surgeon_name,
        room_name=room_name,
        anesthesiologist_name=anesthesiologist_name,
    )


async def _record_views(session: AsyncSession, views: list[SurgeryView]) -> None:
    if views:
        await record_accesses(
            session,
            AccessAction.READ,
            [
                Access(
                    resource="surgeries",
                    resource_id=str(view.surgery.id),
                    patient_id=view.surgery.patient_id,
                )
                for view in views
            ],
        )


async def list_waitlist(
    session: AsyncSession, *, clinic_id: uuid.UUID, specialty: str | None = None
) -> list[SurgeryView]:
    """Requested surgeries, clinical priority first and arrival time second.

    The PDF says "FIFO per specialty"; the architecture requires priority before
    arrival so an urgent case never sits behind a routine one. `specialty`
    narrows to one queue.
    """
    statement = (
        _surgery_statement(clinic_id)
        .where(Surgery.status == SurgeryStatus.REQUESTED)
        .order_by(_PRIORITY_RANK, Surgery.requested_at, Surgery.id)
    )
    if specialty is not None:
        statement = statement.where(Surgery.specialty == specialty)
    views = [_to_view(row) for row in (await session.execute(statement)).all()]
    await _record_views(session, views)
    return views


async def list_surgeries(session: AsyncSession, *, clinic_id: uuid.UUID) -> list[SurgeryView]:
    """Every surgery that has been given a room and a time, the next to come last.

    ponytail: the newest 200; a clinic with seven rooms and a longer history needs a pager.
    """
    statement = (
        _surgery_statement(clinic_id)
        .where(Surgery.during.is_not(None))
        .order_by(func.lower(Surgery.during).desc(), Surgery.id)
        .limit(200)
    )
    views = [_to_view(row) for row in (await session.execute(statement)).all()]
    await _record_views(session, views)
    return views


async def list_to_approve(
    session: AsyncSession, *, clinic_id: uuid.UUID, doctor_id: uuid.UUID
) -> list[SurgeryView]:
    """The scheduled surgeries this doctor is assigned to and has not signed, soonest first."""
    signed = select(SurgeryApproval.surgery_id).where(
        SurgeryApproval.clinic_id == clinic_id,
        SurgeryApproval.approver_doctor_id == doctor_id,
        SurgeryApproval.approved_by.is_not(None),
    )
    statement = (
        _surgery_statement(clinic_id)
        .where(
            Surgery.status == SurgeryStatus.SCHEDULED,
            or_(Surgery.surgeon_id == doctor_id, Surgery.anesthesiologist_id == doctor_id),
            Surgery.id.not_in(signed),
        )
        .order_by(func.lower(Surgery.during), Surgery.id)
    )
    views = [_to_view(row) for row in (await session.execute(statement)).all()]
    await _record_views(session, views)
    return views


async def list_supplies(
    session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID
) -> list[SurgerySupply]:
    """One surgery's checklist. Read with the surgery, whose entry covers it."""
    rows = await session.scalars(
        select(SurgerySupply)
        .where(SurgerySupply.clinic_id == clinic_id, SurgerySupply.surgery_id == surgery_id)
        .order_by(SurgerySupply.item)
    )
    return list(rows.all())


async def list_approvals(
    session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID
) -> list[tuple[SurgeryApproval, str]]:
    """Who has signed one surgery. Read with the surgery, whose entry covers it."""
    rows = await session.execute(
        select(SurgeryApproval, Doctor.full_name)
        .join(Doctor, Doctor.id == SurgeryApproval.approver_doctor_id)
        .where(
            SurgeryApproval.clinic_id == clinic_id,
            SurgeryApproval.surgery_id == surgery_id,
            SurgeryApproval.approved_by.is_not(None),
        )
        .order_by(SurgeryApproval.approved_at)
    )
    return [(approval, name) for approval, name in rows.all()]


async def get_surgery(
    session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID
) -> SurgeryView | None:
    row = (
        await session.execute(_surgery_statement(clinic_id).where(Surgery.id == surgery_id))
    ).first()
    if row is None:
        return None
    view = _to_view(row)
    await record_access(
        session,
        AccessAction.READ,
        Access(
            resource="surgeries",
            resource_id=str(view.surgery.id),
            patient_id=view.surgery.patient_id,
        ),
    )
    return view


async def has_time_reserved(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> bool:
    """Whether the patient has a surgery with a room and a time, now or later.

    Reads no patient data, so it records nothing.
    """
    found = await session.scalar(
        select(Surgery.id)
        .where(
            Surgery.clinic_id == clinic_id,
            Surgery.patient_id == patient_id,
            Surgery.status.in_(ACTIVE_STATUSES),
            func.upper(Surgery.during) > func.now(),
        )
        .limit(1)
    )
    return found is not None


async def list_operating_rooms(
    session: AsyncSession, *, clinic_id: uuid.UUID
) -> list[OperatingRoom]:
    """The clinic's theatres. No patient data, so no audit entry."""
    rows = await session.scalars(
        select(OperatingRoom)
        .where(OperatingRoom.clinic_id == clinic_id)
        .order_by(OperatingRoom.name)
    )
    return list(rows.all())


async def list_anesthesiologists(
    session: AsyncSession, *, clinic_id: uuid.UUID
) -> list[tuple[Anesthesiologist, str]]:
    """The roster with each doctor's name. No patient data, so no audit entry."""
    rows = await session.execute(
        select(Anesthesiologist, Doctor.full_name)
        .join(Doctor, Doctor.id == Anesthesiologist.doctor_id)
        .where(Anesthesiologist.clinic_id == clinic_id)
        .order_by(Doctor.full_name)
    )
    return [(roster, name) for roster, name in rows.all()]
