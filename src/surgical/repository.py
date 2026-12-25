"""Reads for surgical scheduling: the waitlist, a surgery, the rooms.

A surgery carries the patient's name, so every read that returns one records an
audit entry per surgery returned, like the appointment repository. Soft-deleted
patients are excluded, as everywhere.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Select, case, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from src.audit.context import AccessAction
from src.audit.service import Access, record_access, record_accesses
from src.registry.models import Doctor, Patient
from src.surgical.models import (
    Anesthesiologist,
    OperatingRoom,
    Surgery,
    SurgeryPriority,
    SurgeryStatus,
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


def _surgery_statement(clinic_id: uuid.UUID) -> Select[Any]:
    surgeon = aliased(Doctor)
    room = aliased(OperatingRoom)
    return (
        select(Surgery, Patient.given_names, Patient.family_names, surgeon.full_name, room.name)
        .join(Patient, Patient.id == Surgery.patient_id)
        .join(surgeon, surgeon.id == Surgery.surgeon_id)
        .outerjoin(room, room.id == Surgery.room_id)
        .where(Surgery.clinic_id == clinic_id, Patient.deleted_at.is_(None))
    )


def _to_view(row: Any) -> SurgeryView:
    surgery, given, family, surgeon_name, room_name = row
    return SurgeryView(
        surgery=surgery,
        patient_given_names=given,
        patient_family_names=family,
        surgeon_name=surgeon_name,
        room_name=room_name,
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
