"""The surgical scheduling service: the write paths and the rules they enforce.

Every rule the milestone's definition of done names lives here or in the schema:

* **Room, doctor and patient conflicts are structurally impossible**, and the surgeon is
  never the anaesthesiologist of the same operation or of another at that hour. That is
  the schema's job, not this module's: `schedule` simply inserts, and a clash is
  the database raising `exclusion_violation` (23P01) or `deadlock_detected`
  (40P01), which becomes `ResourceTaken`. The check is the constraint, so no code
  path can forget it -- the same reasoning as `scheduling.booking`.
* **No surgery is confirmed without both approvals recorded.** Each is given by the
  assigned doctor from their own account (`users.doctor_id`). `confirm` counts
  the distinct roles in `surgery_approvals` inside the same transaction and
  refuses unless both the surgeon and the anaesthesiologist have signed, and
  unless every checklist line is checked.
* **Night-shift surgeries are rejected unless they are emergencies.** `schedule`
  refuses a routine or urgent one that takes any part of 19:00 to 06:00.

Automatic anaesthesiologist assignment picks, from the clinic's roster, one who
is free for the requested span; the exclusion constraint is still the final
word, so a race that assigns the same anaesthesiologist twice loses one side.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, time

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.service import Access, record_access
from src.core.timezones import BOGOTA
from src.registry.models import Doctor, Patient
from src.surgical.models import (
    ACTIVE_STATUSES,
    Anesthesiologist,
    ApprovalRole,
    OperatingRoom,
    Surgery,
    SurgeryApproval,
    SurgeryDoctor,
    SurgeryPriority,
    SurgeryStatus,
    SurgerySupply,
)

#: The night shift, in Colombian local time: 19:00 to 06:00. A surgery that takes any part of
#: it may only be scheduled when it is an emergency.
DAY_START = time(6)
DAY_END = time(19)

#: SQLSTATEs that mean the room, a doctor or the patient is already taken for that span -- the same lost-race set `scheduling.booking` turns into an
#: outcome. 23P01 is the exclusion constraint; 40P01 is two inserts deadlocking.
_LOST_RACE_SQLSTATES = frozenset({"23P01", "40P01"})


class SurgicalError(Exception):
    """Base for a surgical write refused on a rule. Carries Spanish for staff."""

    def __init__(self, detail_es: str) -> None:
        super().__init__(detail_es)
        self.detail_es = detail_es


class ResourceTaken(SurgicalError):
    """The room, the anaesthesiologist, the surgeon or the patient is busy for that span."""

    def __init__(self) -> None:
        super().__init__(
            "Ese quirófano, anestesiólogo, cirujano o paciente ya está ocupado en ese horario."
        )


class NoAnesthesiologistAvailable(SurgicalError):
    """No anaesthesiologist on the roster is free for the requested span."""

    def __init__(self) -> None:
        super().__init__("Ningún anestesiólogo del equipo está libre en ese horario.")


class NightShiftRestricted(SurgicalError):
    """A non-emergency surgery was scheduled into the night shift."""

    def __init__(self) -> None:
        super().__init__(
            "Entre las 7:00 p. m. y las 6:00 a. m. solo se puede programar una emergencia. "
            "Elija un horario que empiece y termine de día."
        )


class ApprovalsIncomplete(SurgicalError):
    """Confirmation was attempted before both approvals were recorded."""

    def __init__(self, missing: Sequence[ApprovalRole]) -> None:
        names = {ApprovalRole.SURGEON: "cirujano", ApprovalRole.ANESTHESIOLOGIST: "anestesiólogo"}
        faltan = ", ".join(names[role] for role in missing)
        super().__init__(f"Falta la aprobación de: {faltan}.")
        self.missing = tuple(missing)


class ChecklistIncomplete(SurgicalError):
    """Confirmation was attempted with unchecked supplies."""

    def __init__(self) -> None:
        super().__init__("La lista de insumos no está completa.")


class NotSchedulable(SurgicalError):
    """The surgery is not in a state that this operation can act on."""

    def __init__(
        self, detail_es: str = "La cirugía no está en un estado que permita esta acción."
    ) -> None:
        super().__init__(detail_es)


class NotFound(SurgicalError):
    """Something the request names is not in this clinic."""


class NotTheirs(SurgicalError):
    """Somebody who is not one of the surgery's two doctors tried to approve it."""

    def __init__(self) -> None:
        super().__init__(
            "Cada médico aprueba con su propia cuenta, y solo las cirugías que tiene asignadas."
        )


class NameTaken(SurgicalError):
    def __init__(self) -> None:
        super().__init__("Ya hay un quirófano con ese nombre.")


def _touches_night(start: datetime, end: datetime) -> bool:
    """Whether any part of the span falls in the night shift. Ending at 19:00 sharp does not."""
    start, end = start.astimezone(BOGOTA), end.astimezone(BOGOTA)
    by_day = start.date() == end.date() and start.time() >= DAY_START and end.time() <= DAY_END
    return not by_day


async def _require_doctor(
    session: AsyncSession, *, clinic_id: uuid.UUID, doctor_id: uuid.UUID
) -> None:
    known = await session.scalar(
        select(Doctor.id).where(
            Doctor.id == doctor_id, Doctor.clinic_id == clinic_id, Doctor.active.is_(True)
        )
    )
    if known is None:
        raise NotFound("No existe ese médico activo en esta clínica.")


async def _record_setup(session: AsyncSession, resource: str, resource_id: uuid.UUID) -> None:
    """The clinic's own configuration: no patient, but who changed it is on record."""
    await record_access(
        session, AccessAction.UPDATE, Access(resource=resource, resource_id=str(resource_id))
    )


async def save_room(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    name: str,
    active: bool = True,
    room_id: uuid.UUID | None = None,
) -> OperatingRoom:
    """Add an operating room, or rename, close or reopen one. A room is never deleted: its
    surgeries name it. Closing one leaves what is already scheduled in it."""
    if room_id is None:
        room = OperatingRoom(clinic_id=clinic_id, name=name, active=active)
        session.add(room)
    else:
        found = await session.scalar(
            select(OperatingRoom).where(
                OperatingRoom.id == room_id, OperatingRoom.clinic_id == clinic_id
            )
        )
        if found is None:
            raise NotFound("No existe ese quirófano en esta clínica.")
        room = found
        room.name, room.active = name, active
    try:
        async with session.begin_nested():
            await session.flush()
    except IntegrityError as error:
        raise NameTaken() from error
    await _record_setup(session, "operating_rooms", room.id)
    return room


async def set_anesthesiologist(
    session: AsyncSession, *, clinic_id: uuid.UUID, doctor_id: uuid.UUID, active: bool
) -> None:
    """Put a doctor on the anaesthesiologist roster, or take them off it."""
    row = await session.scalar(
        select(Anesthesiologist).where(
            Anesthesiologist.clinic_id == clinic_id, Anesthesiologist.doctor_id == doctor_id
        )
    )
    if active:
        await _require_doctor(session, clinic_id=clinic_id, doctor_id=doctor_id)
    elif row is None:
        raise NotFound("Ese médico no está en el equipo de anestesiología.")
    if row is None:
        row = Anesthesiologist(clinic_id=clinic_id, doctor_id=doctor_id)
        session.add(row)
    row.active = active
    await session.flush()
    await _record_setup(session, "anesthesiologists", row.id)


async def request_surgery(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    patient_id: uuid.UUID,
    surgeon_id: uuid.UUID,
    specialty: str,
    priority: SurgeryPriority,
    supplies: Sequence[str] = (),
) -> Surgery:
    """Put a case on the waitlist: no room, anaesthesiologist or time yet."""
    known = await session.scalar(
        select(Patient.id).where(
            Patient.id == patient_id, Patient.clinic_id == clinic_id, Patient.deleted_at.is_(None)
        )
    )
    if known is None:
        raise NotFound("No existe ese paciente en esta clínica.")
    await _require_doctor(session, clinic_id=clinic_id, doctor_id=surgeon_id)
    surgery = Surgery(
        clinic_id=clinic_id,
        patient_id=patient_id,
        surgeon_id=surgeon_id,
        specialty=specialty,
        priority=priority,
        status=SurgeryStatus.REQUESTED,
    )
    session.add(surgery)
    await session.flush()
    for item in dict.fromkeys(supplies):  # de-duplicate, keep order
        session.add(
            SurgerySupply(clinic_id=clinic_id, surgery_id=surgery.id, item=item, checked=False)
        )
    await record_access(
        session,
        AccessAction.CREATE,
        Access(resource="surgeries", resource_id=str(surgery.id), patient_id=patient_id),
    )
    await session.flush()
    return surgery


async def _free_anesthesiologist(
    session: AsyncSession, *, clinic_id: uuid.UUID, surgeon_id: uuid.UUID, during: Range[datetime]
) -> uuid.UUID | None:
    """One rostered anaesthesiologist, not the surgeon, in no active surgery overlapping `during`
    in either role.

    The exclusion constraint is still the authority at insert time; this only
    avoids picking someone obviously busy. Longest-idle first would need a last
    assigned time; roster order is enough for the milestone.
    """
    busy = select(SurgeryDoctor.doctor_id).where(
        SurgeryDoctor.clinic_id == clinic_id, SurgeryDoctor.during.op("&&")(during)
    )
    statement = (
        select(Anesthesiologist.doctor_id)
        .where(
            Anesthesiologist.clinic_id == clinic_id,
            Anesthesiologist.active.is_(True),
            Anesthesiologist.doctor_id != surgeon_id,
            Anesthesiologist.doctor_id.not_in(busy),
        )
        .order_by(Anesthesiologist.created_at, Anesthesiologist.doctor_id)
        .limit(1)
    )
    chosen: uuid.UUID | None = await session.scalar(statement)
    return chosen


async def schedule(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    surgery_id: uuid.UUID,
    room_id: uuid.UUID,
    during: Range[datetime],
    anesthesiologist_id: uuid.UUID | None = None,
) -> Surgery:
    """Take a requested surgery off the waitlist into a room at a time.

    Assigns an anaesthesiologist automatically when one is not named. Rejects a
    span that touches the night shift for a non-emergency. A room, doctor (in either role)
    or patient already in surgery for an overlapping span raises `ResourceTaken` -- the
    database refuses the overlap, this does not re-check it.
    """
    surgery = await session.scalar(
        select(Surgery)
        .where(Surgery.id == surgery_id, Surgery.clinic_id == clinic_id)
        .with_for_update()
    )
    if surgery is None:
        raise NotSchedulable("No existe esa cirugía.")
    if surgery.status != SurgeryStatus.REQUESTED:
        raise NotSchedulable("Solo una cirugía en lista de espera puede programarse.")

    if (
        during.lower is not None
        and during.upper is not None
        and _touches_night(during.lower, during.upper)
        and surgery.priority != SurgeryPriority.EMERGENCY
    ):
        raise NightShiftRestricted()

    if (
        during.lower is not None
        and during.lower < datetime.now(tz=BOGOTA)
        and surgery.priority != SurgeryPriority.EMERGENCY
    ):
        # An emergency is often written down once it has begun.
        raise NotSchedulable("Esa hora ya pasó. Elija otra.")

    room = await session.scalar(
        select(OperatingRoom.id).where(
            OperatingRoom.id == room_id,
            OperatingRoom.clinic_id == clinic_id,
            OperatingRoom.active.is_(True),
        )
    )
    if room is None:
        raise NotFound("Ese quirófano no existe o está cerrado.")
    if anesthesiologist_id is not None:
        rostered = await session.scalar(
            select(Anesthesiologist.id).where(
                Anesthesiologist.doctor_id == anesthesiologist_id,
                Anesthesiologist.clinic_id == clinic_id,
                Anesthesiologist.active.is_(True),
            )
        )
        if rostered is None:
            raise NotFound("Ese médico no está en el equipo de anestesiología.")
        if anesthesiologist_id == surgery.surgeon_id:
            raise NotSchedulable("El cirujano no puede ser también el anestesiólogo. Elija otro.")
    else:
        anesthesiologist_id = await _free_anesthesiologist(
            session, clinic_id=clinic_id, surgeon_id=surgery.surgeon_id, during=during
        )
        if anesthesiologist_id is None:
            raise NoAnesthesiologistAvailable()

    # A SAVEPOINT so a lost race rolls back only this change, not anything the caller did
    # before. The change is made inside it: `begin_nested` flushes what is pending first.
    try:
        async with session.begin_nested():
            surgery.room_id = room_id
            surgery.anesthesiologist_id = anesthesiologist_id
            surgery.during = during
            surgery.status = SurgeryStatus.SCHEDULED
            await session.flush()
    except DBAPIError as error:
        state = getattr(error.orig, "sqlstate", None)
        if state in _LOST_RACE_SQLSTATES:
            raise ResourceTaken() from error
        raise

    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="surgeries", resource_id=str(surgery.id), patient_id=surgery.patient_id),
    )
    await session.flush()
    return surgery


async def approve(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    surgery_id: uuid.UUID,
    doctor_id: uuid.UUID,
    account_id: uuid.UUID,
    now: datetime,
) -> None:
    """Record the approval of the doctor who is asking, from their own account.

    Which of the two it is follows from the surgery: nobody says whom they sign for. Only on
    a scheduled surgery: what is approved is this team, in this room, at this time. A repeat
    updates in place.
    """
    surgery = await session.scalar(
        select(Surgery)
        .where(Surgery.id == surgery_id, Surgery.clinic_id == clinic_id)
        .with_for_update()
    )
    if surgery is None or doctor_id not in (surgery.surgeon_id, surgery.anesthesiologist_id):
        raise NotTheirs()
    if surgery.status != SurgeryStatus.SCHEDULED:
        raise NotSchedulable("Solo una cirugía programada puede aprobarse.")
    role = (
        ApprovalRole.SURGEON if doctor_id == surgery.surgeon_id else ApprovalRole.ANESTHESIOLOGIST
    )

    recorded = {
        approval.role: approval
        for approval in await session.scalars(
            select(SurgeryApproval).where(
                SurgeryApproval.clinic_id == clinic_id, SurgeryApproval.surgery_id == surgery_id
            )
        )
    }
    if any(a.approved_by == account_id for a in recorded.values() if a.role != role):
        # The account was moved from one doctor to the other. The database refuses it too.
        raise NotSchedulable("Esta cuenta ya dio la otra aprobación de esta cirugía.")
    approval = recorded.get(role)
    if approval is None:
        approval = SurgeryApproval(clinic_id=clinic_id, surgery_id=surgery_id, role=role)
        session.add(approval)
    approval.approver_doctor_id = doctor_id
    approval.approved_by = account_id
    approval.approved_at = now
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="surgeries", resource_id=str(surgery_id), patient_id=surgery.patient_id),
    )
    await session.flush()


async def _recorded_roles(
    session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID
) -> set[ApprovalRole]:
    rows = await session.scalars(
        select(SurgeryApproval.role).where(
            SurgeryApproval.clinic_id == clinic_id,
            SurgeryApproval.surgery_id == surgery_id,
            SurgeryApproval.approved_by.is_not(None),
        )
    )
    return {ApprovalRole(role) for role in rows}


async def _unchecked_supplies(
    session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID
) -> int:
    return int(
        await session.scalar(
            select(func.count())
            .select_from(SurgerySupply)
            .where(
                SurgerySupply.clinic_id == clinic_id,
                SurgerySupply.surgery_id == surgery_id,
                SurgerySupply.checked.is_(False),
            )
        )
        or 0
    )


async def confirm(session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID) -> Surgery:
    """Confirm a scheduled surgery, but only with both approvals and a done list.

    This is the exit criterion "no surgery can be confirmed without both
    approvals recorded", checked in the transaction that confirms, so the state
    cannot change between the check and the write.
    """
    surgery = await session.scalar(
        select(Surgery)
        .where(Surgery.id == surgery_id, Surgery.clinic_id == clinic_id)
        .with_for_update()
    )
    if surgery is None:
        raise NotSchedulable("No existe esa cirugía.")
    if surgery.status != SurgeryStatus.SCHEDULED:
        raise NotSchedulable("Solo una cirugía programada puede confirmarse.")

    recorded = await _recorded_roles(session, clinic_id=clinic_id, surgery_id=surgery_id)
    missing = [
        role
        for role in (ApprovalRole.SURGEON, ApprovalRole.ANESTHESIOLOGIST)
        if role not in recorded
    ]
    if missing:
        raise ApprovalsIncomplete(missing)
    if await _unchecked_supplies(session, clinic_id=clinic_id, surgery_id=surgery_id):
        raise ChecklistIncomplete()

    surgery.status = SurgeryStatus.CONFIRMED
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="surgeries", resource_id=str(surgery.id), patient_id=surgery.patient_id),
    )
    await session.flush()
    return surgery


async def set_supply_checked(
    session: AsyncSession,
    *,
    clinic_id: uuid.UUID,
    surgery_id: uuid.UUID,
    item: str,
    checked: bool,
) -> None:
    """Tick or un-tick one checklist line, until the surgery is confirmed.

    Afterwards the list is closed: un-ticking a line would leave a confirmed surgery whose
    checklist is incomplete, which `confirm` exists to prevent.
    """
    surgery = await session.scalar(
        select(Surgery)
        .where(Surgery.id == surgery_id, Surgery.clinic_id == clinic_id)
        .with_for_update()
    )
    if surgery is None or surgery.status not in (SurgeryStatus.REQUESTED, SurgeryStatus.SCHEDULED):
        raise NotSchedulable("La lista de insumos ya está cerrada.")
    supply = await session.scalar(
        select(SurgerySupply).where(
            SurgerySupply.clinic_id == clinic_id,
            SurgerySupply.surgery_id == surgery_id,
            SurgerySupply.item == item,
        )
    )
    if supply is None:
        raise NotSchedulable("Ese insumo no está en la lista de la cirugía.")
    supply.checked = checked
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="surgeries", resource_id=str(surgery_id), patient_id=surgery.patient_id),
    )
    await session.flush()


async def complete(session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID) -> None:
    """Record that a confirmed surgery took place. Never before the time it starts at."""
    surgery = await session.scalar(
        select(Surgery)
        .where(Surgery.id == surgery_id, Surgery.clinic_id == clinic_id)
        .with_for_update()
    )
    if surgery is None or surgery.status != SurgeryStatus.CONFIRMED:
        raise NotSchedulable("Solo una cirugía confirmada puede marcarse como realizada.")
    start = surgery.during.lower if surgery.during is not None else None
    if start is None or start > datetime.now(tz=BOGOTA):
        raise NotSchedulable("Esa cirugía todavía no ha empezado.")
    surgery.status = SurgeryStatus.COMPLETED
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="surgeries", resource_id=str(surgery.id), patient_id=surgery.patient_id),
    )
    await session.flush()


async def cancel(session: AsyncSession, *, clinic_id: uuid.UUID, surgery_id: uuid.UUID) -> None:
    """Cancel a surgery, freeing its room and its people. The row stays, as with appointments."""
    surgery = await session.scalar(
        select(Surgery)
        .where(Surgery.id == surgery_id, Surgery.clinic_id == clinic_id)
        .with_for_update()
    )
    if surgery is None or surgery.status not in (SurgeryStatus.REQUESTED, *ACTIVE_STATUSES):
        raise NotSchedulable("Esa cirugía ya terminó o ya fue cancelada.")
    surgery.status = SurgeryStatus.CANCELLED
    await record_access(
        session,
        AccessAction.UPDATE,
        Access(resource="surgeries", resource_id=str(surgery.id), patient_id=surgery.patient_id),
    )
    await session.flush()


async def cancel_requests_of(
    session: AsyncSession, *, clinic_id: uuid.UUID, patient_id: uuid.UUID
) -> None:
    """Take this patient off the surgical waitlist."""
    waiting = await session.scalars(
        select(Surgery.id).where(
            Surgery.clinic_id == clinic_id,
            Surgery.patient_id == patient_id,
            Surgery.status == SurgeryStatus.REQUESTED,
        )
    )
    for surgery_id in waiting.all():
        await cancel(session, clinic_id=clinic_id, surgery_id=surgery_id)
