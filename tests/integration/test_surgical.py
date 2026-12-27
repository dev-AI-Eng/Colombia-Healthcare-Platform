"""M6 surgical scheduling, exercised against a real PostgreSQL.

These prove the milestone's definition of done and must fail if a guarantee is
removed:

* a surgery cannot be confirmed without both approvals and a complete checklist;
* room, anaesthesiologist and surgeon conflicts are refused by the database, not
  by application logic -- shown by a raw insert that bypasses the service;
* nobody is in two operations at once, whatever their role, and one person never signs both
  approvals;
* a surgery that takes any part of the night shift is refused unless it is an emergency.

Plus automatic anaesthesiologist assignment and the priority-then-arrival
waitlist order the architecture requires over a strict FIFO.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession

from src.accounts.models import UserRole
from src.audit.models import AccessLogEntry
from src.core.crypto import blind_index
from src.core.timezones import BOGOTA
from src.registry.models import Doctor, DocumentType, Patient
from src.surgical import service
from src.surgical.models import (
    Anesthesiologist,
    ApprovalRole,
    OperatingRoom,
    Surgery,
    SurgeryApproval,
    SurgeryDoctor,
    SurgeryPriority,
    SurgeryStatus,
)
from src.surgical.repository import get_surgery, list_to_approve, list_waitlist
from tests.integration.factories import (
    Account,
    at,
    commit,
    create_graph,
    scope_client,
    sign_in,
    sign_in_account,
)


async def _room(session: AsyncSession, graph, name: str = "Quirófano 1") -> uuid.UUID:
    room = OperatingRoom(clinic_id=graph.clinic_id, name=name)
    session.add(room)
    await session.flush()
    return room.id


async def _surgeon(session: AsyncSession, graph, name: str) -> uuid.UUID:
    doctor = Doctor(clinic_id=graph.clinic_id, full_name=name, specialty="Cirugía")
    session.add(doctor)
    await session.flush()
    return doctor.id


async def _patient(session: AsyncSession, graph, number: str = "52000111") -> uuid.UUID:
    patient = Patient(
        clinic_id=graph.clinic_id,
        document_type=DocumentType.CC,
        document_number=number,
        document_number_bidx=blind_index(number),
        given_names="Luis",
        family_names="Rojas",
    )
    session.add(patient)
    await session.flush()
    return patient.id


async def _anesthesiologist(session: AsyncSession, graph, name: str) -> uuid.UUID:
    doctor = Doctor(clinic_id=graph.clinic_id, full_name=name, specialty="Anestesiología")
    session.add(doctor)
    await session.flush()
    session.add(Anesthesiologist(clinic_id=graph.clinic_id, doctor_id=doctor.id))
    await session.flush()
    return doctor.id


async def _account(session: AsyncSession, graph, doctor_id: uuid.UUID | None) -> Account:
    """A signed-in account, of the ordinary role, for a doctor or for nobody."""
    return await sign_in_account(
        session, graph.clinic_id, role=UserRole.STAFF, full_name="Cuenta", doctor_id=doctor_id
    )


async def _sign(session: AsyncSession, graph, surgery_id: uuid.UUID, doctor: uuid.UUID, by) -> None:
    await service.approve(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=surgery_id,
        doctor_id=doctor,
        account_id=by.id,
        now=at(4, 8),
    )


def _span(day: int, hour: int, hours: int = 2) -> Range:
    start = at(day, hour)
    return Range(start, start + timedelta(hours=hours), bounds="[)")


async def _request(session: AsyncSession, graph, *, priority=SurgeryPriority.ROUTINE, supplies=()):
    return await service.request_surgery(
        session,
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        surgeon_id=graph.doctor_id,
        specialty="Ortopedia",
        priority=priority,
        supplies=supplies,
    )


async def test_cannot_confirm_without_both_approvals_and_checklist(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    anes = await _anesthesiologist(session, graph, "Dr. Anestesia")
    surgery = await _request(session, graph, supplies=["Bisturí", "Gasas"])
    await service.schedule(
        session, clinic_id=graph.clinic_id, surgery_id=surgery.id, room_id=room, during=_span(5, 9)
    )

    with pytest.raises(service.ApprovalsIncomplete):
        await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)

    surgeon_account = await _account(session, graph, graph.doctor_id)
    await _sign(session, graph, surgery.id, graph.doctor_id, surgeon_account)
    with pytest.raises(service.ApprovalsIncomplete):
        await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)

    await _sign(session, graph, surgery.id, anes, await _account(session, graph, anes))
    # Both approvals, but the checklist is still open.
    with pytest.raises(service.ChecklistIncomplete):
        await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)

    for item in ("Bisturí", "Gasas"):
        await service.set_supply_checked(
            session, clinic_id=graph.clinic_id, surgery_id=surgery.id, item=item, checked=True
        )
    confirmed = await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)
    assert confirmed.status == SurgeryStatus.CONFIRMED


async def test_room_conflict_is_refused(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    # Two anaesthesiologists so the clash is the room, not the roster running out.
    await _anesthesiologist(session, graph, "A1")
    await _anesthesiologist(session, graph, "A2")

    first = await _request(session, graph)
    await service.schedule(
        session, clinic_id=graph.clinic_id, surgery_id=first.id, room_id=room, during=_span(5, 9)
    )
    second = await _request(session, graph, priority=SurgeryPriority.URGENT)
    with pytest.raises(service.ResourceTaken):
        await service.schedule(
            session,
            clinic_id=graph.clinic_id,
            surgery_id=second.id,
            room_id=room,
            during=_span(5, 10),  # 10:00-12:00 overlaps 09:00-11:00
        )


async def test_room_conflict_is_structural(session: AsyncSession, staff_context) -> None:
    """A raw insert bypassing the service is still refused by the database.

    This is the exit criterion's "not just UI validation": distinct surgeons, patients and
    anaesthesiologists isolate the room as the only shared resource, so only the
    room exclusion constraint can reject the second row.
    """
    graph = await create_graph(session)
    room = await _room(session, graph)
    surgeon_two = await _surgeon(session, graph, "Dr. Dos")
    anes_one = await _anesthesiologist(session, graph, "A1")
    anes_two = await _anesthesiologist(session, graph, "A2")
    span = _span(5, 9)

    session.add(
        Surgery(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            surgeon_id=graph.doctor_id,
            specialty="Ortopedia",
            priority=SurgeryPriority.ROUTINE,
            room_id=room,
            anesthesiologist_id=anes_one,
            during=span,
            status=SurgeryStatus.SCHEDULED,
        )
    )
    await session.flush()
    session.add(
        Surgery(
            clinic_id=graph.clinic_id,
            patient_id=await _patient(session, graph),
            surgeon_id=surgeon_two,
            specialty="Ortopedia",
            priority=SurgeryPriority.ROUTINE,
            room_id=room,
            anesthesiologist_id=anes_two,
            during=_span(5, 10),
            status=SurgeryStatus.SCHEDULED,
        )
    )
    with pytest.raises(IntegrityError) as caught:
        await session.flush()
    assert getattr(caught.value.orig, "sqlstate", None) == "23P01"


async def test_auto_assignment_picks_a_free_anesthesiologist(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    room_one = await _room(session, graph, "Q1")
    room_two = await _room(session, graph, "Q2")
    surgeon_two = await _surgeon(session, graph, "Dr. Dos")
    anes_one = await _anesthesiologist(session, graph, "A1")
    anes_two = await _anesthesiologist(session, graph, "A2")

    first = await _request(session, graph)
    scheduled_one = await service.schedule(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=first.id,
        room_id=room_one,
        during=_span(5, 9),
    )
    # A second overlapping surgery in another room, different surgeon: the one
    # free anaesthesiologist must be the other one, chosen automatically.
    second = await service.request_surgery(
        session,
        clinic_id=graph.clinic_id,
        patient_id=await _patient(session, graph),
        surgeon_id=surgeon_two,
        specialty="Ortopedia",
        priority=SurgeryPriority.ROUTINE,
    )
    scheduled_two = await service.schedule(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=second.id,
        room_id=room_two,
        during=_span(5, 9),
    )
    assigned = {scheduled_one.anesthesiologist_id, scheduled_two.anesthesiologist_id}
    assert assigned == {anes_one, anes_two}


async def test_no_free_anesthesiologist_is_refused(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    room_one = await _room(session, graph, "Q1")
    room_two = await _room(session, graph, "Q2")
    surgeon_two = await _surgeon(session, graph, "Dr. Dos")
    await _anesthesiologist(session, graph, "A1")  # the only one

    first = await _request(session, graph)
    await service.schedule(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=first.id,
        room_id=room_one,
        during=_span(5, 9),
    )
    second = await service.request_surgery(
        session,
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        surgeon_id=surgeon_two,
        specialty="Ortopedia",
        priority=SurgeryPriority.ROUTINE,
    )
    with pytest.raises(service.NoAnesthesiologistAvailable):
        await service.schedule(
            session,
            clinic_id=graph.clinic_id,
            surgery_id=second.id,
            room_id=room_two,
            during=_span(5, 9),
        )


async def test_night_shift_rejected_unless_emergency(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    await _anesthesiologist(session, graph, "A1")

    routine = await _request(session, graph, priority=SurgeryPriority.ROUTINE)
    with pytest.raises(service.NightShiftRestricted):
        await service.schedule(
            session,
            clinic_id=graph.clinic_id,
            surgery_id=routine.id,
            room_id=room,
            during=_span(5, 22),  # 22:00 local, in the night shift
        )

    emergency = await _request(session, graph, priority=SurgeryPriority.EMERGENCY)
    scheduled = await service.schedule(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=emergency.id,
        room_id=room,
        during=_span(5, 22),
    )
    assert scheduled.status == SurgeryStatus.SCHEDULED


@pytest.mark.parametrize(
    ("start", "end", "allowed"),
    [
        (at(5, 6), at(5, 19), True),  # the whole day, to the minute
        (at(5, 17), at(5, 19, 1), False),
        (at(5, 5, 59), at(5, 8), False),
        (at(5, 18), at(6, 7), False),  # starts and ends by day, with a night between
        (at(5, 10), at(6, 12), False),
    ],
)
async def test_a_routine_surgery_takes_no_part_of_the_night(
    session: AsyncSession, staff_context, start: datetime, end: datetime, allowed: bool
) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    await _anesthesiologist(session, graph, "A1")
    for priority in SurgeryPriority:
        surgery = await _request(session, graph, priority=priority)
        attempt = service.schedule(
            session,
            clinic_id=graph.clinic_id,
            surgery_id=surgery.id,
            room_id=room,
            during=Range(start, end, bounds="[)"),
        )
        if allowed or priority == SurgeryPriority.EMERGENCY:
            await attempt
            await service.cancel(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)
        else:
            with pytest.raises(service.NightShiftRestricted):
                await attempt


async def test_the_surgeon_is_never_their_own_anesthesiologist(
    session: AsyncSession, staff_context
) -> None:
    """Named, picked automatically or written around the service."""
    graph = await create_graph(session)
    room = await _room(session, graph)
    await service.set_anesthesiologist(
        session, clinic_id=graph.clinic_id, doctor_id=graph.doctor_id, active=True
    )
    surgery = await _request(session, graph)
    where = {"clinic_id": graph.clinic_id, "surgery_id": surgery.id, "room_id": room}
    with pytest.raises(service.NotSchedulable, match="no puede ser también"):
        await service.schedule(
            session, **where, during=_span(5, 9), anesthesiologist_id=graph.doctor_id
        )
    with pytest.raises(service.NoAnesthesiologistAvailable):
        await service.schedule(session, **where, during=_span(5, 9))

    surgery.room_id, surgery.anesthesiologist_id = room, graph.doctor_id
    surgery.during, surgery.status = _span(5, 9), SurgeryStatus.SCHEDULED
    with pytest.raises(IntegrityError, match="surgeon_is_not_anesthesiologist"):
        await session.flush()


async def test_a_doctor_is_in_one_operation_at_a_time_whatever_the_role(
    session: AsyncSession, staff_context
) -> None:
    """Surgeon in one room, anaesthesiologist in another: only `surgery_doctors` sees it."""
    graph = await create_graph(session)
    one, two = await _room(session, graph, "Q1"), await _room(session, graph, "Q2")
    other_surgeon = await _surgeon(session, graph, "Dr. Dos")
    anes = await _anesthesiologist(session, graph, "A1")
    await service.set_anesthesiologist(
        session, clinic_id=graph.clinic_id, doctor_id=graph.doctor_id, active=True
    )
    first = await _request(session, graph)
    await service.schedule(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=first.id,
        room_id=one,
        during=_span(5, 9),
        anesthesiologist_id=anes,
    )
    second = await service.request_surgery(
        session,
        clinic_id=graph.clinic_id,
        patient_id=await _patient(session, graph),
        surgeon_id=other_surgeon,
        specialty="Ortopedia",
        priority=SurgeryPriority.ROUTINE,
    )
    where = {"clinic_id": graph.clinic_id, "surgery_id": second.id, "room_id": two}
    # Automatic assignment passes over whoever is operating, as well as whoever is assigned.
    with pytest.raises(service.NoAnesthesiologistAvailable):
        await service.schedule(session, **where, during=_span(5, 10))
    with pytest.raises(service.ResourceTaken):
        await service.schedule(
            session, **where, during=_span(5, 10), anesthesiologist_id=graph.doctor_id
        )
    # Cancelling the first gives both of its doctors back.
    await service.cancel(session, clinic_id=graph.clinic_id, surgery_id=first.id)
    assert (await session.scalars(select(SurgeryDoctor))).all() == []
    await service.schedule(
        session, **where, during=_span(5, 10), anesthesiologist_id=graph.doctor_id
    )


async def test_a_patient_is_in_one_operation_at_a_time(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    other_surgeon = await _surgeon(session, graph, "Dr. Dos")
    for name in ("A1", "A2"):
        await _anesthesiologist(session, graph, name)
    for surgeon, room, refused in ((graph.doctor_id, "Q1", False), (other_surgeon, "Q2", True)):
        surgery = await service.request_surgery(
            session,
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            surgeon_id=surgeon,
            specialty="Ortopedia",
            priority=SurgeryPriority.ROUTINE,
        )
        attempt = service.schedule(
            session,
            clinic_id=graph.clinic_id,
            surgery_id=surgery.id,
            room_id=await _room(session, graph, room),
            during=_span(5, 9),
        )
        if refused:
            with pytest.raises(service.ResourceTaken):
                await attempt
        else:
            await attempt


async def test_the_api_cannot_write_who_is_operating(session: AsyncSession, staff_context) -> None:
    """The table the constraint reads is the trigger's: the runtime role only reads it."""
    await create_graph(session)
    with pytest.raises(ProgrammingError, match="permission denied"):
        await session.execute(text("DELETE FROM app.surgery_doctors"))


async def test_two_requests_at_once_never_share_a_doctor(
    session: AsyncSession, client, staff_context
) -> None:
    """The same doctor asked for as surgeon and as anaesthesiologist, over separate connections."""
    graph = await create_graph(session)
    other_surgeon = await _surgeon(session, graph, "Dr. Dos")
    anes = await _anesthesiologist(session, graph, "A1")
    await service.set_anesthesiologist(
        session, clinic_id=graph.clinic_id, doctor_id=graph.doctor_id, active=True
    )
    bodies = []
    for surgeon, chosen, name in (
        (graph.doctor_id, anes, "Q1"),
        (other_surgeon, graph.doctor_id, "Q2"),
    ):
        patient = graph.patient_id if name == "Q1" else await _patient(session, graph)
        surgery = await service.request_surgery(
            session,
            clinic_id=graph.clinic_id,
            patient_id=patient,
            surgeon_id=surgeon,
            specialty="Ortopedia",
            priority=SurgeryPriority.ROUTINE,
        )
        bodies.append(
            (
                surgery.id,
                {
                    "room_id": str(await _room(session, graph, name)),
                    "starts_at": at(5, 9).isoformat(),
                    "ends_at": at(5, 11).isoformat(),
                    "anesthesiologist_id": str(chosen),
                },
            )
        )
    await session.commit()
    scope_client(client, graph)
    answers = await asyncio.gather(
        *(
            asyncio.to_thread(client.post, f"/surgical/surgeries/{sid}/schedule", json=body)
            for sid, body in bodies
        )
    )
    assert sorted(answer.status_code for answer in answers) == [200, 409]


async def test_waitlist_orders_by_priority_then_arrival(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    # Created routine-first, but priority must win; two routines test arrival.
    routine_early = await _request(session, graph, priority=SurgeryPriority.ROUTINE)
    routine_late = await _request(session, graph, priority=SurgeryPriority.ROUTINE)
    urgent = await _request(session, graph, priority=SurgeryPriority.URGENT)
    emergency = await _request(session, graph, priority=SurgeryPriority.EMERGENCY)
    # func.now() is the transaction time, so stamp arrival explicitly.
    routine_early.requested_at = at(1, 8)
    routine_late.requested_at = at(1, 9)
    await session.flush()

    waitlist = await list_waitlist(session, clinic_id=graph.clinic_id)
    order = [view.surgery.id for view in waitlist]
    assert order == [emergency.id, urgent.id, routine_early.id, routine_late.id]


async def test_specialty_narrows_the_waitlist(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    await _request(session, graph)  # Ortopedia
    other = await service.request_surgery(
        session,
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        surgeon_id=graph.doctor_id,
        specialty="Oftalmología",
        priority=SurgeryPriority.ROUTINE,
    )
    only = await list_waitlist(session, clinic_id=graph.clinic_id, specialty="Oftalmología")
    assert [view.surgery.id for view in only] == [other.id]


async def test_reads_are_audited(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    surgery = await _request(session, graph)
    await get_surgery(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)
    reads = await session.scalar(
        select(func.count())
        .select_from(text("audit.access_log"))
        .where(text("resource = 'surgeries' AND action = 'read'"))
    )
    assert reads and reads >= 1


async def test_confirm_gate_over_http(session: AsyncSession, client) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    anes = await _anesthesiologist(session, graph, "Dra. Anestesia")
    doctors = [await _account(session, graph, who) for who in (graph.doctor_id, anes)]
    await session.commit()
    scope_client(client, graph)

    created = client.post(
        "/surgical/surgeries",
        json={
            "patient_id": str(graph.patient_id),
            "surgeon_id": str(graph.doctor_id),
            "specialty": "Ortopedia",
            "priority": "routine",
            "supplies": ["Bisturí"],
        },
    )
    assert created.status_code == 201, created.text
    sid = created.json()["id"]

    scheduled = client.post(
        f"/surgical/surgeries/{sid}/schedule",
        json={
            "room_id": str(room),
            "starts_at": at(5, 9).isoformat(),
            "ends_at": at(5, 11).isoformat(),
        },
    )
    assert scheduled.status_code == 200, scheduled.text
    assert scheduled.json()["anesthesiologist_id"] == str(anes)  # auto-assigned

    # No approvals yet: the gate holds.
    assert client.post(f"/surgical/surgeries/{sid}/confirm").status_code == 409
    for account in doctors:
        sign_in(client, account)
        assert [s["id"] for s in client.get("/surgical/approvals").json()] == [sid]
        assert client.post(f"/surgical/surgeries/{sid}/approvals").status_code == 204
        assert client.get("/surgical/approvals").json() == []
    scope_client(client, graph)
    # Both approvals, checklist still open: still refused.
    assert client.post(f"/surgical/surgeries/{sid}/confirm").status_code == 409
    client.post(
        f"/surgical/surgeries/{sid}/checklist",
        json={"item": "Bisturí", "checked": True},
    )
    confirmed = client.post(f"/surgical/surgeries/{sid}/confirm")
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["status"] == "confirmed"


async def test_night_shift_maps_to_422_over_http(session: AsyncSession, client) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    await _anesthesiologist(session, graph, "Dra. Anestesia")
    await session.commit()
    scope_client(client, graph)

    created = client.post(
        "/surgical/surgeries",
        json={
            "patient_id": str(graph.patient_id),
            "surgeon_id": str(graph.doctor_id),
            "specialty": "Ortopedia",
            "priority": "routine",
        },
    )
    sid = created.json()["id"]
    refused = client.post(
        f"/surgical/surgeries/{sid}/schedule",
        json={
            "room_id": str(room),
            "starts_at": at(5, 22).isoformat(),
            "ends_at": at(5, 23, 30).isoformat(),
        },
    )
    assert refused.status_code == 422, refused.text


async def _changes(session: AsyncSession, surgery_id: uuid.UUID) -> int:
    total = await session.scalar(
        select(func.count())
        .select_from(AccessLogEntry)
        .where(
            AccessLogEntry.resource_id == str(surgery_id),
            AccessLogEntry.resource == "surgeries",
            AccessLogEntry.action == "update",
        )
    )
    return total or 0


async def test_a_cancelled_surgery_frees_its_room(
    session: AsyncSession, client, staff_context
) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    await _anesthesiologist(session, graph, "Dr. Anestesia")
    first, second = await _request(session, graph), await _request(session, graph)
    when = _span(5, 9)
    await service.schedule(
        session, clinic_id=graph.clinic_id, surgery_id=first.id, room_id=room, during=when
    )
    ids = first.id, second.id
    before = await _changes(session, ids[0])
    await session.commit()
    scope_client(client, graph)

    path = f"/surgical/surgeries/{ids[0]}/cancel"
    answer = client.post(path)
    assert answer.status_code == 200, answer.text
    assert answer.json()["status"] == "cancelled"
    assert client.post(path).status_code == 409  # nothing left to cancel
    taken = client.post(
        f"/surgical/surgeries/{ids[1]}/schedule",
        json={
            "room_id": str(room),
            "starts_at": when.lower.isoformat(),
            "ends_at": when.upper.isoformat(),
        },
    )
    assert taken.status_code == 200, taken.text
    await commit(session, graph)
    assert await _changes(session, ids[0]) == before + 1


async def test_ticking_the_checklist_is_recorded(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    surgery = await _request(session, graph, supplies=["Gasas"])
    before = await _changes(session, surgery.id)
    await service.set_supply_checked(
        session, clinic_id=graph.clinic_id, surgery_id=surgery.id, item="Gasas", checked=True
    )
    assert await _changes(session, surgery.id) == before + 1


async def test_rooms_and_roster_are_set_up_over_http(session: AsyncSession, client) -> None:
    graph = await create_graph(session)
    doctor = await _surgeon(session, graph, "Dra. Sueño")
    await session.commit()
    scope_client(client, graph)

    made = client.post("/surgical/rooms", json={"name": " Quirófano 1 "})
    assert made.status_code == 201, made.text
    assert made.json()["name"] == "Quirófano 1"
    assert client.post("/surgical/rooms", json={"name": "Quirófano 1"}).status_code == 409
    room = f"/surgical/rooms/{made.json()['id']}"
    assert client.put(room, json={"name": "Sala A", "active": False}).json()["active"] is False
    assert client.put(f"/surgical/rooms/{uuid.uuid4()}", json={"name": "B"}).status_code == 404

    member = f"/surgical/anesthesiologists/{doctor}"
    assert client.put(member, json={"active": False}).status_code == 404
    assert client.put(member, json={"active": True}).status_code == 204
    assert client.put(member, json={"active": True}).status_code == 204  # not a second row
    assert [a["active"] for a in client.get("/surgical/anesthesiologists").json()] == [True]
    assert client.put(member, json={"active": False}).status_code == 204
    unknown = f"/surgical/anesthesiologists/{uuid.uuid4()}"
    assert client.put(unknown, json={"active": True}).status_code == 404

    changes = await session.scalars(
        select(AccessLogEntry.resource).where(
            AccessLogEntry.resource.in_(("operating_rooms", "anesthesiologists"))
        )
    )
    assert sorted(changes.all()) == ["anesthesiologists"] * 3 + ["operating_rooms"] * 2


async def test_only_an_open_room_and_a_rostered_anaesthesiologist_can_be_assigned(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    anes = await _anesthesiologist(session, graph, "Dr. Anestesia")
    surgery = await _request(session, graph)

    async def schedule(**changes: object) -> None:
        await service.schedule(
            session,
            **{
                "clinic_id": graph.clinic_id,
                "surgery_id": surgery.id,
                "room_id": room,
                "during": _span(5, 9),
                "anesthesiologist_id": anes,
                **changes,
            },
        )

    with pytest.raises(service.NotFound):
        await schedule(anesthesiologist_id=graph.doctor_id)  # a doctor, not on the roster
    yesterday = datetime.now(tz=BOGOTA).replace(hour=9) - timedelta(days=1)
    with pytest.raises(service.NotSchedulable):
        await schedule(during=Range(yesterday, yesterday + timedelta(hours=1), bounds="[)"))
    await service.save_room(
        session, clinic_id=graph.clinic_id, room_id=room, name="Quirófano 1", active=False
    )
    with pytest.raises(service.NotFound):
        await schedule()


async def test_the_approvals_and_the_list_belong_to_the_scheduled_surgery(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    anes = await _anesthesiologist(session, graph, "Dr. Anestesia")
    surgery = await _request(session, graph, supplies=["Gasas"])

    accounts = {who: await _account(session, graph, who) for who in (graph.doctor_id, anes)}

    async def sign(doctor: uuid.UUID) -> None:
        await _sign(session, graph, surgery.id, doctor, accounts[doctor])

    with pytest.raises(service.NotSchedulable):
        await sign(graph.doctor_id)  # not scheduled yet
    await service.schedule(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=surgery.id,
        room_id=room,
        during=_span(5, 9),
    )
    await sign(graph.doctor_id)
    await sign(graph.doctor_id)  # twice is still one of the two
    with pytest.raises(service.ApprovalsIncomplete):
        await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)
    await sign(anes)
    tick = {"clinic_id": graph.clinic_id, "surgery_id": surgery.id, "item": "Gasas"}
    await service.set_supply_checked(session, **tick, checked=True)
    await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)
    with pytest.raises(service.NotSchedulable):
        await service.set_supply_checked(session, **tick, checked=False)
    with pytest.raises(service.NotSchedulable):  # it is next month
        await service.complete(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)


async def test_an_emergency_is_recorded_and_completed_over_http(
    session: AsyncSession, client
) -> None:
    graph = await create_graph(session)
    room = await _room(session, graph)
    anes = await _anesthesiologist(session, graph, "Dr. Anestesia")
    doctors = [await _account(session, graph, who) for who in (graph.doctor_id, anes)]
    await session.commit()
    scope_client(client, graph)
    case = {
        "patient_id": str(graph.patient_id),
        "surgeon_id": str(graph.doctor_id),
        "specialty": "Trauma",
        "priority": "emergency",
        "supplies": ["Gasas"],
    }
    for wrong in ("patient_id", "surgeon_id"):
        unknown = {**case, wrong: str(uuid.uuid4())}
        assert client.post("/surgical/surgeries", json=unknown).status_code == 404

    url = f"/surgical/surgeries/{client.post('/surgical/surgeries', json=case).json()['id']}"
    start = datetime.now(tz=BOGOTA) - timedelta(hours=1)
    slot = {"room_id": str(room), "starts_at": start.isoformat()}
    backwards = {**slot, "ends_at": (start - timedelta(hours=1)).isoformat()}
    assert client.post(f"{url}/schedule", json=backwards).status_code == 422
    slot["ends_at"] = (start + timedelta(hours=2)).isoformat()
    assert client.post(f"{url}/schedule", json=slot).status_code == 200
    assert client.post(f"{url}/complete").status_code == 409  # not confirmed
    for account in doctors:
        assert sign_in(client, account).post(f"{url}/approvals").status_code == 204
    scope_client(client, graph)
    client.post(f"{url}/checklist", json={"item": "Gasas", "checked": True})
    assert client.post(f"{url}/confirm").status_code == 200

    detail = client.get(url).json()
    assert detail["supplies"] == [{"item": "Gasas", "checked": True}]
    assert {a["role"] for a in detail["approvals"]} == {"surgeon", "anesthesiologist"}
    assert detail["anesthesiologist_name"] == "Dr. Anestesia"

    before = await _changes(session, uuid.UUID(detail["id"]))
    await session.commit()
    done = client.post(f"{url}/complete")
    assert done.json()["status"] == "completed", done.text
    assert await _changes(session, uuid.UUID(detail["id"])) == before + 1
    assert [s["id"] for s in client.get("/surgical/surgeries").json()] == [detail["id"]]


async def test_nobody_approves_for_a_doctor(session: AsyncSession, client, staff_context) -> None:
    """Not the administrator, not reception, not a doctor of another surgery: only the two."""
    graph = await create_graph(session)
    room = await _room(session, graph)
    await _anesthesiologist(session, graph, "Dr. Anestesia")
    other = await _account(session, graph, await _surgeon(session, graph, "Dra. Otra"))
    nobody = await _account(session, graph, None)
    surgery = await _request(session, graph)
    await service.schedule(
        session, clinic_id=graph.clinic_id, surgery_id=surgery.id, room_id=room, during=_span(5, 9)
    )
    await commit(session, graph)
    url = f"/surgical/surgeries/{surgery.id}"
    for account in (graph.admin, nobody, other):
        sign_in(client, account)
        assert client.get("/surgical/approvals").json() == []
        # What the old request said is ignored: nobody names the doctor they sign for.
        body = {"role": "surgeon", "approver_doctor_id": str(graph.doctor_id)}
        assert client.post(f"{url}/approvals", json=body).status_code == 403
    denied = await session.scalar(
        select(func.count())
        .select_from(AccessLogEntry)
        .where(
            AccessLogEntry.resource_id == str(surgery.id),
            AccessLogEntry.action == "update",
            AccessLogEntry.outcome == "denied",
        )
    )
    assert denied == 3
    sign_in(client, graph.admin)
    assert client.get(url).json()["approvals"] == []
    assert client.post(f"{url}/confirm").status_code == 409


async def test_one_account_never_gives_both_approvals(session: AsyncSession, staff_context) -> None:
    """Not even when it is moved from one doctor to the other in between."""
    graph = await create_graph(session)
    room = await _room(session, graph)
    anes = await _anesthesiologist(session, graph, "Dr. Anestesia")
    surgery = await _request(session, graph)
    await service.schedule(
        session, clinic_id=graph.clinic_id, surgery_id=surgery.id, room_id=room, during=_span(5, 9)
    )
    account = await _account(session, graph, graph.doctor_id)
    await _sign(session, graph, surgery.id, graph.doctor_id, account)
    with pytest.raises(service.NotSchedulable):
        await _sign(session, graph, surgery.id, anes, account)
    # And the database refuses it whatever the code does.
    with pytest.raises(IntegrityError, match="uq_surgery_approvals_surgery_id_approved_by"):
        async with session.begin_nested():
            session.add(
                SurgeryApproval(
                    clinic_id=graph.clinic_id,
                    surgery_id=surgery.id,
                    role=ApprovalRole.ANESTHESIOLOGIST,
                    approver_doctor_id=anes,
                    approved_by=account.id,
                )
            )


async def test_an_approval_that_no_doctor_signed_does_not_count(
    session: AsyncSession, staff_context
) -> None:
    """The ones an administrator recorded before migration 0037."""
    graph = await create_graph(session)
    room = await _room(session, graph)
    anes = await _anesthesiologist(session, graph, "Dr. Anestesia")
    surgery = await _request(session, graph)
    await service.schedule(
        session, clinic_id=graph.clinic_id, surgery_id=surgery.id, room_id=room, during=_span(5, 9)
    )
    for role, doctor in (
        (ApprovalRole.SURGEON, graph.doctor_id),
        (ApprovalRole.ANESTHESIOLOGIST, anes),
    ):
        session.add(
            SurgeryApproval(
                clinic_id=graph.clinic_id,
                surgery_id=surgery.id,
                role=role,
                approver_doctor_id=doctor,
            )
        )
    await session.flush()
    with pytest.raises(service.ApprovalsIncomplete):
        await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)
    for doctor in (graph.doctor_id, anes):
        waiting = await list_to_approve(session, clinic_id=graph.clinic_id, doctor_id=doctor)
        assert [view.surgery.id for view in waiting] == [surgery.id]
        await _sign(session, graph, surgery.id, doctor, await _account(session, graph, doctor))
    await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)
