"""M6 surgical scheduling, exercised against a real PostgreSQL.

These prove the milestone's definition of done and must fail if a guarantee is
removed:

* a surgery cannot be confirmed without both approvals and a complete checklist;
* room, anaesthesiologist and surgeon conflicts are refused by the database, not
  by application logic -- shown by a raw insert that bypasses the service;
* a night-shift surgery is refused unless it is an emergency.

Plus automatic anaesthesiologist assignment and the priority-then-arrival
waitlist order the architecture requires over a strict FIFO.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import Range
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.core.timezones import BOGOTA
from src.registry.models import Doctor
from src.surgical import service
from src.surgical.models import (
    Anesthesiologist,
    ApprovalRole,
    OperatingRoom,
    Surgery,
    SurgeryPriority,
    SurgeryStatus,
)
from src.surgical.repository import get_surgery, list_waitlist
from tests.integration.factories import at, commit, create_graph, scope_client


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


async def _anesthesiologist(session: AsyncSession, graph, name: str) -> uuid.UUID:
    doctor = Doctor(clinic_id=graph.clinic_id, full_name=name, specialty="Anestesiología")
    session.add(doctor)
    await session.flush()
    session.add(Anesthesiologist(clinic_id=graph.clinic_id, doctor_id=doctor.id))
    await session.flush()
    return doctor.id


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

    await service.approve(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=surgery.id,
        role=ApprovalRole.SURGEON,
        approver_doctor_id=graph.doctor_id,
        now=at(4, 8),
    )
    with pytest.raises(service.ApprovalsIncomplete):
        await service.confirm(session, clinic_id=graph.clinic_id, surgery_id=surgery.id)

    await service.approve(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=surgery.id,
        role=ApprovalRole.ANESTHESIOLOGIST,
        approver_doctor_id=anes,
        now=at(4, 8),
    )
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

    This is the exit criterion's "not just UI validation": distinct surgeons and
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
            patient_id=graph.patient_id,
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
        patient_id=graph.patient_id,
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
    client.post(
        f"/surgical/surgeries/{sid}/approvals",
        json={"role": "surgeon", "approver_doctor_id": str(graph.doctor_id)},
    )
    client.post(
        f"/surgical/surgeries/{sid}/approvals",
        json={"role": "anesthesiologist", "approver_doctor_id": str(anes)},
    )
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

    async def sign(role: ApprovalRole, doctor: uuid.UUID) -> None:
        await service.approve(
            session,
            clinic_id=graph.clinic_id,
            surgery_id=surgery.id,
            role=role,
            approver_doctor_id=doctor,
            now=at(4, 8),
        )

    with pytest.raises(service.NotSchedulable):
        await sign(ApprovalRole.SURGEON, graph.doctor_id)  # not scheduled yet
    await service.schedule(
        session,
        clinic_id=graph.clinic_id,
        surgery_id=surgery.id,
        room_id=room,
        during=_span(5, 9),
    )
    with pytest.raises(service.NotSchedulable):
        await sign(ApprovalRole.ANESTHESIOLOGIST, graph.doctor_id)  # the surgeon, twice
    await sign(ApprovalRole.SURGEON, graph.doctor_id)
    await sign(ApprovalRole.ANESTHESIOLOGIST, anes)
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
    for role, doctor in (("surgeon", graph.doctor_id), ("anesthesiologist", anes)):
        body = {"role": role, "approver_doctor_id": str(doctor)}
        assert client.post(f"{url}/approvals", json=body).status_code == 200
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
