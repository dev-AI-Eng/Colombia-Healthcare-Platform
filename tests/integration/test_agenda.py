"""What staff see and do on the agenda: who changed an appointment, putting one outside the
hours, the month of a doctor, and the appointments that no longer fit."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.core.crypto import blind_index
from src.core.timezones import BOGOTA
from src.identity.models import BindingRelationship, PhoneBinding
from src.registry.models import Clinic, Doctor, DocumentType, Location, Patient
from src.scheduling import booking
from src.scheduling.events import ACTOR_PATIENT, CHANNEL_WHATSAPP, record_offer
from src.scheduling.models import (
    Appointment,
    AppointmentStatus,
    AvailabilityException,
    AvailabilityRule,
    ExceptionKind,
)
from tests.integration.factories import (
    PHONE,
    Graph,
    appointment,
    at,
    commit,
    create_graph,
    sign_in,
)

WHY = "La paciente viaja mañana y la doctora la recibe."
MONTH = at(1, 0).strftime("%Y-%m")
EVERY_DAY = range(7)


@pytest.fixture
async def desk(
    session: AsyncSession, client: TestClient, staff_context: object
) -> tuple[TestClient, Graph]:
    """A receptionist, and a doctor who works 8:00 to 12:00 every day."""
    graph = await create_graph(session, consent=True)
    session.add_all(_hours(graph, day, 8, 12) for day in EVERY_DAY)
    session.add(
        PhoneBinding(
            clinic_id=graph.clinic_id,
            phone_e164_bidx=blind_index(PHONE),
            patient_id=graph.patient_id,
            relationship_kind=BindingRelationship.SELF,
        )
    )
    clinic = await session.get_one(Clinic, graph.clinic_id)
    clinic.settings = {"public_phone_e164": "+576015550101"}
    await commit(session, graph)
    return sign_in(client, graph.staff), graph


def _hours(graph: Graph, weekday: int, start: int, end: int, **more: Any) -> AvailabilityRule:
    return AvailabilityRule(
        **{
            "clinic_id": graph.clinic_id,
            "doctor_id": graph.doctor_id,
            "location_id": graph.location_id,
            "weekday": weekday,
            "start_time": dt.time(start),
            "end_time": dt.time(end),
            "valid_from": dt.date(2020, 1, 1),
            **more,
        }
    )


async def _add(session: AsyncSession, graph: Graph, *rows: Any) -> None:
    session.add_all(rows)
    await commit(session, graph)


def _wanted(graph: Graph, start: dt.datetime, **more: Any) -> dict[str, Any]:
    return {
        "patient_id": str(graph.patient_id),
        "doctor_id": str(graph.doctor_id),
        "location_id": str(graph.location_id),
        "appointment_type_id": str(graph.appointment_type_id),
        "start": start.isoformat(),
        **more,
    }


async def _offered(session: AsyncSession, graph: Graph, moving: Appointment) -> list[Appointment]:
    """Two dates the agent holds for a patient who asked to move this appointment."""
    held = []
    for day in (12, 13):
        result = await booking.hold(
            session,
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            doctor_id=graph.doctor_id,
            location_id=graph.location_id,
            appointment_type_id=graph.appointment_type_id,
            start=at(day, 9),
            end=at(day, 9, 20),
            now=dt.datetime.now(dt.UTC),
            replaces_appointment_id=moving.id,
        )
        assert result.appointment is not None
        held.append(result.appointment)
    await commit(session, graph)
    return held


async def _states(session: AsyncSession, graph: Graph) -> dict[str, int]:
    await commit(session, graph)
    rows = await session.execute(
        select(Appointment.status, func.count()).group_by(Appointment.status)
    )
    return {str(status): count for status, count in rows}


# --------------------------------------------------------------- who changed it
async def test_every_appointment_says_who_changed_it_last(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    body = _wanted(graph, at(6, 9), idempotency_key="one-click")
    booked = client.post("/review/appointments", json=body)
    assert booked.status_code == 201, booked.text
    # The same click twice is one appointment, and one thing that happened to it.
    assert client.post("/review/appointments", json=body).json()["id"] == booked.json()["id"]
    imported = appointment(graph, at(7, 9))
    by_agent = appointment(graph, at(8, 9))
    session.add_all([imported, by_agent])
    await session.flush()
    await booking.cancel(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=by_agent.id,
        actor=ACTOR_PATIENT,
        channel=CHANNEL_WHATSAPP,
    )
    await commit(session, graph)

    listed = client.get("/review/appointments").json()["items"]
    said = {
        row["id"]: row["last_change"]
        and [row["last_change"][key] for key in ("kind", "actor", "actor_name", "channel")]
        for row in listed
    }
    assert said == {
        booked.json()["id"]: ["booked", "staff", "Mateo Recepción", "staff_web"],
        str(imported.id): None,
        str(by_agent.id): ["cancelled", "patient", None, "whatsapp"],
    }
    history = client.get(f"/review/appointments/{booked.json()['id']}/history").json()
    assert [entry["kind"] for entry in history] == ["booked"]


async def test_the_history_follows_an_appointment_through_its_moves(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    first = client.post("/review/appointments", json=_wanted(graph, at(6, 9))).json()["id"]
    moved = client.post(
        f"/review/appointments/{first}/reschedule", json={"start": at(7, 9).isoformat()}
    )
    assert moved.status_code == 201, moved.text
    second = moved.json()["id"]
    # The one on the new date has no event of its own, and still says who put it there.
    assert moved.json()["last_change"]["kind"] == "rescheduled"
    assert moved.json()["last_change"]["actor_name"] == "Mateo Recepción"

    # The patient is offered two dates and takes one; the other must not appear in the history.
    current = await session.get_one(Appointment, second)
    chosen, _ = await _offered(session, graph, current)
    await record_offer(
        session,
        clinic_id=graph.clinic_id,
        doctor_id=graph.doctor_id,
        location_id=graph.location_id,
        appointment_id=current.id,
        count=2,
        channel=CHANNEL_WHATSAPP,
    )
    await booking.move_into_hold(
        session,
        clinic_id=graph.clinic_id,
        hold_id=chosen.id,
        now=dt.datetime.now(dt.UTC),
        channel=CHANNEL_WHATSAPP,
    )
    await commit(session, graph)

    told = [
        (entry["kind"], entry["actor_name"] or entry["actor"], entry["appointment_id"])
        for entry in client.get(f"/review/appointments/{second}/history").json()
    ]
    assert told == [
        ("booked", "Mateo Recepción", first),
        ("rescheduled", "Mateo Recepción", first),
        ("offered", "system", second),
        ("rescheduled", "patient", second),
        ("confirmed", "patient", str(chosen.id)),
    ]
    # The same story from either end.
    for appointment_id in (first, str(chosen.id)):
        other = client.get(f"/review/appointments/{appointment_id}/history").json()
        assert [entry["kind"] for entry in other] == [kind for kind, _, _ in told]


async def test_another_clinics_history_is_not_found(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    other = await create_graph(session, name="Otra Clínica")
    theirs = appointment(other, at(6, 9))
    session.add(theirs)
    await commit(session, graph)
    assert client.get(f"/review/appointments/{theirs.id}/history").status_code == 404


# ------------------------------------------------------- outside the clinic's hours
async def test_staff_may_book_outside_the_hours_and_say_why(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    late = _wanted(graph, at(6, 15))
    assert client.post("/review/appointments", json=late).status_code == 422
    booked = client.post("/review/appointments", json={**late, "override_reason": f"  {WHY} "})
    assert booked.status_code == 201, booked.text
    assert booked.json()["last_change"]["reason"] == WHY

    await commit(session, graph)
    [entry] = await session.scalars(
        select(AccessLogEntry).where(AccessLogEntry.resource == "appointment_overrides")
    )
    assert (entry.resource_id, entry.actor_id) == (booked.json()["id"], str(graph.staff.id))
    # Free text that may name the patient, in a log that can never be corrected.
    assert WHY not in str((entry.detail, entry.fields_disclosed))


async def test_saying_why_skips_the_hours_and_nothing_else(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    gone = Doctor(
        clinic_id=graph.clinic_id, full_name="Se Fue", specialty="Pediatría", active=False
    )
    await _add(session, graph, gone, appointment(graph, at(6, 15)))

    def answer(**change: Any) -> int:
        wanted = _wanted(graph, at(6, 17), override_reason=WHY) | change
        return client.post("/review/appointments", json=wanted).status_code

    assert answer(start=at(6, 15, 10).isoformat()) == 409, "somebody is there then"
    assert answer(duration_minutes=37) == 422, "lengths go in steps of 5"
    assert answer(doctor_id=str(gone.id)) == 422, "the doctor left"
    assert answer(patient_id=str(graph.doctor_id)) == 422, "no such patient"
    assert answer(location_id=str(graph.doctor_id)) == 422, "no such site"
    assert answer(override_reason="  porque sí ") == 422, "that says nothing"
    assert answer() == 201


async def test_a_doctor_who_left_is_neither_offered_nor_booked(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    search = {
        "doctor_id": str(graph.doctor_id),
        "appointment_type_id": str(graph.appointment_type_id),
        "start_date": str(at(6, 0).date()),
        "end_date": str(at(6, 0).date()),
    }
    assert client.get("/review/availability/slots", params=search).json() != []
    (await session.get_one(Doctor, graph.doctor_id)).active = False
    await commit(session, graph)
    assert client.get("/review/availability/slots", params=search).json() == []
    refused = client.post("/review/appointments", json=_wanted(graph, at(6, 9)))
    assert refused.status_code == 422
    assert "no atiende en esta clínica" in refused.json()["detail"]


async def test_an_appointment_moves_to_another_doctor_only_where_they_work(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    south = Location(clinic_id=graph.clinic_id, name="Sede Sur", address="Calle 9 # 1-1")
    ivan = Doctor(clinic_id=graph.clinic_id, full_name="Iván Ríos", specialty="Medicina General")
    booked = appointment(graph, at(6, 9))
    session.add_all([south, ivan, booked])
    await session.flush()
    await _add(
        session,
        graph,
        *(_hours(graph, day, 8, 12, doctor_id=ivan.id, location_id=south.id) for day in EVERY_DAY),
    )
    move = {"start": at(7, 9).isoformat(), "doctor_id": str(ivan.id)}
    path = f"/review/appointments/{booked.id}/reschedule"
    assert client.post(path, json=move).status_code == 422, "not at this site"
    moved = client.post(path, json={**move, "location_id": str(south.id)})
    assert moved.status_code == 201, moved.text
    assert (moved.json()["doctor_name"], moved.json()["location_name"]) == ("Iván Ríos", "Sede Sur")


async def test_a_patient_may_do_none_of_it(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    mine = appointment(graph, at(6, 9))
    await _add(session, graph, mine)
    as_patient = {"X-Patient-Phone": PHONE}
    move = {"start": at(7, 9).isoformat()}
    path = f"/review/appointments/{mine.id}"
    for more in (
        {"override_reason": WHY},
        {"doctor_id": str(graph.doctor_id)},
        {"location_id": str(graph.location_id)},
    ):
        refused = client.post(f"{path}/reschedule", json={**move, **more}, headers=as_patient)
        assert refused.status_code == 403, refused.text
    assert client.post(f"{path}/confirm", headers=as_patient).status_code == 403
    assert client.post(f"{path}/reschedule", json=move, headers=as_patient).status_code == 201


# --------------------------------------------------- a change the patient left halfway
async def test_staff_can_give_a_patient_one_of_the_dates_held_for_them(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    """The patient was offered dates by message and calls instead of answering. The date they
    want is held for them, which must not stop reception from giving it to them."""
    client, graph = desk
    stuck = appointment(graph, at(6, 9))
    await _add(session, graph, stuck)
    held, _ = await _offered(session, graph, stuck)
    moved = client.post(
        f"/review/appointments/{stuck.id}/reschedule",
        json={"start": held.during.lower.isoformat()},  # type: ignore[union-attr]
    )
    assert moved.status_code == 201, moved.text
    assert await _states(session, graph) == {"rescheduled": 1, "scheduled": 1}


async def test_a_move_that_fails_gives_none_of_the_held_dates_back(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    _, graph = desk
    stuck = appointment(graph, at(6, 9))
    await _add(session, graph, stuck, appointment(graph, at(8, 9)))
    await _offered(session, graph, stuck)
    result = await booking.reschedule(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=stuck.id,
        start=at(8, 9),
        end=at(8, 9, 20),
    )
    assert result.appointment is None
    assert await _states(session, graph) == {"scheduled": 2, "hold": 2}


async def test_confirming_a_date_held_for_a_move_completes_the_move(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    """It became a second appointment, and the patient was expected at both."""
    client, graph = desk
    stuck = appointment(graph, at(6, 9))
    await _add(session, graph, stuck)
    held, _ = await _offered(session, graph, stuck)
    confirmed = client.post(f"/review/appointments/{held.id}/confirm")
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["last_change"]["actor_name"] == "Mateo Recepción"
    assert await _states(session, graph) == {"rescheduled": 1, "confirmed": 1}
    # The patient chose by phone, so nothing has told them in writing yet.
    assert await session.scalar(
        select(Appointment.first_message_sent_at.is_(None)).where(Appointment.id == held.id)
    )


@pytest.mark.parametrize(
    ("action", "body", "left"), [("confirm", None, "confirmed"), ("cancel", {}, "cancelled")]
)
async def test_deciding_about_the_appointment_gives_the_held_dates_back(
    desk: tuple[TestClient, Graph],
    session: AsyncSession,
    action: str,
    body: dict[str, Any] | None,
    left: str,
) -> None:
    client, graph = desk
    stuck = appointment(graph, at(6, 9))
    await _add(session, graph, stuck)
    await _offered(session, graph, stuck)
    done = client.post(f"/review/appointments/{stuck.id}/{action}", json=body)
    assert done.status_code == 200, done.text
    assert done.json()["last_change"]["kind"] == left
    assert done.json()["last_change"]["actor_name"] == "Mateo Recepción"
    assert await _states(session, graph) == {left: 1}


async def test_reception_resolves_a_stuck_change_without_touching_the_database(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    """M11's exit criterion. Everything after the appointment exists goes through the API, as
    a receptionist and as the patient's messages."""
    client, graph = desk
    stuck = appointment(graph, at(20, 9))
    await _add(session, graph, stuck)

    def patient_says(text: str) -> dict[str, Any]:
        said = client.post("/review/conversation/turn", json={"sender_phone": PHONE, "text": text})
        assert said.status_code == 200, said.text
        answer: dict[str, Any] = said.json()
        return answer

    patient_says("necesito cambiar la cita")
    # The second list is the last one: turning it down gets the closing message and one case,
    # however many times the patient says it again.
    for _ in range(4):
        patient_says("ninguna de esas")

    [case] = client.get("/review/escalations", params={"status": "open"}).json()["items"]
    assert case["reason"] == "no_acceptable_slot"
    assert case["appointment"]["id"] == str(stuck.id)
    contact = client.post(
        f"/review/patients/{case['patient_id']}/contact", json={"escalation_id": case["id"]}
    )
    assert contact.json()["phone_e164"] == PHONE
    moved = client.post(
        f"/review/appointments/{stuck.id}/reschedule",
        json={"start": at(21, 17).isoformat(), "override_reason": WHY},
    )
    assert moved.status_code == 201, moved.text
    closed = client.post(
        f"/review/escalations/{case['id']}/resolve", json={"note": "Quedó para las 5 de la tarde."}
    )
    assert closed.status_code == 200, closed.text
    assert client.get("/review/escalations", params={"status": "open"}).json()["items"] == []

    # The agent picks up from what staff did.
    patient_says("Confirmo mi asistencia")
    now = client.get(f"/review/appointments/{moved.json()['id']}").json()
    assert now["status"] == "confirmed"
    history = client.get(f"/review/appointments/{moved.json()['id']}/history").json()
    assert [(entry["kind"], entry["actor"]) for entry in history] == [
        ("offered", "system"),
        ("offered", "system"),
        ("rescheduled", "staff"),
        ("confirmed", "patient"),
    ]


# ---------------------------------------------------------------------- the month
async def test_the_month_shows_the_hours_the_time_off_and_what_is_free(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk

    def change(day: int, kind: ExceptionKind, *times: int) -> AvailabilityException:
        start, end = (dt.time(hour) for hour in times) if times else (None, None)
        return AvailabilityException(
            clinic_id=graph.clinic_id,
            doctor_id=graph.doctor_id,
            on_date=at(day, 0).date(),
            kind=kind,
            start_time=start,
            end_time=end,
        )

    soon = dt.datetime.now(dt.UTC) + dt.timedelta(minutes=10)
    ago = soon - dt.timedelta(minutes=20)
    hold, moved = AppointmentStatus.HOLD, AppointmentStatus.RESCHEDULED
    await _add(
        session,
        graph,
        change(9, ExceptionKind.UNAVAILABLE),
        change(10, ExceptionKind.UNAVAILABLE, 8, 10),
        change(11, ExceptionKind.EXTRA_HOURS, 14, 16),
        appointment(graph, at(12, 9)),
        appointment(graph, at(12, 10), status=hold, expires_at=soon),
        appointment(graph, at(12, 11), status=hold, expires_at=ago),
        appointment(graph, at(12, 8), status=AppointmentStatus.CANCELLED),
        appointment(graph, at(12, 8), status=moved),
    )
    answer = client.get(f"/review/doctors/{graph.doctor_id}/calendar", params={"month": MONTH})
    assert answer.status_code == 200, answer.text
    month = answer.json()
    days = {int(day["date"][-2:]): day for day in month["days"]}
    assert len(days) == ((at(1, 0) + dt.timedelta(days=31)).replace(day=1) - at(1, 0)).days

    def spans(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
        assert all(row["start"].endswith("-05:00") for row in rows)
        return [(row["start"][11:16], row["end"][11:16]) for row in rows]

    assert spans(days[8]["hours"]) == [("08:00", "12:00")]
    assert days[8]["hours"][0]["location_name"] == "Sede"
    assert (spans(days[8]["free"]), days[8]["free_minutes"]) == ([("08:00", "12:00")], 240)
    assert days[9]["time_off"] == [{"start": None, "end": None}]
    assert (days[9]["hours"], days[9]["free"]) == ([], [])
    assert days[10]["time_off"] == [{"start": "08:00:00", "end": "10:00:00"}]
    assert spans(days[10]["hours"]) == spans(days[10]["free"]) == [("10:00", "12:00")]
    assert spans(days[11]["hours"]) == [("08:00", "12:00"), ("14:00", "16:00")]
    assert days[11]["hours"][1]["location_name"] is None
    assert [
        (row["start"][11:16], row["status"], row["patient_name"])
        for row in days[12]["appointments"]
    ] == [("09:00", "scheduled", "Ana Gómez Ruiz"), ("10:00", "hold", "Ana Gómez Ruiz")]
    assert spans(days[12]["free"]) == [("08:00", "09:00"), ("09:20", "10:00"), ("10:20", "12:00")]

    # Each one shown names the patient, so each one is an entry.
    await commit(session, graph)
    read = await session.scalar(
        select(func.count())
        .select_from(AccessLogEntry)
        .where(AccessLogEntry.resource == "appointments", AccessLogEntry.action == "read")
    )
    assert read == 2


async def test_the_month_never_shows_as_free_what_cannot_be_booked(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    """The screen that books and the calendar read the same agenda."""
    client, graph = desk
    await _add(session, graph, appointment(graph, at(12, 9, 10)))
    month = client.get(
        f"/review/doctors/{graph.doctor_id}/calendar", params={"month": MONTH}
    ).json()
    free = [
        (dt.datetime.fromisoformat(span["start"]), dt.datetime.fromisoformat(span["end"]))
        for day in month["days"]
        for span in day["free"]
    ]
    search = {
        "doctor_id": str(graph.doctor_id),
        "appointment_type_id": str(graph.appointment_type_id),
        "start_date": month["days"][0]["date"],
        "end_date": month["days"][-1]["date"],
        "limit": 200,
    }
    slots = client.get("/review/availability/slots", params=search).json()
    assert len(slots) > 100
    for slot in slots:
        start, end = (dt.datetime.fromisoformat(slot[key]) for key in ("start", "end"))
        assert any(opens <= start and end <= closes for opens, closes in free), slot
    for start, _ in free:
        if start > dt.datetime.fromisoformat(slots[-1]["start"]):
            break
        assert any(dt.datetime.fromisoformat(slot["start"]) == start for slot in slots), start


async def test_a_holiday_has_its_name_and_the_past_is_not_free(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk

    def days(month: str) -> list[dict[str, Any]]:
        answer = client.get(f"/review/doctors/{graph.doctor_id}/calendar", params={"month": month})
        found: list[dict[str, Any]] = answer.json()["days"]
        return found

    [new_year, *_] = days(f"{dt.datetime.now(BOGOTA).year + 1}-01")
    assert (new_year["holiday"], new_year["hours"], new_year["free"]) == ("Año Nuevo", [], [])
    past = days("2024-02")
    assert len(past) == 29
    assert past[0]["hours"] != []
    assert all(day["free"] == [] for day in past)

    (await session.get_one(Doctor, graph.doctor_id)).active = False
    await commit(session, graph)
    assert all(day["free"] == [] for day in days(MONTH))


async def test_the_month_is_of_this_clinics_doctor_and_a_real_month(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    other = await create_graph(session, name="Otra Clínica")
    await commit(session, graph)
    theirs = f"/review/doctors/{other.doctor_id}/calendar"
    assert client.get(theirs, params={"month": MONTH}).status_code == 404
    ours = f"/review/doctors/{graph.doctor_id}/calendar"
    for month in ("2027-13", "2027-1", "1999-01", "enero"):
        assert client.get(ours, params={"month": month}).status_code == 422, month


# ------------------------------------------------------------------ what no longer fits
def _conflicts(client: TestClient) -> list[tuple[str, str]]:
    answer = client.get("/review/conflicts")
    assert answer.status_code == 200, answer.text
    return [(row["kind"], row["appointment"]["start"][8:16]) for row in answer.json()["items"]]


def _when(start: dt.datetime) -> str:
    return start.isoformat()[8:16]


async def test_what_the_clinic_changed_under_an_appointment_is_a_conflict(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    off = {"clinic_id": graph.clinic_id, "doctor_id": graph.doctor_id}
    unavailable = ExceptionKind.UNAVAILABLE
    new_year = dt.datetime(dt.datetime.now(BOGOTA).year + 1, 1, 1, 9, tzinfo=BOGOTA)
    await _add(
        session,
        graph,
        appointment(graph, at(5, 9)),
        appointment(graph, at(5, 11, 50)),
        appointment(graph, at(6, 9)),
        appointment(graph, at(7, 9)),
        appointment(graph, at(7, 11)),
        appointment(graph, at(8, 15), status=AppointmentStatus.CANCELLED),
        appointment(graph, new_year),
        AvailabilityException(**off, on_date=at(6, 0).date(), kind=unavailable),
        AvailabilityException(
            **off,
            on_date=at(7, 0).date(),
            kind=unavailable,
            start_time=dt.time(11, 10),
            end_time=dt.time(12),
        ),
    )
    assert sorted(_conflicts(client)) == sorted(
        [
            ("holiday", _when(new_year)),
            ("outside_hours", _when(at(5, 11, 50))),
            ("time_off", _when(at(6, 9))),
            ("time_off", _when(at(7, 11))),
        ]
    )
    said = {
        row["kind"]: row["detail_es"] for row in client.get("/review/conflicts").json()["items"]
    }
    assert said["holiday"] == "Ese día es festivo: Año Nuevo."
    assert said["outside_hours"].endswith("no atiende a esa hora en Sede.")

    # Only what was shown was read: one page of one.
    before = await session.scalar(select(func.count()).select_from(AccessLogEntry))
    await commit(session, graph)
    page = client.get("/review/conflicts", params={"limit": 1}).json()
    assert (len(page["items"]), page["total"]) == (1, 4)
    await commit(session, graph)
    after = await session.scalar(select(func.count()).select_from(AccessLogEntry))
    assert (after or 0) - (before or 0) == 1


async def test_where_staff_put_it_on_purpose_is_not_a_conflict_until_something_changes(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    wanted = _wanted(graph, at(6, 15), override_reason=WHY)
    booked = client.post("/review/appointments", json=wanted).json()["id"]
    client.post(
        f"/review/appointments/{booked}/reschedule",
        json={"start": at(7, 15).isoformat(), "override_reason": WHY},
    )
    assert _conflicts(client) == []
    # The doctor will not be there after all: whoever placed it did not know that. Committed
    # first so that this has a time of its own, later than theirs.
    await commit(session, graph)
    await _add(
        session,
        graph,
        AvailabilityException(
            clinic_id=graph.clinic_id,
            doctor_id=graph.doctor_id,
            on_date=at(7, 0).date(),
            kind=ExceptionKind.UNAVAILABLE,
        ),
    )
    assert _conflicts(client) == [("time_off", _when(at(7, 15)))]


async def test_a_doctor_who_left_and_a_patient_in_two_places_are_conflicts(
    desk: tuple[TestClient, Graph], session: AsyncSession
) -> None:
    client, graph = desk
    ivan = Doctor(clinic_id=graph.clinic_id, full_name="Iván Ríos", specialty="Pediatría")
    luis = Patient(
        clinic_id=graph.clinic_id,
        document_type=DocumentType.CC,
        document_number="1020304051",
        document_number_bidx=blind_index("1020304051"),
        given_names="Luis",
        family_names="Díaz",
    )
    session.add_all([ivan, luis])
    await session.flush()

    def with_ivan(start: dt.datetime, minutes: int = 20, **more: Any) -> Appointment:
        row = appointment(graph, start, minutes=minutes, **more)
        row.doctor_id = ivan.id
        return row

    await _add(
        session,
        graph,
        # Ana: a long one, a second inside it, and a third that starts when the first ends.
        appointment(graph, at(5, 9), minutes=60),
        with_ivan(at(5, 9, 30)),
        with_ivan(at(5, 10)),
        # Somebody else at the same time is nobody's problem.
        with_ivan(at(6, 9)),
        appointment(graph, at(6, 9), patient_id=luis.id),
    )
    # Iván has no hours at all, which the clinic's setup page says once: not one conflict each.
    assert _conflicts(client) == [("patient_overlap", _when(at(5, 9)))]
    [row] = client.get("/review/conflicts").json()["items"]
    assert row["other"]["start"] == at(5, 9, 30).isoformat()
    assert row["detail_es"] == "La misma persona tiene otra cita a esa hora con Iván Ríos."

    ivan.active = False
    await commit(session, graph)
    assert [kind for kind, _ in _conflicts(client)].count("doctor_inactive") == 3
