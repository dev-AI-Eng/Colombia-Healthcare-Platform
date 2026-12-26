"""M9 telemedicine, against a real PostgreSQL.

The exit criterion is proven here and must fail if the guarantee is removed:

* **A confirmed telemedicine appointment produces a valid, time-boxed join link
  on both sides.** `enable` refuses an unconfirmed appointment; `join` returns the
  patient's and the doctor's provider URL only inside the time box, and the link
  is dead before it opens, after it closes, and once the session is completed.
* **The link follows the appointment.** Cancelled, both sides are closed; moved, the same
  link opens at the new hour and no longer at the old one, whoever moved it.
* **The links are delivered.** The worker e-mails each side's once, through the message gate,
  and the patient's only with their authorization.

Every access is audited; the route-level half of that is in
`test_review_api.py::test_every_patient_data_route_records_an_audit_entry`.

Tests use the deterministic `FakeVideoProvider` or an address no server answers, never a
live vendor, and a sender that records instead of sending.
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.channels.provider import FakeTextSender
from src.core.timezones import BOGOTA
from src.identity.models import ConsentChannel, ConsentPurpose
from src.registry.models import Clinic, Doctor, Patient
from src.scheduling import booking
from src.scheduling.events import CHANNEL_SIMULATOR
from src.scheduling.models import Appointment, AppointmentStatus, CancelledBy
from src.telemedicine import service
from src.telemedicine.models import TelemedicineStatus
from src.telemedicine.provider import FakeVideoProvider, JitsiProvider
from src.telemedicine.repository import get_session, list_sessions
from src.workers import video_links
from tests.integration.factories import appointment, at, create_graph, grant, scope_client

_PROVIDER = FakeVideoProvider()
_START = dt.datetime(2026, 6, 1, 9, 0, tzinfo=BOGOTA)


async def _count(session: AsyncSession, action: str) -> int:
    total = await session.scalar(
        select(func.count())
        .select_from(text("audit.access_log"))
        .where(text(f"resource = 'telemedicine_sessions' AND action = '{action}'"))
    )
    return total or 0


async def _confirmed_appointment(session: AsyncSession, graph, *, start: dt.datetime) -> uuid.UUID:
    appt = appointment(graph, start, minutes=20, status=AppointmentStatus.CONFIRMED)
    session.add(appt)
    await session.flush()
    return appt.id


async def _enable(session: AsyncSession, graph, appointment_id: uuid.UUID):
    return await service.enable(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=appointment_id,
        provider=_PROVIDER,
        now=_START,
    )


def test_fake_provider_is_deterministic() -> None:
    a = FakeVideoProvider().create_room(reference="appt-1")
    b = FakeVideoProvider().create_room(reference="appt-1")
    assert a == b
    assert a.patient_url != a.doctor_url  # each side gets its own URL


async def test_enable_requires_a_confirmed_appointment(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appt = appointment(graph, _START, status=AppointmentStatus.SCHEDULED)
    session.add(appt)
    await session.flush()
    with pytest.raises(service.NotConfirmed):
        await _enable(session, graph, appt.id)


async def test_enable_creates_a_session_with_two_tokens_and_a_time_box(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appointment_id = await _confirmed_appointment(session, graph, start=_START)

    telemedicine = await _enable(session, graph, appointment_id)

    assert telemedicine.status == TelemedicineStatus.SCHEDULED
    assert telemedicine.patient_token and telemedicine.doctor_token
    assert telemedicine.patient_token != telemedicine.doctor_token
    # The link opens 15 minutes before the start and closes 30 after the 20-minute end.
    assert telemedicine.valid_from == _START - dt.timedelta(minutes=15)
    assert telemedicine.valid_until == _START + dt.timedelta(minutes=20 + 30)
    assert await _count(session, "create") >= 1


async def test_enable_is_idempotent_per_appointment(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appointment_id = await _confirmed_appointment(session, graph, start=_START)
    first = await _enable(session, graph, appointment_id)
    second = await _enable(session, graph, appointment_id)
    assert first.id == second.id


async def test_both_sides_get_a_valid_time_boxed_link(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appointment_id = await _confirmed_appointment(session, graph, start=_START)
    telemedicine = await _enable(session, graph, appointment_id)
    during = _START  # inside [start-15, end+30]

    patient = await service.join(
        session, clinic_id=graph.clinic_id, token=telemedicine.patient_token, now=during
    )
    assert patient.side == "patient"
    assert patient.url == telemedicine.patient_url

    doctor = await service.join(
        session, clinic_id=graph.clinic_id, token=telemedicine.doctor_token, now=during
    )
    assert doctor.side == "doctor"
    assert doctor.url == telemedicine.doctor_url

    await session.refresh(telemedicine)
    assert telemedicine.status == TelemedicineStatus.JOINED
    assert telemedicine.patient_joined_at is not None
    assert telemedicine.doctor_joined_at is not None
    assert await _count(session, "disclose") >= 2  # one per side


async def test_a_link_is_dead_before_and_after_the_window(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appointment_id = await _confirmed_appointment(session, graph, start=_START)
    telemedicine = await _enable(session, graph, appointment_id)

    too_early = telemedicine.valid_from - dt.timedelta(minutes=1)
    too_late = telemedicine.valid_until + dt.timedelta(minutes=1)
    for moment in (too_early, too_late):
        with pytest.raises(service.LinkExpired):
            await service.join(
                session, clinic_id=graph.clinic_id, token=telemedicine.patient_token, now=moment
            )


async def test_a_completed_sessions_link_is_dead(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appointment_id = await _confirmed_appointment(session, graph, start=_START)
    telemedicine = await _enable(session, graph, appointment_id)

    await service.complete(session, clinic_id=graph.clinic_id, session_id=telemedicine.id)
    assert await _count(session, "update") >= 1

    with pytest.raises(service.LinkExpired):
        await service.join(
            session, clinic_id=graph.clinic_id, token=telemedicine.patient_token, now=_START
        )


async def test_an_unknown_token_is_not_found(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    with pytest.raises(service.NotFound):
        await service.join(session, clinic_id=graph.clinic_id, token="nope", now=_START)


async def test_enable_join_and_complete_over_http(
    session: AsyncSession, client, staff_context
) -> None:
    graph = await create_graph(session, hours=True)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    now = dt.datetime.now(tz=BOGOTA)
    appointment_id = await _confirmed_appointment(session, graph, start=now)
    await session.commit()
    scope_client(client, graph)

    created = client.post("/telemedicine/sessions", json={"appointment_id": str(appointment_id)})
    assert created.status_code == 201, created.text
    body = created.json()
    session_id = body["id"]
    assert body["status"] == "scheduled"
    patient_path = "/telemedicine/join/" + body["patient_link"].split("/telemedicine/join/", 1)[1]

    assert client.get(f"/telemedicine/sessions/{session_id}").status_code == 200

    # The patient's link is valid and time-boxed: following it now redirects to the room.
    hop = client.get(patient_path, follow_redirects=False)
    assert hop.status_code == 302, hop.text
    assert "role=patient" in hop.headers["location"]

    done = client.post(f"/telemedicine/sessions/{session_id}/complete")
    assert done.status_code == 200
    assert done.json()["status"] == "completed"

    # Once completed, the same link is dead.
    assert client.get(patient_path, follow_redirects=False).status_code == 410


async def test_a_session_needs_the_patients_telemedicine_consent(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.SENSITIVE_DATA)  # another purpose is not enough
    appointment_id = await _confirmed_appointment(session, graph, start=_START)

    with pytest.raises(service.ConsentMissing):
        await _enable(session, graph, appointment_id)
    assert await list_sessions(session, clinic_id=graph.clinic_id) == []


async def test_withdrawing_the_consent_closes_both_links(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    consent = await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appointment_id = await _confirmed_appointment(session, graph, start=_START)
    telemedicine = await _enable(session, graph, appointment_id)

    consent.revoked_at = at(2, 9)
    await session.flush()

    for token in (telemedicine.patient_token, telemedicine.doctor_token):
        with pytest.raises(service.LinkExpired):
            await service.join(session, clinic_id=graph.clinic_id, token=token, now=_START)
    with pytest.raises(service.ConsentMissing):  # nor are the links handed out again
        await _enable(session, graph, appointment_id)


async def test_a_deleted_patients_sessions_are_gone_and_their_link_is_dead(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    appointment_id = await _confirmed_appointment(session, graph, start=_START)
    telemedicine = await _enable(session, graph, appointment_id)
    await session.execute(
        update(Patient).where(Patient.id == graph.patient_id).values(deleted_at=at(2, 9))
    )

    clinic = graph.clinic_id
    assert await list_sessions(session, clinic_id=clinic) == []
    assert await get_session(session, clinic_id=clinic, session_id=telemedicine.id) is None
    with pytest.raises(service.NotFound):
        await service.complete(session, clinic_id=clinic, session_id=telemedicine.id)
    with pytest.raises(service.NotFound):
        await service.join(session, clinic_id=clinic, token=telemedicine.patient_token, now=_START)
    with pytest.raises(service.AppointmentNotFound):
        await _enable(session, graph, appointment_id)


# ------------------------------------------------------------ the appointment changes


async def _video(session: AsyncSession, graph, *, provider=_PROVIDER):
    """A confirmed appointment three days into the anchor month, with its session."""
    appointment_id = await _confirmed_appointment(session, graph, start=at(3, 9))
    return await service.enable(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=appointment_id,
        provider=provider,
        now=at(1, 9),
    )


async def _opens(session: AsyncSession, graph, token: str, now: dt.datetime) -> bool:
    try:
        await service.join(session, clinic_id=graph.clinic_id, token=token, now=now)
    except service.LinkExpired:
        return False
    return True


async def test_cancelling_the_appointment_closes_both_links(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    video = await _video(session, graph)
    assert await _opens(session, graph, video.patient_token, at(3, 9))

    await booking.cancel(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=video.appointment_id,
        cancelled_by=CancelledBy.CLINIC,
    )

    for token in (video.patient_token, video.doctor_token):
        assert not await _opens(session, graph, token, at(3, 9))


@pytest.mark.parametrize("by", ["staff", "patient"])
async def test_a_moved_appointment_takes_its_link_along(
    session: AsyncSession, staff_context, by: str
) -> None:
    """Staff write a new time; a patient picks a held one. Both leave one session."""
    graph = await create_graph(session, hours=True)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    video = await _video(session, graph)
    original, patient, doctor = video.appointment_id, video.patient_token, video.doctor_token
    video.patient_link_sent_at = at(1, 10)
    if by == "staff":
        moved = await booking.reschedule(
            session,
            clinic_id=graph.clinic_id,
            appointment_id=original,
            start=at(4, 15),
            end=at(4, 15, 20),
            now=at(1, 11),
        )
    else:
        held = appointment(graph, at(4, 15), status=AppointmentStatus.HOLD)
        held.expires_at = at(1, 12)
        held.rescheduled_from_appointment_id = original
        session.add(held)
        await session.flush()
        moved = await booking.move_into_hold(
            session,
            clinic_id=graph.clinic_id,
            hold_id=held.id,
            now=at(1, 11),
            channel=CHANNEL_SIMULATOR,
        )
    assert moved.appointment is not None

    assert video.appointment_id == moved.appointment.id
    for token in (patient, doctor):
        assert not await _opens(session, graph, token, at(3, 9))
        assert await _opens(session, graph, token, at(4, 15))
    assert video.patient_link_sent_at is None  # so the new date is e-mailed


async def test_another_doctor_gets_another_link(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    other = Doctor(clinic_id=graph.clinic_id, full_name="Luis Vera", specialty="Medicina General")
    session.add(other)
    await session.flush()
    video = await _video(session, graph)
    first, patient = video.doctor_token, video.patient_token
    moved = await booking.reschedule(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=video.appointment_id,
        start=at(4, 15),
        end=at(4, 15, 20),
        doctor_id=other.id,
        now=at(1, 11),
        override_reason="El médico está enfermo",
    )
    assert moved.ok
    with pytest.raises(service.NotFound):
        await _opens(session, graph, first, at(4, 15))
    assert await _opens(session, graph, video.doctor_token, at(4, 15))
    assert await _opens(session, graph, patient, at(4, 15))


# ------------------------------------------------------------------- the video server


async def test_without_a_provider_there_is_no_session(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    with pytest.raises(service.ProviderMissing):
        await _video(session, graph, provider=None)


# --------------------------------------------------------------------------- delivery

_JITSI = JitsiProvider("https://video.clinica.example")
_BASE = "https://panel.clinica.example"


async def _deliverable(session: AsyncSession, graph) -> None:
    await session.execute(
        update(Clinic)
        .where(Clinic.id == graph.clinic_id)
        .values(settings={"public_phone_e164": "+576015550101"})
    )
    doctor = await session.get_one(Doctor, graph.doctor_id)
    doctor.email = "sara.betancur@clinica.example"
    await session.flush()


async def _send(session: AsyncSession, graph, sender: FakeTextSender, now=None):
    return await video_links.send_due(
        session, clinic_id=graph.clinic_id, now=now or at(1, 10), sender=sender, base_url=_BASE
    )


async def test_each_side_is_mailed_its_own_link_once(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    await _deliverable(session, graph)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    video = await _video(session, graph, provider=_JITSI)
    sender = FakeTextSender()

    assert await _send(session, graph, sender) == video_links.Outcome(sent=2)
    assert await _send(session, graph, sender) == video_links.Outcome()

    mail = dict(sender.sent)
    patient, doctor = mail["ana.gomez@example.com"], mail["sara.betancur@clinica.example"]
    link = f"{_BASE}/telemedicine/join/{graph.clinic_id}/"
    assert link + video.patient_token in patient
    assert video.doctor_token not in patient
    assert "9:00 a.m." in patient and "+576015550101" in patient
    assert link + video.doctor_token in doctor
    assert "Ana" not in doctor  # the diary says whose it is; the mail does not
    # Our own link, never the room itself: only ours keeps the hours.
    assert "video.clinica.example" not in patient + doctor
    assert await _count(session, "disclose") == 2

    # Moved, the new date goes out with the same link.
    await booking.reschedule(
        session,
        clinic_id=graph.clinic_id,
        appointment_id=video.appointment_id,
        start=at(4, 15),
        end=at(4, 15, 20),
        now=at(1, 11),
        override_reason="A pedido del paciente",
    )
    assert (await _send(session, graph, sender, at(1, 12))).sent == 2
    again = dict(sender.sent)["ana.gomez@example.com"]
    assert link + video.patient_token in again
    assert "3:00 p.m." in again


async def test_a_mail_server_that_is_down_leaves_the_link_to_be_sent(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    await _deliverable(session, graph)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    await _video(session, graph, provider=_JITSI)
    sender = FakeTextSender(failing=True)
    assert await _send(session, graph, sender) == video_links.Outcome(failed=2)
    sender.failing = False
    assert await _send(session, graph, sender) == video_links.Outcome(sent=2)


@pytest.mark.parametrize("why", ["withdrawn", "whatsapp only", "no phone for the clinic"])
async def test_a_patient_who_may_not_be_mailed_is_not(
    session: AsyncSession, staff_context, why: str
) -> None:
    """The doctor's link still goes: it is the patient's consent that does not cover the mail."""
    graph = await create_graph(session)
    await _deliverable(session, graph)
    consent = await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    await _video(session, graph, provider=_JITSI)
    if why == "withdrawn":
        consent.revoked_at = at(1, 9)
    elif why == "whatsapp only":
        consent.channel = ConsentChannel.WHATSAPP
    else:
        await session.execute(
            update(Clinic).where(Clinic.id == graph.clinic_id).values(settings={})
        )
    await session.flush()
    sender = FakeTextSender()
    await _send(session, graph, sender)
    assert [to for to, _ in sender.sent] == ["sara.betancur@clinica.example"]


@pytest.mark.parametrize("why", ["cancelled", "closed", "placeholder", "over"])
async def test_a_link_that_opens_nothing_is_never_mailed(
    session: AsyncSession, staff_context, why: str
) -> None:
    graph = await create_graph(session)
    await _deliverable(session, graph)
    await grant(session, graph, ConsentPurpose.TELEMEDICINE)
    video = await _video(session, graph, provider=_PROVIDER if why == "placeholder" else _JITSI)
    if why == "cancelled":
        visit = await session.get_one(Appointment, video.appointment_id)
        visit.status = AppointmentStatus.CANCELLED
    elif why == "closed":
        await service.complete(session, clinic_id=graph.clinic_id, session_id=video.id)
    await session.flush()
    sender = FakeTextSender()
    await _send(session, graph, sender, at(5, 9) if why == "over" else None)
    assert sender.sent == []
