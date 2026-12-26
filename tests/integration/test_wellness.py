"""M7 wellness check-ins, against a real PostgreSQL.

These prove the milestone's definition of done and must fail if a guarantee is
removed:

* **No generated free text can be sent in the wellness flow.** The dispatcher
  sends only the approved check-in template, and a reply is answered only with
  the approved acknowledgment template -- the provider never receives a free-text
  outbound in either direction (the end-to-end webhook half of this is
  `test_whatsapp_webhook.py::test_a_wellness_reply_is_queued_and_only_acknowledged`).
* **Every reply reaches the staff queue; none is answered beyond the fixed
  acknowledgment.** The first reply raises a `wellness_reply` escalation, the
  ones after it join it, late ones included, and it is acknowledged once. Only
  what answers or names an appointment goes to the conversation.

Plus the consent gate (a check-in is not sent without live wellness consent) and
the frequency cap that guards against Meta's marketing classification.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.channels.provider import FakeProvider, OutboundKind
from src.conversation.classify import answers_appointment, classify_intent, names_appointment
from src.conversation.state import Intent
from src.core.crypto import blind_index
from src.core.timezones import BOGOTA
from src.identity.models import (
    BindingRelationship,
    Consent,
    ConsentChannel,
    ConsentPurpose,
    EvidenceKind,
    PhoneBinding,
)
from src.scheduling.models import Escalation, EscalationReason, EscalationStatus
from src.wellness import dispatch, inbound, service, templates
from src.wellness.models import WellnessCheckin, WellnessStatus
from tests.integration.factories import PHONE, appointment, at, create_graph, scope_client

CLINIC_NAME = "Clínica Prueba"


def _wellness_consent(graph) -> Consent:
    return Consent(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        purpose=ConsentPurpose.WELLNESS_CHECKINS,
        channel=ConsentChannel.WHATSAPP,
        granted_at=at(1, 8),
        evidence_kind=EvidenceKind.IMPORTED_DECLARATION,
        policy_version="test-v1",
    )


def _self_binding(graph) -> PhoneBinding:
    return PhoneBinding(
        clinic_id=graph.clinic_id,
        phone_e164_bidx=blind_index(PHONE),
        patient_id=graph.patient_id,
        relationship_kind=BindingRelationship.SELF,
    )


async def _sent_checkin(session: AsyncSession, graph, *, sent_at) -> WellnessCheckin:
    checkin = WellnessCheckin(
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        scheduled_for=sent_at,
        sent_at=sent_at,
        status=WellnessStatus.SENT,
    )
    session.add(checkin)
    await session.flush()
    return checkin


async def test_dispatch_sends_only_the_approved_template(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    session.add(_wellness_consent(graph))
    await session.flush()
    checkin = await service.schedule_checkin(
        session, clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(1, 9)
    )

    provider = FakeProvider()
    outcome = await dispatch.dispatch_due(
        session, clinic_id=graph.clinic_id, now=at(2, 9), provider=provider, clinic_name=CLINIC_NAME
    )

    assert outcome.sent == 1
    assert len(provider.sent) == 1
    sent = provider.sent[0]
    assert sent.kind == OutboundKind.TEMPLATE
    assert sent.template == templates.CHECKIN_TEMPLATE
    assert sent.params == (CLINIC_NAME,)
    assert sent.body is None  # never free text
    await session.refresh(checkin)
    assert checkin.status == WellnessStatus.SENT


async def test_dispatch_skips_a_patient_without_wellness_consent(
    session: AsyncSession, staff_context
) -> None:
    # Consent to appointment messages is not consent to wellness check-ins.
    graph = await create_graph(session, consent=True)
    with pytest.raises(service.ConsentMissing):
        await service.schedule_checkin(
            session, clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(1, 9)
        )
    # One already on the calendar when the patient withdrew is not sent either.
    session.add(
        WellnessCheckin(
            clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(1, 9)
        )
    )
    await session.flush()

    provider = FakeProvider()
    outcome = await dispatch.dispatch_due(
        session, clinic_id=graph.clinic_id, now=at(2, 9), provider=provider, clinic_name=CLINIC_NAME
    )
    assert outcome.sent == 0
    assert provider.sent == []


async def test_a_reply_is_queued_and_only_acknowledged(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    session.add_all([_wellness_consent(graph), _self_binding(graph)])
    checkin = await _sent_checkin(session, graph, sent_at=at(1, 9))

    hit = await inbound.intercept(
        session,
        clinic_id=graph.clinic_id,
        sender_bidx=blind_index(PHONE),
        text="Me he sentido bien, gracias",
        reading=_reading("Me he sentido bien, gracias"),
        now=at(1, 12),
    )
    assert hit is not None
    assert hit.acknowledge
    assert hit.ack_template == templates.ACK_TEMPLATE
    assert hit.ack_params == (CLINIC_NAME,)

    cases = (
        await session.scalars(
            select(Escalation).where(Escalation.reason == EscalationReason.WELLNESS_REPLY)
        )
    ).all()
    assert len(cases) == 1
    assert cases[0].status == EscalationStatus.OPEN
    assert cases[0].patient_reply == "Me he sentido bien, gracias"
    # Encrypted in its column, and nowhere else in the row.
    assert "sentido" not in str(cases[0].context)
    stored = await session.scalar(text("SELECT CAST(e AS text) FROM app.escalations e"))
    assert stored is not None
    assert "sentido" not in stored
    assert b"sentido".hex() not in stored

    await session.refresh(checkin)
    assert checkin.status == WellnessStatus.REPLIED


def _reading(text: str) -> inbound.Reading:
    """As the webhook fills it."""
    return inbound.Reading(
        answers_appointment=answers_appointment(text),
        names_appointment=names_appointment(text),
        opts_out=classify_intent(text) is Intent.OPT_OUT,
    )


async def _write(session: AsyncSession, graph, text: str, now: datetime):
    return await inbound.intercept(
        session,
        clinic_id=graph.clinic_id,
        sender_bidx=blind_index(PHONE),
        text=text,
        reading=_reading(text),
        now=now,
    )


async def test_every_reply_joins_one_case_and_only_the_first_is_acknowledged(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    session.add_all([_wellness_consent(graph), _self_binding(graph)])
    await _sent_checkin(session, graph, sent_at=at(1, 9))

    first = await _write(session, graph, "Hola", at(1, 12))
    second = await _write(session, graph, "La verdad no muy bien", at(1, 13))
    third = await _write(session, graph, "", at(1, 14))  # a voice note nobody could read
    assert first and second and third
    assert [hit.acknowledge for hit in (first, second, third)] == [True, False, False]
    case = await session.get_one(Escalation, first.escalation_id)
    assert {second.escalation_id, third.escalation_id} == {case.id}
    assert case.patient_reply == f"Hola\n\nLa verdad no muy bien\n\n{inbound.UNREADABLE}"

    # Once staff close it, what the patient writes next is a new case.
    case.status, case.resolved_at = EscalationStatus.RESOLVED, at(1, 15)
    await session.flush()
    later = await _write(session, graph, "Gracias por llamar", at(1, 16))
    assert later and later.escalation_id != case.id
    assert later.acknowledge


@pytest.mark.parametrize(
    ("text", "hours", "reaches_staff"),
    [
        ("si", 2, True),  # the check-in is the last thing we sent, whatever the word
        ("Quiero cancelar mi cita", 23, True),
        ("Me he sentido mejor", 26, True),
        ("Perfecto", 50, True),  # not a confirmation: nobody asked
        ("No", 50, True),
        ("Me siento mal", 6 * 24, True),
        ("Quiero cancelar mi cita", 26, False),
        ("1", 26, False),
        ("Me siento mal", 8 * 24, False),
    ],
)
async def test_a_late_reply_still_reaches_staff(
    session: AsyncSession, staff_context, text: str, hours: int, reaches_staff: bool
) -> None:
    graph = await create_graph(session)
    session.add_all([_wellness_consent(graph), _self_binding(graph)])
    await _sent_checkin(session, graph, sent_at=at(1, 9))
    hit = await _write(session, graph, text, at(1, 9) + timedelta(hours=hours))
    assert (hit is not None) is reaches_staff


@pytest.mark.parametrize(
    ("text", "hours", "reaches_staff"),
    [
        ("1", 5, False),
        ("si", 5, False),
        ("No", 5, False),
        ("Me he sentido bien", 5, True),
        ("No quiero más mensajes", 5, True),
        ("cualquier cosa", 40, False),  # the reminder's own answer to correct
    ],
)
async def test_an_appointment_message_sent_since_gets_its_answer(
    session: AsyncSession, staff_context, text: str, hours: int, reaches_staff: bool
) -> None:
    graph = await create_graph(session)
    session.add_all([_wellness_consent(graph), _self_binding(graph)])
    await _sent_checkin(session, graph, sent_at=at(1, 9))
    visit = appointment(graph, at(6, 9))
    visit.reminded_at = at(1, 11)
    session.add(visit)
    await session.flush()
    hit = await _write(session, graph, text, at(1, 9) + timedelta(hours=hours))
    assert (hit is not None) is reaches_staff


async def test_asking_for_no_more_messages_is_honoured_and_not_acknowledged(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session, consent=True)
    session.add_all([_wellness_consent(graph), _self_binding(graph)])
    await _sent_checkin(session, graph, sent_at=at(1, 9))
    waiting = await service.schedule_checkin(
        session, clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(20, 9)
    )

    hit = await _write(session, graph, "No quiero más mensajes", at(1, 10))

    assert hit is not None and not hit.acknowledge
    case = await session.get_one(Escalation, hit.escalation_id)
    assert "no recibir más mensajes" in case.detail_es
    live = await session.scalars(select(Consent.purpose).where(Consent.revoked_at.is_(None)))
    assert live.all() == []
    assert waiting.status == WellnessStatus.CANCELLED


async def test_a_number_no_longer_the_patients_does_not_answer_for_them(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    binding = _self_binding(graph)
    binding.revoked_at = at(1, 8)
    session.add_all([_wellness_consent(graph), binding])
    await _sent_checkin(session, graph, sent_at=at(1, 9))
    assert await _write(session, graph, "Hola", at(1, 10)) is None


async def test_the_frequency_cap_refuses_a_second_check_in_too_soon(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    session.add(_wellness_consent(graph))
    await session.flush()
    await service.schedule_checkin(
        session, clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(10, 9)
    )
    with pytest.raises(service.TooSoon):
        await service.schedule_checkin(
            session, clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(12, 9)
        )
    # Far enough apart is allowed.
    ok = await service.schedule_checkin(
        session, clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(20, 9)
    )
    assert ok.status == WellnessStatus.SCHEDULED


async def test_a_check_in_needs_a_known_patient_and_a_time_to_come(
    session: AsyncSession, client
) -> None:
    graph = await create_graph(session)
    session.add(_wellness_consent(graph))
    await session.commit()
    scope_client(client, graph)

    def ask(patient_id: object, when: datetime) -> int:
        body = {"patient_id": str(patient_id), "scheduled_for": when.isoformat()}
        return client.post("/wellness/checkins", json=body).status_code

    assert ask(uuid.uuid4(), at(15, 9)) == 404
    assert ask(graph.patient_id, datetime.now(tz=BOGOTA) - timedelta(days=1)) == 409
    assert client.get("/wellness/checkins").json() == []


async def test_schedule_list_and_cancel_over_http(session: AsyncSession, client) -> None:
    graph = await create_graph(session)
    session.add(_wellness_consent(graph))
    await session.commit()
    scope_client(client, graph)

    created = client.post(
        "/wellness/checkins",
        json={"patient_id": str(graph.patient_id), "scheduled_for": at(15, 9).isoformat()},
    )
    assert created.status_code == 201, created.text
    checkin_id = created.json()["id"]
    assert created.json()["status"] == "scheduled"

    listed = client.get("/wellness/checkins")
    assert listed.status_code == 200
    assert [c["id"] for c in listed.json()] == [checkin_id]

    # The frequency cap surfaces as a 409.
    too_soon = client.post(
        "/wellness/checkins",
        json={"patient_id": str(graph.patient_id), "scheduled_for": at(17, 9).isoformat()},
    )
    assert too_soon.status_code == 409

    cancelled = client.post(f"/wellness/checkins/{checkin_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"


async def test_cancelling_a_sent_check_in_is_refused(session: AsyncSession, staff_context) -> None:
    graph = await create_graph(session)
    checkin = await _sent_checkin(session, graph, sent_at=at(1, 9))
    with pytest.raises(service.WellnessError):
        await service.cancel_checkin(session, clinic_id=graph.clinic_id, checkin_id=checkin.id)


async def test_an_unknown_check_in_cancel_is_not_found(
    session: AsyncSession, staff_context
) -> None:
    graph = await create_graph(session)
    with pytest.raises(service.NotFound):
        await service.cancel_checkin(session, clinic_id=graph.clinic_id, checkin_id=uuid.uuid4())
