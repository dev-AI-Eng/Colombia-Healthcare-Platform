"""The no-reply ladder, driven through time (M4 exit criterion).

"Fallback escalation fires correctly in a simulated non-response scenario." Each test
moves a clock forward through the steps -- reminder, N hours of silence, SMS or email,
N more hours, a staff case -- and asserts what happened at each step and what stopped it.
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AuditContext
from src.channels.provider import FakeProvider, FakeTextSender, OutboundKind
from src.conversation import templates as T
from src.core.timezones import BOGOTA
from src.identity.models import Consent, ConsentChannel, ConsentPurpose, EvidenceKind
from src.registry.models import Clinic, Patient
from src.scheduling import reminders
from src.scheduling.models import Appointment, AppointmentStatus, Escalation, EscalationReason
from src.workers import no_response as ladder
from tests.integration.factories import PHONE, Graph, appointment, at, create_graph

CLINIC_PHONE = "+576015550100"
CONTACT_PHONE = "+573104445566"
STEP = dt.timedelta(hours=ladder.DEFAULT_HOURS)


@pytest.fixture(autouse=True)
def _audited(staff_context: AuditContext) -> AuditContext:
    return staff_context


async def _consent(
    session: AsyncSession, graph: Graph, purpose: ConsentPurpose, channel: ConsentChannel
) -> None:
    session.add(
        Consent(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            purpose=purpose,
            channel=channel,
            granted_at=dt.datetime(2020, 1, 1, tzinfo=BOGOTA),
            evidence_kind=EvidenceKind.WRITTEN,
            policy_version="test-v1",
        )
    )
    await session.flush()


async def _reminded(
    session: AsyncSession, *, channels: tuple[ConsentChannel, ...] = (ConsentChannel.SMS,)
) -> tuple[Graph, Appointment, dt.datetime]:
    """An appointment whose WhatsApp reminder went out 30 hours before it, unanswered."""
    graph = await create_graph(session, consent=True)
    clinic = await session.get(Clinic, graph.clinic_id)
    assert clinic is not None
    clinic.settings = {"public_phone_e164": CLINIC_PHONE, ladder.SMS_SETTING: True}
    for channel in channels:
        await _consent(session, graph, ConsentPurpose.APPOINTMENT_MESSAGING, channel)
    row = appointment(graph, at(3, 15, 0))
    row.first_message_sent_at = at(3, 15, 0) - dt.timedelta(days=5)
    session.add(row)
    await session.flush()
    reminded = at(3, 15, 0) - dt.timedelta(hours=30)
    await reminders.mark_sent(
        session, clinic_id=graph.clinic_id, appointment_id=row.id, kind="48h", now=reminded
    )
    return graph, row, reminded


async def _cases(session: AsyncSession, appointment_id: uuid.UUID) -> int:
    return int(
        await session.scalar(
            select(func.count())
            .select_from(Escalation)
            .where(
                Escalation.appointment_id == appointment_id,
                Escalation.reason == EscalationReason.NO_RESPONSE,
            )
        )
        or 0
    )


async def test_silence_climbs_reminder_then_sms_then_a_staff_case(session: AsyncSession) -> None:
    graph, row, reminded = await _reminded(session)
    sms = FakeTextSender()
    senders = ladder.Senders(sms=sms)

    # One minute short of N hours: nothing yet.
    early = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP - dt.timedelta(minutes=1),
        senders=senders,
    )
    assert early == ladder.LadderOutcome()
    assert sms.sent == []

    # N hours of silence: the SMS, to the patient's number, minimal and approved.
    first = await ladder.climb(
        session, clinic_id=graph.clinic_id, now=reminded + STEP, senders=senders
    )
    assert (first.fallbacks, first.escalated) == (1, 0)
    [(to, text)] = sms.sent
    assert to == PHONE
    assert text.startswith("Clínica Prueba: Le recordamos que tiene una cita programada para el ")
    assert CLINIC_PHONE in text and "Gómez" not in text and "Medicina" not in text
    await session.refresh(row)
    assert row.fallback_sent_at == reminded + STEP

    # The same moment again: the SMS is not sent twice.
    again = await ladder.climb(
        session, clinic_id=graph.clinic_id, now=reminded + STEP, senders=senders
    )
    assert again == ladder.LadderOutcome() and len(sms.sent) == 1

    # N more hours: a staff case, once.
    second = await ladder.climb(
        session, clinic_id=graph.clinic_id, now=reminded + 2 * STEP, senders=senders
    )
    assert second.escalated == 1
    assert await _cases(session, row.id) == 1
    case = await session.scalar(select(Escalation).where(Escalation.appointment_id == row.id))
    assert case is not None and "respaldo" in case.detail_es

    later = await ladder.climb(
        session, clinic_id=graph.clinic_id, now=reminded + 3 * STEP, senders=senders
    )
    assert later == ladder.LadderOutcome()
    assert await _cases(session, row.id) == 1


async def test_a_reply_from_the_patient_stops_the_ladder(session: AsyncSession) -> None:
    graph, row, reminded = await _reminded(session)
    sms = FakeTextSender()
    await reminders.record_reply(
        session,
        clinic_id=graph.clinic_id,
        patient_id=graph.patient_id,
        now=reminded + dt.timedelta(hours=1),
    )

    for steps in (1, 2, 3):
        outcome = await ladder.climb(
            session,
            clinic_id=graph.clinic_id,
            now=reminded + steps * STEP,
            senders=ladder.Senders(sms=sms),
        )
        assert outcome == ladder.LadderOutcome()
    assert sms.sent == [] and await _cases(session, row.id) == 0


@pytest.mark.parametrize(
    "status",
    [AppointmentStatus.CONFIRMED, AppointmentStatus.CANCELLED, AppointmentStatus.RESCHEDULED],
)
async def test_an_answered_appointment_never_climbs(
    session: AsyncSession, status: AppointmentStatus
) -> None:
    graph, row, reminded = await _reminded(session)
    row.status = status
    await session.flush()
    sms = FakeTextSender()

    for steps in (1, 2):
        await ladder.climb(
            session,
            clinic_id=graph.clinic_id,
            now=reminded + steps * STEP,
            senders=ladder.Senders(sms=sms),
        )
    assert sms.sent == [] and await _cases(session, row.id) == 0


async def test_no_channel_to_fall_back_on_goes_straight_to_a_person(session: AsyncSession) -> None:
    """No consent to SMS or email: waiting N more hours for a message that cannot be sent
    would only shorten the time staff have to call."""
    graph, row, reminded = await _reminded(session, channels=())
    sms, mail = FakeTextSender(), FakeTextSender()

    outcome = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(sms=sms, email=mail),
    )
    assert (outcome.fallbacks, outcome.escalated) == (0, 1)
    assert sms.sent == [] and mail.sent == []
    case = await session.scalar(select(Escalation).where(Escalation.appointment_id == row.id))
    assert case is not None and "respaldo" not in case.detail_es


async def test_sms_and_email_both_go_out_when_the_clinic_uses_sms(session: AsyncSession) -> None:
    graph, _, reminded = await _reminded(
        session, channels=(ConsentChannel.SMS, ConsentChannel.EMAIL)
    )
    sms, mail = FakeTextSender(), FakeTextSender()

    outcome = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(sms=sms, email=mail),
    )

    assert outcome.fallbacks == 1 and len(sms.sent) == 1
    [(to, text)] = mail.sent
    assert to == "ana.gomez@example.com" and text.startswith("Señor(a) Ana,\n\n")


@pytest.mark.parametrize("setting", [None, False, "true", 1])
async def test_sms_is_off_unless_the_clinic_switches_it_on(
    session: AsyncSession, setting: object
) -> None:
    graph, _, reminded = await _reminded(
        session, channels=(ConsentChannel.SMS, ConsentChannel.EMAIL)
    )
    clinic = await session.get(Clinic, graph.clinic_id)
    assert clinic is not None
    clinic.settings = {"public_phone_e164": CLINIC_PHONE} | (
        {} if setting is None else {ladder.SMS_SETTING: setting}
    )
    await session.flush()
    sms, mail = FakeTextSender(), FakeTextSender()

    await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(sms=sms, email=mail),
    )

    assert sms.sent == [] and len(mail.sent) == 1


async def test_one_channel_failing_does_not_repeat_the_other(session: AsyncSession) -> None:
    graph, _, reminded = await _reminded(
        session, channels=(ConsentChannel.SMS, ConsentChannel.EMAIL)
    )
    mail = FakeTextSender()
    senders = ladder.Senders(sms=FakeTextSender(failing=True), email=mail)

    for _ in range(2):
        await ladder.climb(session, clinic_id=graph.clinic_id, now=reminded + STEP, senders=senders)

    assert len(mail.sent) == 1


async def _first_message(
    session: AsyncSession, *, hours_ahead: int, channels: tuple[ConsentChannel, ...]
) -> tuple[Graph, Appointment, dt.datetime]:
    graph, row, _ = await _reminded(session, channels=channels)
    row.reminder_48h_sent = False
    sent = at(3, 15, 0) - dt.timedelta(hours=hours_ahead)
    await reminders.mark_sent(
        session, clinic_id=graph.clinic_id, appointment_id=row.id, kind="first", now=sent
    )
    return graph, row, sent


@pytest.mark.parametrize(("hours_ahead", "cases"), [(47, 1), (200, 0)])
async def test_silence_after_the_first_message_calls_staff_only_when_no_reminder_follows(
    session: AsyncSession, hours_ahead: int, cases: int
) -> None:
    graph, row, sent = await _first_message(
        session, hours_ahead=hours_ahead, channels=(ConsentChannel.EMAIL,)
    )
    mail = FakeTextSender()

    for steps in (1, 2, 3):
        await ladder.climb(
            session,
            clinic_id=graph.clinic_id,
            now=sent + steps * STEP,
            senders=ladder.Senders(email=mail),
        )

    assert len(mail.sent) == 1
    assert await _cases(session, row.id) == cases


async def test_a_reminder_starts_the_ladder_again_after_an_unanswered_first_message(
    session: AsyncSession,
) -> None:
    graph, row, sent = await _first_message(
        session, hours_ahead=200, channels=(ConsentChannel.EMAIL,)
    )
    mail = FakeTextSender()
    senders = ladder.Senders(email=mail)
    await ladder.climb(session, clinic_id=graph.clinic_id, now=sent + STEP, senders=senders)
    reminded = at(3, 15, 0) - dt.timedelta(hours=48)
    await reminders.mark_sent(
        session, clinic_id=graph.clinic_id, appointment_id=row.id, kind="48h", now=reminded
    )

    at_once = await ladder.climb(session, clinic_id=graph.clinic_id, now=reminded, senders=senders)
    assert at_once == ladder.LadderOutcome(), "a case was opened as the reminder went out"
    await ladder.climb(session, clinic_id=graph.clinic_id, now=reminded + STEP, senders=senders)
    await ladder.climb(session, clinic_id=graph.clinic_id, now=reminded + 2 * STEP, senders=senders)

    assert len(mail.sent) == 2
    assert await _cases(session, row.id) == 1


async def test_a_first_message_with_no_other_channel_waits_for_the_reminder(
    session: AsyncSession,
) -> None:
    graph, row, sent = await _first_message(session, hours_ahead=200, channels=())

    outcome = await ladder.climb(
        session, clinic_id=graph.clinic_id, now=sent + STEP, senders=ladder.Senders()
    )

    assert outcome == ladder.LadderOutcome()
    assert await _cases(session, row.id) == 0
    assert row.reminded_at is None, "the row would be read again at every sweep"


async def test_a_list_nobody_chose_from_goes_back_and_staff_are_told(
    session: AsyncSession,
) -> None:
    from sqlalchemy.dialects.postgresql import Range

    from src.scheduling.models import Menu

    graph, row, _ = await _reminded(session)
    offered = at(1, 9, 0)
    row.last_menu, row.menu_sent_at, row.menu_misses = Menu.OFFER, offered, 0
    held = appointment(graph, at(4, 9, 0), status=AppointmentStatus.HOLD)
    held.expires_at = offered + dt.timedelta(minutes=15)
    held.rescheduled_from_appointment_id = row.id
    session.add(held)
    await session.flush()
    before: Range[dt.datetime] = row.during

    async def close(now: dt.datetime) -> int:
        return await ladder.close_unanswered_lists(session, clinic_id=graph.clinic_id, now=now)

    assert await close(offered + STEP - dt.timedelta(minutes=1)) == 0
    assert await close(offered + STEP) == 1
    assert await close(offered + 2 * STEP) == 0, "a second case for the same list"

    holds = await session.scalar(
        select(func.count())
        .select_from(Appointment)
        .where(Appointment.status == AppointmentStatus.HOLD)
    )
    assert holds == 0
    await session.refresh(row)
    assert (row.status, row.during) == (AppointmentStatus.SCHEDULED, before)
    case = await session.scalar(select(Escalation).where(Escalation.appointment_id == row.id))
    assert case is not None and case.reason is EscalationReason.NO_VALID_ANSWER


async def test_email_is_used_when_there_is_no_sms_sender(session: AsyncSession) -> None:
    graph, _, reminded = await _reminded(
        session, channels=(ConsentChannel.SMS, ConsentChannel.EMAIL)
    )
    mail = FakeTextSender()

    outcome = await ladder.climb(
        session, clinic_id=graph.clinic_id, now=reminded + STEP, senders=ladder.Senders(email=mail)
    )
    assert outcome.fallbacks == 1
    assert [to for to, _ in mail.sent] == ["ana.gomez@example.com"]


async def test_a_consent_on_one_channel_is_not_a_consent_on_another(session: AsyncSession) -> None:
    """ADR-19: the patient agreed to email, so no SMS goes out even with a sender for it."""
    graph, _, reminded = await _reminded(session, channels=(ConsentChannel.EMAIL,))
    sms, mail = FakeTextSender(), FakeTextSender()

    await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(sms=sms, email=mail),
    )
    assert sms.sent == [] and len(mail.sent) == 1


async def test_a_provider_failure_leaves_the_step_for_the_next_sweep(session: AsyncSession) -> None:
    graph, row, reminded = await _reminded(session)

    down = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(sms=FakeTextSender(failing=True)),
    )
    assert (down.failed, down.fallbacks, down.escalated) == (1, 0, 0)
    await session.refresh(row)
    assert row.fallback_sent_at is None

    sms = FakeTextSender()
    up = await ladder.climb(
        session, clinic_id=graph.clinic_id, now=reminded + STEP, senders=ladder.Senders(sms=sms)
    )
    assert up.fallbacks == 1 and len(sms.sent) == 1


async def test_the_ladder_stops_at_the_appointment(session: AsyncSession) -> None:
    """A case raised after the visit helps nobody."""
    graph, row, _ = await _reminded(session)
    start = row.during.lower
    assert start is not None

    outcome = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=start + dt.timedelta(minutes=1),
        senders=ladder.Senders(),
    )
    assert outcome == ladder.LadderOutcome()


async def test_the_emergency_contact_is_told_only_to_call_the_clinic(session: AsyncSession) -> None:
    """Rev3: a "please contact the clinic" notice with no appointment or health details,
    sent only where the patient's recorded authorization covers this use."""
    graph, _, reminded = await _reminded(session, channels=())
    await _consent(session, graph, ConsentPurpose.EMERGENCY_CONTACT, ConsentChannel.WHATSAPP)
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.secondary_contact_phone = CONTACT_PHONE
    await session.flush()
    whatsapp = FakeProvider()

    outcome = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(whatsapp=whatsapp),
    )
    assert (outcome.escalated, outcome.notices) == (1, 1)
    [notice] = whatsapp.sent
    assert (notice.kind, notice.to, notice.template) == (
        OutboundKind.TEMPLATE,
        CONTACT_PHONE,
        ladder.TEMPLATE_EMERGENCY_NOTICE,
    )
    assert notice.params == ("Clínica Prueba", CLINIC_PHONE)
    assert T.meta_body(T.EMERGENCY_CONTACT_NOTICE).count("{{") == 2


async def test_no_authorization_no_notice(session: AsyncSession) -> None:
    graph, _, reminded = await _reminded(session, channels=())
    patient = await session.get(Patient, graph.patient_id)
    assert patient is not None
    patient.secondary_contact_phone = CONTACT_PHONE
    await session.flush()
    whatsapp = FakeProvider()

    outcome = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(whatsapp=whatsapp),
    )
    assert (outcome.escalated, outcome.notices) == (1, 0)
    assert whatsapp.sent == []


async def test_the_clinic_sets_n(session: AsyncSession) -> None:
    graph, _, reminded = await _reminded(session)
    clinic = await session.get(Clinic, graph.clinic_id)
    assert clinic is not None
    clinic.settings = {**clinic.settings, ladder.NO_RESPONSE_SETTING: 2}
    await session.flush()
    sms = FakeTextSender()

    outcome = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + dt.timedelta(hours=2),
        senders=ladder.Senders(sms=sms),
    )
    assert outcome.fallbacks == 1


@pytest.mark.parametrize(
    ("value", "hours"),
    [(None, 6), (1, 1), (24, 24), (0, 6), (25, 6), ("4", 6), (True, 6), (2.5, 6)],
)
def test_n_outside_its_range_is_the_default(value: object, hours: int) -> None:
    assert ladder.step_hours({ladder.NO_RESPONSE_SETTING: value}) == dt.timedelta(hours=hours)


async def test_a_message_through_the_pipeline_counts_as_a_reply(
    session: AsyncSession,
) -> None:
    """The runner stamps the reply, so a patient who wrote on WhatsApp gets no SMS."""
    from src.conversation import runner
    from src.core.config import get_settings
    from src.core.crypto import blind_index
    from src.identity.models import BindingRelationship, PhoneBinding

    graph, row, reminded = await _reminded(session)
    session.add(
        PhoneBinding(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            phone_e164_bidx=blind_index(PHONE),
            relationship_kind=BindingRelationship.SELF,
        )
    )
    await session.flush()

    await runner.run(
        session,
        get_settings(),
        clinic_id=graph.clinic_id,
        sender_bidx=blind_index(PHONE),
        text="hola",
        now=reminded + dt.timedelta(hours=1),
        channel="whatsapp",
    )
    await session.refresh(row)
    assert row.patient_replied_at == reminded + dt.timedelta(hours=1)
    outcome = await ladder.climb(
        session,
        clinic_id=graph.clinic_id,
        now=reminded + STEP,
        senders=ladder.Senders(sms=FakeTextSender()),
    )
    assert outcome == ladder.LadderOutcome()
