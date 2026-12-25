"""The reminder dispatcher: what is sent, to whom, once, and what is never sent."""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AuditContext
from src.channels.provider import FakeProvider, Outbound, OutboundKind
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.registry.models import Clinic
from src.scheduling.models import Appointment, Menu
from src.workers import reminder_dispatch as rd
from tests.integration.factories import PHONE, Graph, appointment, at, create_graph


@pytest.fixture(autouse=True)
def _audited(staff_context: AuditContext) -> AuditContext:
    """Reading a patient's phone needs a bound audit context (rule 8)."""
    return staff_context


class _FailingProvider(FakeProvider):
    def send(self, outbound: Outbound) -> str:
        raise RuntimeError("provider is down")


async def _due(session: AsyncSession, **graph_options: object) -> tuple[Graph, object, dt.datetime]:
    """A consenting patient whose appointment starts in ten hours: inside the 24h window."""
    graph = await create_graph(session, hours=True, **graph_options)  # type: ignore[arg-type]
    clinic = await session.get(Clinic, graph.clinic_id)
    assert clinic is not None
    clinic.settings = {"public_phone_e164": "+576015550100"}
    row = appointment(graph, at(3, 9, 0))
    row.first_message_sent_at = at(3, 9, 0) - dt.timedelta(days=5)
    session.add(row)
    await session.flush()
    return graph, row, at(3, 9, 0) - dt.timedelta(hours=10)


async def test_a_due_reminder_goes_out_as_the_approved_template_to_the_patients_number(
    session: AsyncSession,
) -> None:
    graph, row, now = await _due(session, consent=True)
    provider = FakeProvider()

    outcome = await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)

    assert (outcome.sent, outcome.failed, outcome.skipped) == (1, 0, 0)
    [sent] = provider.sent
    assert (sent.kind, sent.to, sent.template) == (
        OutboundKind.TEMPLATE,
        PHONE,
        rd.TEMPLATE_REMINDER,
    )
    name, clinic, _, time, _, specialty, doctor, site, address, phone, arrive = sent.params
    assert (name, clinic, specialty) == ("Ana", "Clínica Prueba", "Medicina General")
    assert doctor == "Sara Betancur de la Cruz" and (site, address) == ("Sede", "Calle 1 # 2-3")
    assert time == "9:00 a.m." and (phone, arrive) == ("+576015550100", "30")
    await session.refresh(row)
    assert row.reminder_24h_sent is True  # type: ignore[attr-defined]


async def test_a_reminder_is_never_sent_twice(session: AsyncSession) -> None:
    graph, _, now = await _due(session, consent=True)
    provider = FakeProvider()

    await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)
    second = await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)

    assert second.sent == 0 and len(provider.sent) == 1


async def test_a_patient_with_no_consent_is_not_messaged(session: AsyncSession) -> None:
    graph, row, now = await _due(session, consent=False)
    provider = FakeProvider()

    outcome = await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)

    assert provider.sent == [] and outcome.sent == 0
    await session.refresh(row)
    assert row.reminder_24h_sent is False  # type: ignore[attr-defined]


async def test_a_failed_send_leaves_the_reminder_due_for_the_next_sweep(
    session: AsyncSession,
) -> None:
    """The flag means "we sent this": setting it ahead of a failed send would lose the reminder."""
    graph, row, now = await _due(session, consent=True)

    failed = await rd.dispatch_due(
        session, clinic_id=graph.clinic_id, now=now, provider=_FailingProvider()
    )
    await session.refresh(row)
    assert (failed.sent, failed.failed) == (0, 1)
    assert row.reminder_24h_sent is False  # type: ignore[attr-defined]

    working = FakeProvider()
    retried = await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=working)
    assert retried.sent == 1 and len(working.sent) == 1


async def test_a_reminder_that_cannot_be_filled_is_skipped_not_sent_with_a_gap(
    session: AsyncSession,
) -> None:
    graph, row, now = await _due(session, consent=True, name="")
    provider = FakeProvider()

    outcome = await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)

    assert (outcome.sent, outcome.skipped) == (0, 1) and provider.sent == []
    await session.refresh(row)
    assert row.reminder_24h_sent is False  # type: ignore[attr-defined]


async def test_the_first_message_goes_out_once_and_opens_its_menu(session: AsyncSession) -> None:
    graph, row, _ = await _due(session, consent=True)
    row.first_message_sent_at = None  # type: ignore[attr-defined]
    await session.flush()
    now = at(1, 10, 0)
    provider = FakeProvider()

    for _ in range(2):
        await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)

    [sent] = provider.sent
    assert sent.template == rd.TEMPLATE_FIRST
    await session.refresh(row)
    assert (row.first_message_sent_at, row.last_menu, row.menu_misses) == (  # type: ignore[attr-defined]
        now,
        Menu.FIRST,
        0,
    )
    assert row.reminded_at == now, "the no-reply clock did not start"  # type: ignore[attr-defined]


@pytest.mark.parametrize(("limit", "sent"), [(1, 1), (2, 2), (None, 2), ("5", 2), (0, 2)])
async def test_first_messages_stop_at_the_clinics_daily_limit(
    session: AsyncSession, limit: object, sent: int
) -> None:
    """Meta counts the patients a number writes to first in 24 hours. What does not fit today
    stays due and goes out when the window has moved on."""
    graph, row, _ = await _due(session, consent=True)
    row.first_message_sent_at = None  # type: ignore[attr-defined]
    session.add(appointment(graph, at(4, 9, 0)))
    clinic = await session.get(Clinic, graph.clinic_id)
    assert clinic is not None
    if limit is not None:
        clinic.settings = {**clinic.settings, rd.DAILY_LIMIT_SETTING: limit}
    await session.flush()
    provider = FakeProvider()

    for minutes in (0, 5):
        await rd.dispatch_due(
            session, clinic_id=graph.clinic_id, now=at(1, 10, minutes), provider=provider
        )
    assert len(provider.sent) == sent

    await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=at(2, 10, 1), provider=provider)
    assert len([m for m in provider.sent if m.template == rd.TEMPLATE_FIRST]) == 2


async def test_the_worker_entry_point_scopes_audits_and_commits(session: AsyncSession) -> None:
    """`sweep_clinic` is what the scheduler calls: it must work from nothing but a clinic id."""
    graph, row, now = await _due(session, consent=True)
    await session.commit()
    provider = FakeProvider()

    outcome = await rd.sweep_clinic(clinic_id=graph.clinic_id, now=now, provider=provider)

    assert outcome.sent == 1 and len(provider.sent) == 1
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    flag = await session.scalar(
        select(Appointment.reminder_24h_sent).where(Appointment.id == row.id)  # type: ignore[attr-defined]
    )
    assert flag is True
