"""The reminder dispatcher: what is sent, to whom, once, and what is never sent."""

from __future__ import annotations

import datetime as dt

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AuditContext
from src.channels.provider import FakeProvider, Outbound, OutboundKind
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.scheduling.models import Appointment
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
    row = appointment(graph, at(3, 9, 0))
    session.add(row)
    await session.flush()
    return graph, row, at(3, 9, 0) - dt.timedelta(hours=10)


async def test_a_due_reminder_goes_out_as_the_minimal_template_to_the_patients_number(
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
        rd.TEMPLATE_MINIMAL,
    )
    clinic, date, time, arrive, note = sent.params
    assert clinic == "Clínica Prueba" and arrive == "30" and note.startswith("Si tiene exámenes")
    assert date and time.endswith(("a.m.", "p.m."))
    # the minimal reminder carries nothing that can reveal a condition
    assert not any(word in " ".join(sent.params) for word in ("Medicina", "Gómez"))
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


@pytest.mark.parametrize("setting", [None, "minimal", "everything", ""])
async def test_only_the_word_full_enables_the_detailed_reminder(
    session: AsyncSession, setting: str | None
) -> None:
    from sqlalchemy import text

    from src.conversation.templates import REMINDER_DETAIL_SETTING

    graph, _, now = await _due(session, consent=True)
    if setting is not None:
        await session.execute(
            text("UPDATE app.clinics SET settings = settings || CAST(:s AS jsonb) WHERE id = :id"),
            {"s": f'{{"{REMINDER_DETAIL_SETTING}": "{setting}"}}', "id": graph.clinic_id},
        )
    provider = FakeProvider()

    await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)

    assert provider.sent[0].template == rd.TEMPLATE_MINIMAL


async def test_the_detailed_reminder_is_sent_only_when_the_clinic_opts_in(
    session: AsyncSession,
) -> None:
    from sqlalchemy import text

    from src.conversation.templates import REMINDER_DETAIL_SETTING

    graph, _, now = await _due(session, consent=True)
    await session.execute(
        text("UPDATE app.clinics SET settings = settings || CAST(:s AS jsonb) WHERE id = :id"),
        {"s": f'{{"{REMINDER_DETAIL_SETTING}": "full"}}', "id": graph.clinic_id},
    )
    provider = FakeProvider()

    await rd.dispatch_due(session, clinic_id=graph.clinic_id, now=now, provider=provider)

    [sent] = provider.sent
    assert sent.template == rd.TEMPLATE_FULL
    name, clinic, specialty, doctor, *_ = sent.params
    assert name and clinic == "Clínica Prueba" and specialty and doctor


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
