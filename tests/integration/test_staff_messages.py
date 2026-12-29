"""Sending an appointment's message by hand (the client's points 24 and 25).

What staff see is what would go, and it goes only when nothing refuses it: a live consent, a
phone, no conversation already open, the sending hours, and the gate. Only the provider is a
fake (§6).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.channels.provider import FakeProvider, OutboundKind
from src.identity.models import Consent
from src.registry.models import Clinic
from src.scheduling import reminders
from src.scheduling.models import Appointment
from src.workers import reminder_dispatch as rd
from tests.integration.factories import PHONE, Graph, appointment, at, commit, create_graph, sign_in


@pytest.fixture(autouse=True)
def _daytime(monkeypatch: pytest.MonkeyPatch) -> None:
    """The route reads the real clock; the suite must not depend on the hour it runs at."""
    monkeypatch.setattr(reminders, "within_sending_hours", lambda _now: True)


@pytest.fixture
def provider(client: TestClient) -> Iterator[FakeProvider]:
    fake = FakeProvider()
    client.app.state.whatsapp_provider = fake  # type: ignore[attr-defined]
    yield fake
    del client.app.state.whatsapp_provider  # type: ignore[attr-defined]


async def _booked(
    session: AsyncSession, client: TestClient, *, consent: bool = True
) -> tuple[TestClient, Graph, Appointment]:
    graph = await create_graph(session, hours=True, consent=consent)
    clinic = await session.get(Clinic, graph.clinic_id)
    assert clinic is not None
    clinic.settings = {"public_phone_e164": "+576015550100"}
    row = appointment(graph, at(3, 9, 0))
    session.add(row)
    await commit(session, graph)
    return sign_in(client, graph.staff), graph, row


def _url(row: Appointment) -> str:
    return f"/review/appointments/{row.id}/message"


async def test_staff_see_the_message_then_send_it_once_and_it_is_audited(
    session: AsyncSession, client: TestClient, provider: FakeProvider
) -> None:
    client, graph, row = await _booked(session, client)

    preview = client.get(_url(row)).json()
    assert preview["refusals"] == [] and preview["kind"] == "first"
    assert "Ana" in preview["text"] and provider.sent == []

    sent = client.post(_url(row))
    assert sent.status_code == 200, sent.text
    [out] = provider.sent
    assert (out.kind, out.to, out.template) == (OutboundKind.TEMPLATE, PHONE, rd.TEMPLATE_FIRST)
    assert sent.json()["text"] == preview["text"]

    await commit(session, graph)
    entry = await session.scalar(
        select(AccessLogEntry).where(AccessLogEntry.resource == "appointment_messages")
    )
    assert entry is not None and entry.patient_id == graph.patient_id

    # Sent, it awaits the patient's answer: a second press is refused, and nothing goes.
    again = client.post(_url(row))
    assert again.status_code == 409 and "conversación activa" in again.json()["detail"]
    assert len(provider.sent) == 1


async def test_no_consent_no_message(
    session: AsyncSession, client: TestClient, provider: FakeProvider
) -> None:
    client, _, row = await _booked(session, client, consent=False)

    assert any("autorización vigente" in r for r in client.get(_url(row)).json()["refusals"])
    assert client.post(_url(row)).status_code == 409
    assert provider.sent == []


async def test_a_consent_withdrawn_after_the_preview_stops_the_send(
    session: AsyncSession, client: TestClient, provider: FakeProvider
) -> None:
    client, graph, row = await _booked(session, client)
    assert client.get(_url(row)).json()["refusals"] == []

    for consent in await session.scalars(
        select(Consent).where(Consent.patient_id == graph.patient_id)
    ):
        consent.revoked_at = dt.datetime.now(tz=dt.UTC)
    await commit(session, graph)

    assert client.post(_url(row)).status_code == 409
    assert provider.sent == []


async def test_a_patient_who_wrote_today_is_not_written_to_again(
    session: AsyncSession, client: TestClient, provider: FakeProvider
) -> None:
    client, graph, row = await _booked(session, client)
    row.patient_replied_at = dt.datetime.now(tz=dt.UTC) - dt.timedelta(hours=2)
    await commit(session, graph)

    assert client.post(_url(row)).status_code == 409
    assert provider.sent == []


async def test_nothing_goes_at_night(
    session: AsyncSession,
    client: TestClient,
    provider: FakeProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _, row = await _booked(session, client)
    monkeypatch.setattr(reminders, "within_sending_hours", lambda _now: False)

    assert any("7:00" in r for r in client.get(_url(row)).json()["refusals"])
    assert client.post(_url(row)).status_code == 409 and provider.sent == []


async def test_a_clinic_without_whatsapp_is_told_so(
    session: AsyncSession, client: TestClient
) -> None:
    client, _, row = await _booked(session, client)
    assert any("WhatsApp conectado" in r for r in client.get(_url(row)).json()["refusals"])
    assert client.post(_url(row)).status_code == 409


async def test_a_missing_fact_is_named_in_spanish_and_nothing_goes(
    session: AsyncSession, client: TestClient, provider: FakeProvider
) -> None:
    client, graph, row = await _booked(session, client)
    clinic = await session.get(Clinic, graph.clinic_id)
    assert clinic is not None
    clinic.settings = {}
    await commit(session, graph)

    refusals = client.get(_url(row)).json()["refusals"]
    assert (
        "Falta el teléfono de la clínica (Configuración) para escribir el mensaje." in refusals[0]
    )
    assert "template" not in " ".join(refusals)
    assert client.post(_url(row)).status_code == 409 and provider.sent == []


async def test_another_clinics_appointment_is_not_found(
    session: AsyncSession, client: TestClient, provider: FakeProvider
) -> None:
    client, _, _ = await _booked(session, client)
    other = await create_graph(session, name="Clínica Vecina", hours=True, consent=True)
    theirs = appointment(other, at(3, 10, 0))
    session.add(theirs)
    await session.commit()

    assert client.get(_url(theirs)).status_code == 404
    assert client.post(_url(theirs)).status_code == 404 and provider.sent == []
