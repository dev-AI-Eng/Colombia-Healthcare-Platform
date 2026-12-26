"""The WhatsApp webhook, end to end through the real route and the real graph.

Only the provider is a fake (§6: tests never call a live one). What is asserted is the
M4 exit criteria that a webhook can prove: a message on this channel reaches the same
pipeline as the simulator, a redelivered message is handled once, an unsigned request
changes nothing, and what is sent back is checked against the 24-hour window.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.context import AccessAction
from src.audit.models import AccessLogEntry
from src.channels.provider import FakeProvider, OutboundKind
from src.conversation.spoken import to_spoken
from src.conversation.voice import Transcript
from src.core.config import get_settings
from src.core.crypto import blind_index
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.identity.models import BindingRelationship, Consent, ConsentPurpose, PhoneBinding
from src.registry.models import Clinic
from src.scheduling.models import (
    Appointment,
    AppointmentEvent,
    AppointmentStatus,
    Escalation,
    EscalationReason,
)
from src.wellness.models import WellnessCheckin, WellnessStatus
from src.wellness.templates import ACK_TEMPLATE
from tests.integration.factories import PHONE, Graph, appointment, at, create_graph, grant

SECRET = "test-app-secret"
VERIFY = "test-verify-token"
NUMBER_ID = "109876543210"
URL = "/webhooks/whatsapp"


@pytest.fixture
async def wired(
    session: AsyncSession, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[TestClient, Graph, FakeProvider]]:
    monkeypatch.setenv("WHATSAPP_APP_SECRET", SECRET)
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", VERIFY)
    get_settings.cache_clear()
    graph = await create_graph(session, consent=True, hours=True)
    await session.execute(
        update(Clinic)
        .where(Clinic.id == graph.clinic_id)
        .values(
            settings={"whatsapp_phone_number_id": NUMBER_ID, "public_phone_e164": "+576015550101"}
        )
    )
    session.add(
        PhoneBinding(
            clinic_id=graph.clinic_id,
            phone_e164_bidx=blind_index(PHONE),
            patient_id=graph.patient_id,
            relationship_kind=BindingRelationship.SELF,
        )
    )
    await session.commit()
    provider = FakeProvider()
    client.app.state.whatsapp_provider = provider
    yield client, graph, provider
    get_settings.cache_clear()


async def _add(session: AsyncSession, graph: Graph, row: Appointment) -> None:
    """Insert under the clinic's scope, as the application does."""
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    session.add(row)
    await session.commit()


def _message(message_id: str, body: dict[str, Any], *, age: dt.timedelta = dt.timedelta(0)) -> dict:
    stamp = int((dt.datetime.now(tz=dt.UTC) - age).timestamp())
    return {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "metadata": {"phone_number_id": NUMBER_ID},
                            "messages": [
                                {
                                    "id": message_id,
                                    "from": PHONE.lstrip("+"),
                                    "timestamp": str(stamp),
                                    **body,
                                }
                            ],
                        }
                    }
                ]
            }
        ]
    }


def _text(message_id: str, text: str, **kw: Any) -> dict:
    return _message(message_id, {"type": "text", "text": {"body": text}}, **kw)


def _post(client: TestClient, payload: dict, *, secret: str | None = SECRET):  # type: ignore[no-untyped-def]
    body = json.dumps(payload).encode()
    headers = {"content-type": "application/json"}
    if secret is not None:
        digest = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        headers["x-hub-signature-256"] = f"sha256={digest}"
    return client.post(URL, content=body, headers=headers)


async def _status_and_events(
    session: AsyncSession, graph: Graph, appointment_id: Any
) -> tuple[AppointmentStatus, list[tuple[str, str, str | None]]]:
    await session.rollback()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    state = await session.scalar(select(Appointment.status).where(Appointment.id == appointment_id))
    events = (
        await session.execute(select(AppointmentEvent).order_by(AppointmentEvent.id))
    ).scalars()
    assert state is not None
    return state, [(e.kind.value, e.actor, e.channel) for e in events]


# ------------------------------------------------------------------ verification


def test_meta_verification_echoes_the_challenge_only_for_the_right_token(
    wired: tuple[TestClient, Graph, FakeProvider],
) -> None:
    client, _, _ = wired
    ok = client.get(
        URL, params={"hub.mode": "subscribe", "hub.verify_token": VERIFY, "hub.challenge": "abc123"}
    )
    bad = client.get(
        URL, params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "x"}
    )
    wrong_mode = client.get(
        URL, params={"hub.mode": "other", "hub.verify_token": VERIFY, "hub.challenge": "x"}
    )

    assert (ok.status_code, ok.text) == (200, "abc123")
    assert bad.status_code == 403 and wrong_mode.status_code == 403


def test_an_endpoint_with_no_verify_token_configured_answers_nobody(
    wired: tuple[TestClient, Graph, FakeProvider], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, _ = wired
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "")
    get_settings.cache_clear()

    response = client.get(
        URL, params={"hub.mode": "subscribe", "hub.verify_token": "", "hub.challenge": "x"}
    )

    assert response.status_code == 403


# --------------------------------------------------------------------- signature


@pytest.mark.parametrize("secret", [None, "the-wrong-secret"])
async def test_an_unsigned_or_wrongly_signed_request_changes_nothing(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession, secret: str | None
) -> None:
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)

    response = _post(client, _text("wamid.1", "Si, confirmo"), secret=secret)

    assert response.status_code == 403
    assert provider.sent == []
    state, events = await _status_and_events(session, graph, row.id)
    assert state is AppointmentStatus.SCHEDULED and events == []


def test_no_app_secret_configured_refuses_even_a_correctly_formed_request(
    wired: tuple[TestClient, Graph, FakeProvider], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, provider = wired
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "")
    get_settings.cache_clear()

    assert _post(client, _text("wamid.1", "hola"), secret="").status_code == 403
    assert provider.sent == []


# --------------------------------------------------------------- the pipeline


async def test_a_confirmation_by_whatsapp_confirms_replies_and_records_the_channel(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)

    response = _post(client, _text("wamid.1", "Si, confirmo"))

    assert response.status_code == 200
    [sent] = provider.sent
    assert sent.to == PHONE and "quedó confirmada" in (sent.body or "")
    state, events = await _status_and_events(session, graph, row.id)
    assert state is AppointmentStatus.CONFIRMED
    assert ("confirmed", "patient", "whatsapp") in events
    entries = await session.scalars(
        select(AccessLogEntry).where(
            AccessLogEntry.action == AccessAction.UPDATE, AccessLogEntry.resource == "appointments"
        )
    )
    assert {(e.patient_id, e.actor_kind, e.clinic_id) for e in entries} == {
        (graph.patient_id, "agent", graph.clinic_id)
    }


async def test_a_wellness_reply_is_queued_and_only_acknowledged(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    """M7: a reply to a wellness check-in never runs the graph. It is raised for staff
    and answered with the fixed acknowledgment template -- no generated free text."""
    client, graph, provider = wired
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    sent_at = dt.datetime.now(tz=dt.UTC) - dt.timedelta(hours=1)
    await grant(session, graph, ConsentPurpose.WELLNESS_CHECKINS)
    session.add(
        WellnessCheckin(
            clinic_id=graph.clinic_id,
            patient_id=graph.patient_id,
            scheduled_for=sent_at,
            sent_at=sent_at,
            status=WellnessStatus.SENT,
        )
    )
    await session.commit()

    assert _post(client, _text("wamid.w1", "Me he sentido bien, gracias")).status_code == 200
    assert _post(client, _text("wamid.w2", "Aunque ayer me dolió la cabeza")).status_code == 200

    # Only the acknowledgment template went out, never free text.
    assert [o.kind for o in provider.sent] == [OutboundKind.TEMPLATE]
    assert provider.sent[0].template == ACK_TEMPLATE
    assert provider.sent[0].body is None

    await session.rollback()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    [case] = (await session.scalars(select(Escalation))).all()
    assert case.reason is EscalationReason.WELLNESS_REPLY
    assert "bien, gracias" in (case.patient_reply or "")
    assert "dolió la cabeza" in (case.patient_reply or "")
    status_ = await session.scalar(select(WellnessCheckin.status))
    assert status_ is WellnessStatus.REPLIED


async def test_opting_out_of_messages_also_ends_the_check_ins(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    """With no check-in sent, the conversation answers the opt-out. It covers both kinds."""
    client, graph, provider = wired
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    await grant(session, graph, ConsentPurpose.WELLNESS_CHECKINS)
    session.add(
        WellnessCheckin(
            clinic_id=graph.clinic_id, patient_id=graph.patient_id, scheduled_for=at(9, 9)
        )
    )
    await session.commit()

    assert _post(client, _text("wamid.o1", "No quiero más mensajes")).status_code == 200

    assert (provider.sent[0].body or "").startswith("Hemos registrado que no desea recibir")
    await session.rollback()
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    live = await session.scalars(select(Consent.purpose).where(Consent.revoked_at.is_(None)))
    assert live.all() == []
    assert await session.scalar(select(WellnessCheckin.status)) is WellnessStatus.CANCELLED


async def test_a_redelivered_message_is_handled_once(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    """Providers deliver at least once. Answering twice would act twice."""
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)
    payload = _text("wamid.same", "Si, confirmo")

    assert _post(client, payload).status_code == 200
    assert _post(client, payload).status_code == 200

    assert len(provider.sent) == 1
    _, events = await _status_and_events(session, graph, row.id)
    assert events.count(("confirmed", "patient", "whatsapp")) == 1


async def test_a_voice_note_is_not_acted_on_and_asks_again(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)
    audio = {"type": "audio", "audio": {"id": "media-1", "mime_type": "audio/ogg; codecs=opus"}}

    assert _post(client, _message("wamid.a", audio)).status_code == 200

    [sent] = provider.sent
    assert (sent.body or "").startswith("No logramos entender")
    state, events = await _status_and_events(session, graph, row.id)
    assert state is AppointmentStatus.SCHEDULED and events == []


@dataclass
class FakeTranscriber:
    """Hears what it is told to. Never touches the network (§6)."""

    heard: Transcript | None = None
    model: str = "fake-whisper"
    calls: list[tuple[bytes, str]] = field(default_factory=list)

    def transcribe(self, audio: bytes, *, mime_type: str) -> Transcript:
        self.calls.append((audio, mime_type))
        if self.heard is None:
            raise ConnectionError("fake transcriber is down")
        return self.heard


@dataclass
class FakeSynthesizer:
    model: str = "fake-tts"
    spoken: list[str] = field(default_factory=list)

    def synthesize(self, text: str) -> bytes:
        self.spoken.append(text)
        return b"OGG:" + text.encode()


CLEAR = Transcript(text="Sí, confirmo", duration_seconds=1.5, speech_detected=True, confidence=0.9)
OGG = {"type": "audio", "audio": {"id": "media-1", "mime_type": "audio/ogg; codecs=opus"}}


def _voice(
    client: TestClient, provider: FakeProvider, heard: Transcript | None, mime: str = "audio/ogg"
) -> tuple[FakeTranscriber, FakeSynthesizer]:
    provider.media["media-1"] = (b"VOICE-NOTE", mime)
    transcriber, synthesizer = FakeTranscriber(heard), FakeSynthesizer()
    client.app.state.transcriber = transcriber  # type: ignore[attr-defined]
    client.app.state.synthesizer = synthesizer  # type: ignore[attr-defined]
    return transcriber, synthesizer


async def _disclosures(session: AsyncSession) -> list[tuple[str, str | None, Any, str | None]]:
    await session.rollback()
    rows = await session.execute(
        select(
            AccessLogEntry.processor,
            AccessLogEntry.processor_model,
            AccessLogEntry.patient_id,
            AccessLogEntry.resource_id,
        )
        .where(
            AccessLogEntry.action == AccessAction.DISCLOSE.value,
            AccessLogEntry.resource == "voice_notes",
        )
        .order_by(AccessLogEntry.id)
    )
    return [tuple(row) for row in rows.all()]  # type: ignore[misc]


async def test_a_clear_voice_note_is_acted_on_and_answered_in_text_and_in_voice(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)
    transcriber, synthesizer = _voice(client, provider, CLEAR)

    assert _post(client, _message("wamid.v1", OGG)).status_code == 200

    assert transcriber.calls == [(b"VOICE-NOTE", "audio/ogg")]
    state, events = await _status_and_events(session, graph, row.id)
    assert state is AppointmentStatus.CONFIRMED
    assert ("confirmed", "patient", "whatsapp") in events
    # The text first, so the options stay readable; then the same words, spoken.
    text, voice = provider.sent
    assert text.kind is OutboundKind.TEXT and "quedó confirmada" in (text.body or "")
    assert voice.kind is OutboundKind.AUDIO and voice.body == text.body
    assert synthesizer.spoken == [to_spoken(text.body or "")]
    assert voice.audio == b"OGG:" + synthesizer.spoken[0].encode()
    # Rule 8: both trips to a speech provider are disclosures, attributed to the patient.
    assert await _disclosures(session) == [
        ("speech_to_text", "fake-whisper", graph.patient_id, "wamid.v1"),
        ("text_to_speech", "fake-tts", graph.patient_id, "wamid.v1"),
    ]


@pytest.mark.parametrize(
    "heard",
    [
        Transcript(text="Sí, confirmo", duration_seconds=1.5, speech_detected=False),
        Transcript(text="Sí, confirmo", duration_seconds=0.3, speech_detected=True),
        Transcript(text="Sí, confirmo", duration_seconds=1.5, speech_detected=True, confidence=0.2),
        None,
    ],
    ids=["no_speech", "too_short", "low_confidence", "transcriber_down"],
)
async def test_a_voice_note_the_transcript_cannot_be_trusted_for_is_never_acted_on(
    wired: tuple[TestClient, Graph, FakeProvider],
    session: AsyncSession,
    heard: Transcript | None,
) -> None:
    """The words say "confirmo"; the checks say the words are a guess. A guess is asked about."""
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)
    _voice(client, provider, heard)

    assert _post(client, _message("wamid.v2", OGG)).status_code == 200

    state, events = await _status_and_events(session, graph, row.id)
    assert state is AppointmentStatus.SCHEDULED and events == []
    assert (provider.sent[0].body or "").startswith("No logramos entender")
    # The audio still left the machine, so the disclosure is still recorded.
    assert ("speech_to_text", "fake-whisper", graph.patient_id, "wamid.v2") in (
        await _disclosures(session)
    )


async def test_a_format_the_transcriber_cannot_read_is_never_sent_to_it(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)
    transcriber, _ = _voice(client, provider, CLEAR, mime="audio/aac")

    assert _post(client, _message("wamid.v3", OGG)).status_code == 200

    assert transcriber.calls == []
    assert (provider.sent[0].body or "").startswith("No logramos entender")
    assert [d[0] for d in await _disclosures(session)] == ["text_to_speech"]


async def test_a_typed_message_is_never_answered_in_voice(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)
    transcriber, synthesizer = _voice(client, provider, CLEAR)

    assert _post(client, _text("wamid.v4", "Si, confirmo")).status_code == 200

    assert [sent.kind for sent in provider.sent] == [OutboundKind.TEXT]
    assert transcriber.calls == [] and synthesizer.spoken == []
    assert await _disclosures(session) == []


async def test_a_tapped_option_is_read_as_the_number_it_carries(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    """Taps and typed numbers are one path: "offer:2" reaches the graph as "2"."""
    client, graph, _ = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)
    assert _post(client, _text("wamid.1", "Quiero otra fecha")).status_code == 200
    reply = {"type": "list_reply", "list_reply": {"id": "offer:2", "title": "miércoles"}}

    assert (
        _post(
            client, _message("wamid.2", {"type": "interactive", "interactive": reply})
        ).status_code
        == 200
    )

    state, events = await _status_and_events(session, graph, row.id)
    assert state is AppointmentStatus.RESCHEDULED
    assert ("rescheduled", "patient", "whatsapp") in events


# ------------------------------------------------------ routing and the window


async def test_a_message_to_a_number_no_clinic_owns_is_ignored_with_a_200(
    wired: tuple[TestClient, Graph, FakeProvider],
) -> None:
    client, _, provider = wired
    payload = _text("wamid.1", "hola")
    payload["entry"][0]["changes"][0]["value"]["metadata"]["phone_number_id"] = "000"

    assert _post(client, payload).status_code == 200
    assert provider.sent == []


async def test_a_reply_to_a_message_older_than_the_window_is_not_sent(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    """Delivered two days late: the pipeline still runs, but free text may not leave."""
    client, graph, provider = wired
    row = appointment(graph, at(3, 9, 0))
    await _add(session, graph, row)

    response = _post(client, _text("wamid.old", "Si, confirmo", age=dt.timedelta(days=2)))

    assert response.status_code == 200
    assert provider.sent == []


async def test_a_clinic_with_no_phone_on_record_never_sends_a_marker_to_a_patient(
    wired: tuple[TestClient, Graph, FakeProvider], session: AsyncSession
) -> None:
    """The reply to an unclear message needs the clinic's phone. Without it the draft is
    refused, and what leaves is the approved static message, never the generator's marker."""
    client, graph, provider = wired
    await apply_clinic_scope(session, ClinicScope(clinic_id=graph.clinic_id))
    await session.execute(
        text("UPDATE app.clinics SET settings = settings - 'public_phone_e164' WHERE id = :id"),
        {"id": graph.clinic_id},
    )
    await session.commit()

    assert _post(client, _text("wamid.1", "asdf qwer")).status_code == 200

    [sent] = provider.sent
    assert not (sent.body or "").startswith("["), sent.body
    assert "personal de la clínica" in (sent.body or "")
