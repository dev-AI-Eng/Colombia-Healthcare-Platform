"""The WhatsApp webhook: verify, claim, run the pipeline, reply.

Two routes Meta calls: a GET that proves we own the endpoint, and a POST that delivers
messages. The POST is authenticated by the signature over the raw body and by nothing
else. It always answers 200 to a validly signed request, because a non-200 makes Meta
retry, and every retry of a message we have handled is a duplicate to absorb; what we
could not do is logged, never returned.

Each message is its own transaction: scope the clinic, claim the provider id, run the
same graph the simulator runs, commit. The reply is sent only after the commit, so a
failure cannot leave a reply sent for work that was rolled back, and a redelivery of a
message whose handling rolled back is processed rather than dropped.

A voice note is transcribed and passed through `voice.interpret`, which refuses a
transcript it cannot trust; a refused or unreadable note reaches the graph as an empty
message, and the patient is asked to write. When the patient spoke, the approved reply is
also read aloud and sent as a voice message after the text: the text stays, because a
numbered list is easier to answer from the screen. Both trips to a speech provider are
audited as disclosures, attributed to the patient the turn resolved.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import hmac
import json
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.dependencies import SettingsDep
from src.api.review.conversation import CHANGES_THE_DIARY
from src.api.review.live import TOPIC_APPOINTMENTS, TOPIC_ESCALATIONS, notify
from src.audit.context import AccessAction, ActorKind, audit_context, get_context
from src.audit.service import Access, record_access
from src.channels import dispatch, inbox, speech
from src.channels.choices import text_for
from src.channels.cloud import NUMBER_SETTING, WhatsAppCloudProvider
from src.channels.provider import Provider
from src.channels.whatsapp import Inbound, InboundKind, parse, verify_signature
from src.conversation import runner, spoken, voice
from src.conversation.classify import answers_appointment, classify_intent, names_appointment
from src.conversation.state import Intent, Stop
from src.core.config import Settings
from src.core.crypto import blind_index
from src.core.db import get_sessionmaker
from src.core.logging import get_logger
from src.core.ops import Signal, signal, signal_apart
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.registry.models import Clinic
from src.scheduling.events import CHANNEL_WHATSAPP
from src.wellness import inbound as wellness_inbound
from src.wellness import service as wellness_service

router = APIRouter(prefix="/webhooks/whatsapp", tags=["webhooks"])
log = get_logger(__name__)


@router.get("", summary="Meta's ownership check for this endpoint")
async def verify(
    settings: SettingsDep,
    mode: str | None = Query(default=None, alias="hub.mode"),
    token: str | None = Query(default=None, alias="hub.verify_token"),
    challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    expected = settings.whatsapp_verify_token.get_secret_value()
    # Constant-time, and an unset token refuses everything: an endpoint with no token
    # configured must not answer to whoever guesses the empty string.
    if mode == "subscribe" and expected and token and hmac.compare_digest(token, expected):
        return Response(content=challenge or "", media_type="text/plain")
    raise HTTPException(status.HTTP_403_FORBIDDEN, "verification failed")


def _provider(request: Request, settings: Settings, phone_number_id: str) -> Provider | None:
    """The provider to reply through: one installed on the app (tests), else the Cloud API
    client when an access token is configured, else none (the reply is then not sent)."""
    installed: Provider | None = getattr(request.app.state, "whatsapp_provider", None)
    if installed is not None:
        return installed
    token = settings.whatsapp_access_token.get_secret_value()
    if not token:
        return None
    return WhatsAppCloudProvider(
        access_token=token,
        phone_number_id=phone_number_id,
        api_version=settings.whatsapp_api_version,
    )


@dataclass(frozen=True)
class Speech:
    """The speech engines for this request: either may be None (not configured)."""

    transcriber: voice.Transcriber | None
    synthesizer: speech.Synthesizer | None


def _speech(request: Request, settings: Settings) -> Speech:
    """Engines installed on the app (tests), else the configured ones."""
    state = request.app.state
    transcriber: voice.Transcriber | None = getattr(state, "transcriber", None)
    synthesizer: speech.Synthesizer | None = getattr(state, "synthesizer", None)
    return Speech(
        transcriber=transcriber or speech.transcriber_from(settings),
        synthesizer=synthesizer or speech.synthesizer_from(settings),
    )


async def _listen(
    inbound: Inbound, provider: Provider | None, transcriber: voice.Transcriber | None
) -> tuple[str, bool]:
    """(the text to classify, whether the audio went to the transcriber).

    The text is "" whenever the note must not be acted on: no engine, a format it cannot
    read, a provider failure, or a transcript `voice.interpret` refuses. The graph answers
    "" with "not understood", which asks again -- the safe direction.
    """
    if transcriber is None or provider is None or not inbound.media_id:
        return "", False
    try:
        audio, mime_type = await asyncio.to_thread(provider.fetch_media, inbound.media_id)
        speech.file_name(mime_type)
    except speech.UnsupportedAudio:
        log.info("whatsapp.voice_unsupported_format")
        return "", False
    except Exception:
        log.exception("whatsapp.voice_download_failed")
        return "", False
    try:
        transcript = await asyncio.to_thread(transcriber.transcribe, audio, mime_type=mime_type)
    except Exception:
        # Sent, so still a disclosure; not heard, so asked again.
        log.exception("whatsapp.transcription_failed")
        return "", True
    heard = voice.interpret(transcript)
    if heard.text is None:
        log.info("whatsapp.voice_refused", refusal=heard.refusal)
        return "", True
    return heard.text, True


async def _disclose(
    session: AsyncSession,
    *,
    inbound: Inbound,
    patient_id: uuid.UUID | None,
    processor: str,
    model: str,
    fields: tuple[str, ...],
) -> None:
    await record_access(
        session,
        AccessAction.DISCLOSE,
        Access(
            resource="voice_notes",
            resource_id=inbound.message_id,
            patient_id=patient_id,
            processor=processor,
            processor_model=model,
            fields_disclosed=fields,
            zero_retention=False,
        ),
    )


async def _clinic_for(phone_number_id: str) -> uuid.UUID | None:
    async with get_sessionmaker()() as session:
        found: uuid.UUID | None = await session.scalar(
            select(Clinic.id).where(Clinic.settings[NUMBER_SETTING].astext == phone_number_id)
        )
        return found


@dataclass(frozen=True)
class Handled:
    reply: str | None
    #: The reply read aloud, when the patient spoke and a synthesizer is configured.
    voice_reply: bytes | None
    final: Any
    #: Set when the message was a reply to a wellness check-in: the graph did not run,
    #: an escalation was raised, and only the fixed acknowledgment template is sent (M7).
    wellness: wellness_inbound.WellnessReply | None = None


async def _handle(
    inbound: Inbound,
    clinic_id: uuid.UUID,
    settings: Settings,
    now: dt.datetime,
    provider: Provider | None,
    engines: Speech,
) -> Handled | None:
    """Claim and run one message. Returns what to send, or None for a duplicate."""
    # What follows is the agent acting on a patient's message, not a web request.
    as_the_agent = dataclasses.replace(
        get_context(),
        actor_kind=ActorKind.AGENT,
        actor_id="whatsapp_agent",
        clinic_id=clinic_id,
        purpose="patient_conversation",
        channel=CHANNEL_WHATSAPP,
    )
    with audit_context(as_the_agent):
        return await _run(inbound, clinic_id, settings, now, provider, engines)


async def _run(
    inbound: Inbound,
    clinic_id: uuid.UUID,
    settings: Settings,
    now: dt.datetime,
    provider: Provider | None,
    engines: Speech,
) -> Handled | None:
    async with get_sessionmaker()() as session:
        try:
            await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
            if not await inbox.claim(session, clinic_id=clinic_id, inbound=inbound):
                await session.rollback()
                return None
            spoke = inbound.kind is InboundKind.AUDIO
            text, transcribed = (
                await _listen(inbound, provider, engines.transcriber)
                if spoke
                else (text_for(inbound), False)
            )
            if spoke and engines.transcriber is not None:
                # Every note not acted on is uncertain, whatever the reason: a provider that is
                # down leaves the patient writing again just as a bad recording does. With no
                # engine there is nothing to watch. In this message's transaction, because a note
                # whose handling rolls back is counted as an error in `receive` instead.
                await signal(session, Signal.VOICE_UNDERSTOOD if text else Signal.VOICE_UNCERTAIN)
            # A reply to a wellness check-in never reaches the graph (ADR-06, M7): it is
            # recorded for staff and answered with a fixed template, nothing generated.
            wellness = await wellness_inbound.intercept(
                session,
                clinic_id=clinic_id,
                sender_bidx=blind_index(inbound.sender_phone),
                text=text,
                reading=wellness_inbound.Reading(
                    answers_appointment=answers_appointment(text),
                    names_appointment=names_appointment(text),
                    opts_out=classify_intent(text) is Intent.OPT_OUT,
                ),
                now=now,
            )
            if wellness is not None:
                if transcribed and engines.transcriber is not None:
                    await _disclose(
                        session,
                        inbound=inbound,
                        patient_id=wellness.patient_id,
                        processor="speech_to_text",
                        model=engines.transcriber.model,
                        fields=("audio",),
                    )
                await session.commit()
                return Handled(reply=None, voice_reply=None, final=None, wellness=wellness)
            final = await runner.run(
                session,
                settings,
                clinic_id=clinic_id,
                sender_bidx=blind_index(inbound.sender_phone),
                text=text,
                now=now,
                channel=CHANNEL_WHATSAPP,
            )
            patient_id = final["patient"].patient_id
            if final.get("stop") is Stop.OPTED_OUT and patient_id is not None:
                # Their consent is gone, so no check-in would leave; nor should it stay on the
                # calendar, waiting for a new one.
                await wellness_service.cancel_for_patient(
                    session, clinic_id=clinic_id, patient_id=patient_id
                )
            if transcribed and engines.transcriber is not None:
                await _disclose(
                    session,
                    inbound=inbound,
                    patient_id=patient_id,
                    processor="speech_to_text",
                    model=engines.transcriber.model,
                    fields=("audio",),
                )
            reply = final.get("outbound_text")
            voice_reply = None
            if spoke and reply and engines.synthesizer is not None:
                # The approved reply, rewritten only so numbers and times read as a person
                # says them (`spoken.to_spoken` adds no fact and drops none).
                try:
                    voice_reply = await asyncio.to_thread(
                        engines.synthesizer.synthesize, spoken.to_spoken(reply)
                    )
                except Exception:
                    log.exception("whatsapp.speech_synthesis_failed", clinic_id=str(clinic_id))
                await _disclose(
                    session,
                    inbound=inbound,
                    patient_id=patient_id,
                    processor="text_to_speech",
                    model=engines.synthesizer.model,
                    fields=("reply",),
                )
            await session.commit()
        except Exception:
            await session.rollback()
            raise
    return Handled(reply=reply, voice_reply=voice_reply, final=final)


@router.post("", summary="Messages from patients")
async def receive(request: Request, settings: SettingsDep) -> dict[str, str]:
    body = await request.body()
    if not verify_signature(
        body,
        request.headers.get("x-hub-signature-256"),
        settings.whatsapp_app_secret.get_secret_value(),
    ):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "bad signature")
    try:
        payload = json.loads(body)
    except ValueError:
        # Signed but not JSON: nothing to do, and a retry would not help.
        return {"status": "ignored"}

    for message in parse(payload):
        if message.phone_number_id is None:
            continue
        clinic_id = await _clinic_for(message.phone_number_id)
        if clinic_id is None:
            log.warning("whatsapp.unknown_number", phone_number_id=message.phone_number_id)
            continue
        now = dt.datetime.now(tz=dt.UTC)
        provider = _provider(request, settings, message.phone_number_id)
        try:
            handled = await _handle(
                message, clinic_id, settings, now, provider, _speech(request, settings)
            )
        except Exception:
            # Answered 200 anyway: the transaction rolled back, including the claim, but
            # a retry storm helps nobody. The error is logged with the clinic, no patient data.
            log.exception("whatsapp.handling_failed", clinic_id=str(clinic_id))
            # Counted here, in a transaction of its own: the message's is gone, and the API's
            # 500 handler never sees a request that is answered 200.
            await signal_apart(Signal.UNHANDLED_ERROR)
            continue
        if handled is None:
            log.info("whatsapp.duplicate", clinic_id=str(clinic_id))
            continue
        if handled.wellness is not None:
            # A wellness reply: the case is in the staff queue; send only the fixed
            # acknowledgment template, never generated free text (M7 exit criterion).
            notify(clinic_id, TOPIC_ESCALATIONS)
            if provider is not None and handled.wellness.acknowledge:
                try:
                    await dispatch.deliver(
                        dispatch.send_template,
                        provider,
                        to=message.sender_phone,
                        template=handled.wellness.ack_template,
                        params=handled.wellness.ack_params,
                        opted_in=True,
                    )
                except Exception:
                    log.exception("whatsapp.wellness_ack_failed", clinic_id=str(clinic_id))
            continue
        final = handled.final
        if final["intent"] in CHANGES_THE_DIARY:
            notify(clinic_id, TOPIC_APPOINTMENTS)
        if final.get("escalation_id") is not None:
            notify(clinic_id, TOPIC_ESCALATIONS)
        if handled.reply is None or provider is None:
            continue
        try:
            await dispatch.deliver(
                dispatch.send_text,
                provider,
                to=message.sender_phone,
                text=handled.reply,
                last_inbound_at=message.sent_at,
                now=now,
            )
            if handled.voice_reply:
                await dispatch.deliver(
                    dispatch.send_audio,
                    provider,
                    to=message.sender_phone,
                    spoken_from=handled.reply,
                    audio=handled.voice_reply,
                    last_inbound_at=message.sent_at,
                    now=now,
                )
        except Exception:
            log.exception("whatsapp.reply_failed", clinic_id=str(clinic_id))
    return {"status": "ok"}
