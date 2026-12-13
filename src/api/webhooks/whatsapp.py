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
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hmac
import json
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from sqlalchemy import select

from src.api.dependencies import SettingsDep
from src.api.review.conversation import CHANGES_THE_DIARY
from src.api.review.live import TOPIC_APPOINTMENTS, TOPIC_ESCALATIONS, notify
from src.channels import dispatch, inbox
from src.channels.choices import text_for
from src.channels.cloud import WhatsAppCloudProvider
from src.channels.provider import Provider
from src.channels.whatsapp import Inbound, parse, verify_signature
from src.conversation import runner
from src.core.config import Settings
from src.core.crypto import blind_index
from src.core.db import get_sessionmaker
from src.core.logging import get_logger
from src.core.tenancy import ClinicScope, apply_clinic_scope
from src.registry.models import Clinic
from src.scheduling.events import CHANNEL_WHATSAPP

router = APIRouter(prefix="/webhooks/whatsapp", tags=["webhooks"])
log = get_logger(__name__)

#: The clinic setting that says which Meta number belongs to it (a clinic's own number
#: becomes a self-service step in M13; until then it is set on the clinic's record).
NUMBER_SETTING = "whatsapp_phone_number_id"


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


async def _clinic_for(phone_number_id: str) -> uuid.UUID | None:
    async with get_sessionmaker()() as session:
        found: uuid.UUID | None = await session.scalar(
            select(Clinic.id).where(Clinic.settings[NUMBER_SETTING].astext == phone_number_id)
        )
        return found


async def _handle(
    inbound: Inbound, clinic_id: uuid.UUID, settings: Settings, now: dt.datetime
) -> tuple[str | None, Any] | None:
    """Claim and run one message. Returns (reply, final state), or None for a duplicate."""
    async with get_sessionmaker()() as session:
        try:
            await apply_clinic_scope(session, ClinicScope(clinic_id=clinic_id))
            if not await inbox.claim(session, clinic_id=clinic_id, inbound=inbound):
                await session.rollback()
                return None
            final = await runner.run(
                session,
                settings,
                clinic_id=clinic_id,
                sender_bidx=blind_index(inbound.sender_phone),
                text=text_for(inbound),
                now=now,
                channel=CHANNEL_WHATSAPP,
            )
            await session.commit()
        except Exception:
            await session.rollback()
            raise
    return final.get("outbound_text"), final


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
        try:
            handled = await _handle(message, clinic_id, settings, now)
        except Exception:
            # Answered 200 anyway: the transaction rolled back, including the claim, but
            # a retry storm helps nobody. The error is logged with the clinic, no patient data.
            log.exception("whatsapp.handling_failed", clinic_id=str(clinic_id))
            continue
        if handled is None:
            log.info("whatsapp.duplicate", clinic_id=str(clinic_id))
            continue
        reply, final = handled
        if final["intent"] in CHANGES_THE_DIARY:
            notify(clinic_id, TOPIC_APPOINTMENTS)
        if final.get("escalation_id") is not None:
            notify(clinic_id, TOPIC_ESCALATIONS)
        provider = _provider(request, settings, message.phone_number_id)
        if reply is None or provider is None:
            continue
        try:
            await asyncio.to_thread(
                dispatch.send_text,
                provider,
                to=message.sender_phone,
                text=reply,
                last_inbound_at=message.sent_at,
                now=now,
            )
        except Exception:
            log.exception("whatsapp.reply_failed", clinic_id=str(clinic_id))
    return {"status": "ok"}
