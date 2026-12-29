"""Sending one appointment's message by hand: the client's points 24 and 25.

Staff press "Enviar mensaje" on an appointment, see which message goes and every reason it may
not, and confirm. The message is the one the dispatcher would send, the first message or the
reminder, from the approved template and through the same gate (rule 1); nothing here writes
text. The checks run again on confirm, because a consent can be withdrawn or the patient can
write between the screen and the click.
"""

from __future__ import annotations

import datetime as dt
import uuid

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel

from src.api.dependencies import ClinicScopeDep, SessionDep, SettingsDep
from src.api.review.live import TOPIC_APPOINTMENTS, notify
from src.channels.cloud import NUMBER_SETTING, WhatsAppCloudProvider
from src.channels.provider import Provider
from src.core.config import Settings
from src.core.logging import get_logger
from src.registry.models import Clinic
from src.workers import reminder_dispatch

router = APIRouter()
log = get_logger(__name__)

NOT_FOUND = "Esa cita no existe en esta clínica."
NO_WHATSAPP = "La clínica no tiene WhatsApp conectado, así que no se puede enviar."
SEND_FAILED = "WhatsApp no aceptó el mensaje. No se marcó como enviado; inténtelo de nuevo."


class MessagePreviewOut(BaseModel):
    appointment_id: uuid.UUID
    #: first, 48h or 24h: the first message, or a reminder.
    kind: str
    #: The text the patient would receive, as the gate checked it. Null when it cannot be written.
    text: str | None
    #: Why it may not be sent; empty means the button may send it.
    refusals: list[str]


class MessageSentOut(BaseModel):
    appointment_id: uuid.UUID
    kind: str
    text: str


async def _provider(
    request: Request, session: SessionDep, settings: Settings, clinic_id: uuid.UUID
) -> Provider | None:
    """One installed on the app (tests), else the clinic's own WhatsApp number, else none."""
    installed: Provider | None = getattr(request.app.state, "whatsapp_provider", None)
    if installed is not None:
        return installed
    clinic = await session.get(Clinic, clinic_id)
    number = (clinic.settings or {}).get(NUMBER_SETTING) if clinic else None
    token = settings.whatsapp_access_token.get_secret_value()
    if not token or not number:
        return None
    return WhatsAppCloudProvider(
        access_token=token, phone_number_id=str(number), api_version=settings.whatsapp_api_version
    )


async def _message(
    request: Request,
    session: SessionDep,
    settings: Settings,
    clinic_id: uuid.UUID,
    appointment_id: uuid.UUID,
) -> tuple[reminder_dispatch.StaffMessage, Provider | None, list[str]]:
    now = dt.datetime.now(tz=dt.UTC)
    message = await reminder_dispatch.staff_message(
        session, clinic_id=clinic_id, appointment_id=appointment_id, now=now
    )
    if message is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, NOT_FOUND)
    provider = await _provider(request, session, settings, clinic_id)
    refusals = [*message.refusals, *([] if provider else [NO_WHATSAPP])]
    return message, provider, refusals


@router.get(
    "/appointments/{appointment_id}/message",
    response_model=MessagePreviewOut,
    summary="The message a Send button would send now, and why it may not",
)
async def preview_message(
    appointment_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    scope: ClinicScopeDep,
    settings: SettingsDep,
) -> MessagePreviewOut:
    message, _, refusals = await _message(
        request, session, settings, scope.clinic_id, appointment_id
    )
    return MessagePreviewOut(
        appointment_id=appointment_id,
        kind=message.kind,
        text=message.reminder.text if message.reminder else None,
        refusals=refusals,
    )


@router.post(
    "/appointments/{appointment_id}/message",
    response_model=MessageSentOut,
    summary="Send the appointment's message, after the same checks again",
)
async def send_message(
    appointment_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    scope: ClinicScopeDep,
    settings: SettingsDep,
) -> MessageSentOut:
    message, provider, refusals = await _message(
        request, session, settings, scope.clinic_id, appointment_id
    )
    if refusals or provider is None or message.reminder is None:
        raise HTTPException(status.HTTP_409_CONFLICT, " ".join(refusals))
    try:
        await reminder_dispatch.send_staff_message(
            session, message, provider=provider, now=dt.datetime.now(tz=dt.UTC)
        )
    except Exception as error:
        # The provider's own message may quote a credential (rule 6): its type only.
        log.warning("staff_message.send_failed", error=type(error).__name__)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, SEND_FAILED) from None
    notify(scope.clinic_id, TOPIC_APPOINTMENTS)
    return MessageSentOut(
        appointment_id=appointment_id, kind=message.kind, text=message.reminder.text
    )
