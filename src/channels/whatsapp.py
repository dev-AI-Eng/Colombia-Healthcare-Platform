"""WhatsApp Cloud API webhook: verify the signature, parse the messages.

Nothing here trusts the payload. `verify_signature` must pass before `parse`
is called, and `parse` extracts only the fields the pipeline needs; patient
text stays data (rule 3) and is handed on untouched.

Provider details, from Meta's documentation:
- the body is signed with the app secret as HMAC-SHA256, sent as
  `X-Hub-Signature-256: sha256=<hex>`;
- a sender is a `wa_id` without the leading "+";
- a voice note is `type: audio` with a media id and `audio/ogg; codecs=opus`;
- a tapped button or list row is `type: interactive` with a `button_reply` or
  `list_reply` carrying the id we put on it;
- statuses (sent, delivered, read) arrive on the same webhook and are not messages.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class InboundKind(StrEnum):
    TEXT = "text"
    AUDIO = "audio"
    #: A tapped button or list row; `choice_id` is the id we attached.
    CHOICE = "choice"
    #: An image, a location, a sticker: something the agent does not read.
    OTHER = "other"


@dataclass(frozen=True)
class Inbound:
    #: The provider's id, used to drop a redelivered webhook (idempotency).
    message_id: str
    #: E.164, with the leading "+". The graph resolves the patient from this.
    sender_phone: str
    kind: InboundKind
    sent_at: dt.datetime
    text: str | None = None
    media_id: str | None = None
    mime_type: str | None = None
    choice_id: str | None = None
    #: Meta's id of the business number that received it: how the webhook finds the clinic.
    phone_number_id: str | None = None


def verify_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    """Whether `header` is the HMAC-SHA256 of `body` under `app_secret`.

    Constant-time comparison, and any malformed or missing header is a refusal.
    An empty secret refuses everything: a server with no secret configured must
    not accept unsigned traffic as though it were signed.
    """
    if not app_secret or not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


def _phone(wa_id: str) -> str:
    digits = "".join(ch for ch in wa_id if ch.isdigit())
    return f"+{digits}"


def _one(message: dict[str, Any], phone_number_id: str | None) -> Inbound | None:
    message_id, sender, stamp = message.get("id"), message.get("from"), message.get("timestamp")
    if not (isinstance(message_id, str) and isinstance(sender, str) and isinstance(stamp, str)):
        return None
    if not stamp.isdigit() or not any(ch.isdigit() for ch in sender):
        return None
    phone = _phone(sender)
    sent_at = dt.datetime.fromtimestamp(int(stamp), tz=dt.UTC)

    def make(kind: InboundKind, **fields: str | None) -> Inbound:
        return Inbound(
            message_id=message_id,
            sender_phone=phone,
            kind=kind,
            sent_at=sent_at,
            phone_number_id=phone_number_id,
            **fields,
        )

    kind = message.get("type")
    if kind == "text":
        body = (message.get("text") or {}).get("body")
        if isinstance(body, str):
            return make(InboundKind.TEXT, text=body)
    elif kind == "audio":
        audio = message.get("audio") or {}
        if isinstance(audio.get("id"), str):
            return make(InboundKind.AUDIO, media_id=audio["id"], mime_type=audio.get("mime_type"))
    elif kind == "interactive":
        interactive = message.get("interactive") or {}
        reply = interactive.get("button_reply") or interactive.get("list_reply") or {}
        if isinstance(reply.get("id"), str):
            return make(InboundKind.CHOICE, choice_id=reply["id"], text=reply.get("title"))
    return make(InboundKind.OTHER)


def parse(payload: dict[str, Any]) -> list[Inbound]:
    """Every patient message in a webhook payload; statuses and junk are dropped."""
    found: list[Inbound] = []
    for entry in payload.get("entry") or []:
        for change in (entry or {}).get("changes") or []:
            value = (change or {}).get("value") or {}
            number_id = (value.get("metadata") or {}).get("phone_number_id")
            number_id = number_id if isinstance(number_id, str) else None
            for message in value.get("messages") or []:
                if isinstance(message, dict) and (inbound := _one(message, number_id)) is not None:
                    found.append(inbound)
    return found
