"""The WhatsApp Cloud API client: the `Provider` for production.

Synchronous on purpose: callers run it in a worker thread so a slow provider never holds
the event loop, and it stays trivially testable with `httpx.MockTransport`. Nothing here
decides whether a send is allowed (that is `dispatch`) or what it says (that is the safety
gate); it only speaks Meta's protocol.
"""

from __future__ import annotations

from typing import Any

import httpx

from src.channels.provider import Outbound, OutboundKind

#: The clinic setting that names the Meta number belonging to it: how a webhook finds the
#: clinic, and which number the worker sends that clinic's reminders from. A clinic's own
#: number becomes a self-service step in M13; until then the operator sets it with
#: `python -m src.accounts.manage connect-whatsapp`.
NUMBER_SETTING = "whatsapp_phone_number_id"


class UnsupportedOutbound(Exception):
    """A kind of message this client does not send yet."""


class WhatsAppCloudProvider:
    def __init__(
        self,
        *,
        access_token: str,
        phone_number_id: str,
        api_version: str,
        client: httpx.Client | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._base = f"https://graph.facebook.com/{api_version}"
        self._phone_number_id = phone_number_id
        self._client = client or httpx.Client(timeout=timeout_seconds)
        self._auth = {"Authorization": f"Bearer {access_token}"}

    def _payload(self, outbound: Outbound) -> dict[str, Any]:
        base: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "to": outbound.to.lstrip("+"),
        }
        if outbound.kind is OutboundKind.TEXT:
            return {**base, "type": "text", "text": {"body": outbound.body}}
        if outbound.kind is OutboundKind.TEMPLATE:
            parameters = [{"type": "text", "text": value} for value in outbound.params]
            return {
                **base,
                "type": "template",
                "template": {
                    "name": outbound.template,
                    "language": {"code": "es"},
                    "components": [{"type": "body", "parameters": parameters}]
                    if parameters
                    else [],
                },
            }
        raise UnsupportedOutbound(f"{outbound.kind.value} messages are not sent by this client")

    def _upload(self, audio: bytes) -> str:
        """Upload a voice message and return Meta's media id. OGG/Opus, the format a
        WhatsApp voice note is."""
        response = self._client.post(
            f"{self._base}/{self._phone_number_id}/media",
            headers=self._auth,
            data={"messaging_product": "whatsapp", "type": "audio/ogg"},
            files={"file": ("voz.ogg", audio, "audio/ogg")},
        )
        response.raise_for_status()
        return str(response.json()["id"])

    def send(self, outbound: Outbound) -> str:
        if outbound.kind is OutboundKind.AUDIO:
            if not outbound.audio:
                raise UnsupportedOutbound("an audio message needs its audio")
            payload: dict[str, Any] = {
                "messaging_product": "whatsapp",
                "to": outbound.to.lstrip("+"),
                "type": "audio",
                "audio": {"id": self._upload(outbound.audio)},
            }
        else:
            payload = self._payload(outbound)
        response = self._client.post(
            f"{self._base}/{self._phone_number_id}/messages", headers=self._auth, json=payload
        )
        response.raise_for_status()
        return str(response.json()["messages"][0]["id"])

    def fetch_media(self, media_id: str) -> tuple[bytes, str]:
        """Download an inbound voice note. The media URL expires in minutes, so it is read
        from the id and fetched at once."""
        meta = self._client.get(f"{self._base}/{media_id}", headers=self._auth)
        meta.raise_for_status()
        info = meta.json()
        body = self._client.get(info["url"], headers=self._auth)
        body.raise_for_status()
        return body.content, str(info.get("mime_type", ""))
