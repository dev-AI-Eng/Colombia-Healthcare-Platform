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
        raise UnsupportedOutbound(f"{outbound.kind.value} messages are not sent by this client yet")

    def send(self, outbound: Outbound) -> str:
        response = self._client.post(
            f"{self._base}/{self._phone_number_id}/messages",
            headers=self._auth,
            json=self._payload(outbound),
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
