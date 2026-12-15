"""A tap reads as the number it carries; the Cloud API client speaks Meta's protocol."""

from __future__ import annotations

import datetime as dt
import json

import httpx
import pytest

from src.channels.choices import text_for
from src.channels.cloud import UnsupportedOutbound, WhatsAppCloudProvider
from src.channels.provider import Outbound, OutboundKind
from src.channels.whatsapp import Inbound, InboundKind

SENT = dt.datetime(2026, 12, 14, 9, 0, tzinfo=dt.UTC)


def _inbound(kind: InboundKind, **fields: str | None) -> Inbound:
    return Inbound(message_id="m", sender_phone="+573001112233", kind=kind, sent_at=SENT, **fields)


@pytest.mark.parametrize(
    ("inbound", "expected"),
    [
        (_inbound(InboundKind.TEXT, text="Si, confirmo"), "Si, confirmo"),
        (_inbound(InboundKind.CHOICE, choice_id="offer:3", text="jueves 3"), "3"),
        (_inbound(InboundKind.CHOICE, choice_id="7", text="Cancelar"), "7"),
        (_inbound(InboundKind.CHOICE, choice_id="reminder:confirm", text="Confirmo"), "Confirmo"),
        (_inbound(InboundKind.CHOICE, choice_id="reminder:confirm"), ""),
        (_inbound(InboundKind.AUDIO, media_id="x"), ""),
        (_inbound(InboundKind.OTHER), ""),
    ],
)
def test_what_the_graph_reads_for_each_kind_of_inbound(inbound: Inbound, expected: str) -> None:
    assert text_for(inbound) == expected


def _provider(handler) -> WhatsAppCloudProvider:  # type: ignore[no-untyped-def]
    return WhatsAppCloudProvider(
        access_token="tok",
        phone_number_id="555",
        api_version="v99.0",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_a_text_is_posted_to_the_numbers_messages_endpoint_with_the_bearer_token() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(
            url=str(request.url),
            auth=request.headers["authorization"],
            body=json.loads(request.content),
        )
        return httpx.Response(200, json={"messages": [{"id": "wamid.OUT"}]})

    out = _provider(handler).send(Outbound(to="+573001112233", kind=OutboundKind.TEXT, body="Hola"))

    assert out == "wamid.OUT"
    assert seen["url"] == "https://graph.facebook.com/v99.0/555/messages"
    assert seen["auth"] == "Bearer tok"
    assert seen["body"] == {
        "messaging_product": "whatsapp",
        "to": "573001112233",
        "type": "text",
        "text": {"body": "Hola"},
    }


def test_a_template_carries_its_name_language_and_ordered_parameters() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(body=json.loads(request.content))
        return httpx.Response(200, json={"messages": [{"id": "x"}]})

    _provider(handler).send(
        Outbound(
            to="+57300",
            kind=OutboundKind.TEMPLATE,
            template="recordatorio",
            params=("María", "martes"),
        )
    )

    template = seen["body"]["template"]
    assert (template["name"], template["language"]) == ("recordatorio", {"code": "es"})
    assert template["components"] == [
        {
            "type": "body",
            "parameters": [{"type": "text", "text": "María"}, {"type": "text", "text": "martes"}],
        }
    ]


def test_a_provider_error_raises_and_is_never_reported_as_sent() -> None:
    provider = _provider(lambda request: httpx.Response(400, json={"error": {"message": "bad"}}))

    with pytest.raises(httpx.HTTPStatusError):
        provider.send(Outbound(to="+57300", kind=OutboundKind.TEXT, body="x"))


def test_a_voice_reply_is_uploaded_first_and_then_sent_by_its_media_id() -> None:
    calls: list[tuple[str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, request.content))
        if request.url.path.endswith("/media"):
            return httpx.Response(200, json={"id": "media-9"})
        return httpx.Response(200, json={"messages": [{"id": "wamid.AUDIO"}]})

    out = _provider(handler).send(
        Outbound(to="+57300", kind=OutboundKind.AUDIO, body="x", audio=b"OGGBYTES")
    )

    assert out == "wamid.AUDIO"
    assert [path for path, _ in calls] == ["/v99.0/555/media", "/v99.0/555/messages"]
    assert b"OGGBYTES" in calls[0][1]
    assert json.loads(calls[1][1]) == {
        "messaging_product": "whatsapp",
        "to": "57300",
        "type": "audio",
        "audio": {"id": "media-9"},
    }


def test_an_audio_message_without_audio_is_refused_before_anything_is_posted() -> None:
    posted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        posted.append(request.url.path)
        return httpx.Response(200, json={})

    with pytest.raises(UnsupportedOutbound):
        _provider(handler).send(Outbound(to="+57300", kind=OutboundKind.AUDIO, body="x"))
    assert posted == []


def test_a_voice_note_is_downloaded_through_its_short_lived_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/media-1"):
            return httpx.Response(
                200,
                json={"url": "https://cdn.example/audio", "mime_type": "audio/ogg; codecs=opus"},
            )
        assert request.headers["authorization"] == "Bearer tok"
        return httpx.Response(200, content=b"OGGDATA")

    assert _provider(handler).fetch_media("media-1") == (b"OGGDATA", "audio/ogg; codecs=opus")
