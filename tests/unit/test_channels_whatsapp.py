"""The WhatsApp webhook: nothing is parsed before the signature is verified."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest

from src.channels.whatsapp import Inbound, InboundKind, parse, verify_signature

SECRET = "an-app-secret-for-tests"


def _sign(body: bytes, secret: str = SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _payload(*messages: dict) -> dict:
    return {"entry": [{"changes": [{"value": {"messages": list(messages)}}]}]}


BASE = {"id": "wamid.A", "from": "573001112233", "timestamp": "1797240000"}


def test_a_correct_signature_is_accepted() -> None:
    body = b'{"a": 1}'
    assert verify_signature(body, _sign(body), SECRET) is True


@pytest.mark.parametrize(
    "header",
    [None, "", "sha256=", "sha1=abc", "abc", "sha256=" + "0" * 64],
)
def test_a_missing_or_wrong_signature_is_refused(header: str | None) -> None:
    assert verify_signature(b'{"a": 1}', header, SECRET) is False


def test_a_body_changed_after_signing_is_refused() -> None:
    assert verify_signature(b'{"a": 2}', _sign(b'{"a": 1}'), SECRET) is False


def test_no_secret_configured_refuses_everything() -> None:
    body = b"{}"
    assert verify_signature(body, _sign(body, ""), "") is False


def test_a_text_message_becomes_an_inbound_with_a_plus_on_the_number() -> None:
    [one] = parse(_payload({**BASE, "type": "text", "text": {"body": "Si, confirmo"}}))
    assert one.kind is InboundKind.TEXT
    assert one.sender_phone == "+573001112233"
    assert one.text == "Si, confirmo"
    assert one.message_id == "wamid.A"
    assert one.sent_at.tzinfo is not None


def test_a_voice_note_carries_its_media_id_and_type() -> None:
    audio = {"id": "media-1", "mime_type": "audio/ogg; codecs=opus", "voice": True}
    [one] = parse(_payload({**BASE, "type": "audio", "audio": audio}))
    assert (one.kind, one.media_id, one.mime_type) == (
        InboundKind.AUDIO,
        "media-1",
        "audio/ogg; codecs=opus",
    )
    assert one.text is None


def test_a_tapped_button_and_a_tapped_row_carry_the_id_we_attached() -> None:
    button = {
        "type": "button_reply",
        "button_reply": {"id": "reminder:cancel", "title": "No podré"},
    }
    row = {"type": "list_reply", "list_reply": {"id": "offer:3", "title": "jueves 3"}}
    one, two = parse(
        _payload(
            {**BASE, "id": "1", "type": "interactive", "interactive": button},
            {**BASE, "id": "2", "type": "interactive", "interactive": row},
        )
    )
    assert (one.kind, one.choice_id) == (InboundKind.CHOICE, "reminder:cancel")
    assert (two.kind, two.choice_id) == (InboundKind.CHOICE, "offer:3")


def test_an_image_is_other_and_a_status_is_not_a_message() -> None:
    payload = _payload({**BASE, "type": "image", "image": {"id": "x"}})
    payload["entry"][0]["changes"].append({"value": {"statuses": [{"id": "s", "status": "read"}]}})
    [one] = parse(payload)
    assert one.kind is InboundKind.OTHER


@pytest.mark.parametrize(
    "message",
    [
        {"id": "x", "from": "abc", "timestamp": "1", "type": "text", "text": {"body": "hi"}},
        {"id": "x", "from": "5730", "timestamp": "soon", "type": "text", "text": {"body": "hi"}},
        {"from": "5730", "timestamp": "1", "type": "text", "text": {"body": "hi"}},
        {"id": "x", "from": "5730", "timestamp": "1", "type": "text", "text": {"body": 7}},
    ],
)
def test_malformed_messages_never_reach_the_pipeline_as_text(message: dict) -> None:
    result = parse(_payload(message))
    assert all(isinstance(r, Inbound) and r.text is None for r in result)


@pytest.mark.parametrize(
    "payload", [{}, {"entry": None}, {"entry": [None]}, {"entry": [{"changes": [None]}]}]
)
def test_an_empty_or_odd_payload_yields_nothing(payload: dict) -> None:
    assert parse(payload) == []


def test_a_redelivered_payload_parses_to_the_same_ids() -> None:
    body = json.loads(json.dumps(_payload({**BASE, "type": "text", "text": {"body": "1"}})))
    assert [m.message_id for m in parse(body)] == [m.message_id for m in parse(body)]
