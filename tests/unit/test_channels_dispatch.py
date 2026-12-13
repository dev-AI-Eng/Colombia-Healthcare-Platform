"""Outside the window only templates leave, and a template needs opt-in (M4 exit criterion)."""

from __future__ import annotations

import datetime as dt

import pytest

from src.channels import dispatch
from src.channels.provider import FakeProvider, OutboundKind

NOW = dt.datetime(2026, 12, 14, 9, 0, tzinfo=dt.UTC)
TO = "+573001112233"


def test_free_text_inside_the_window_is_sent() -> None:
    provider = FakeProvider()

    dispatch.send_text(
        provider, to=TO, text="Hola", last_inbound_at=NOW - dt.timedelta(hours=2), now=NOW
    )

    [sent] = provider.sent
    assert (sent.kind, sent.body, sent.to) == (OutboundKind.TEXT, "Hola", TO)


@pytest.mark.parametrize("last", [None, NOW - dt.timedelta(hours=24), NOW - dt.timedelta(days=3)])
def test_free_text_outside_the_window_is_refused_and_nothing_reaches_the_provider(
    last: dt.datetime | None,
) -> None:
    provider = FakeProvider()

    with pytest.raises(dispatch.WindowClosed):
        dispatch.send_text(provider, to=TO, text="Hola", last_inbound_at=last, now=NOW)

    assert provider.sent == []


def test_a_voice_message_follows_the_window_rule_and_keeps_what_was_spoken() -> None:
    provider = FakeProvider()
    inside = NOW - dt.timedelta(minutes=5)

    dispatch.send_audio(
        provider, to=TO, spoken_from="Opción uno", audio=b"ogg", last_inbound_at=inside, now=NOW
    )
    with pytest.raises(dispatch.WindowClosed):
        dispatch.send_audio(
            provider,
            to=TO,
            spoken_from="Opción uno",
            audio=b"ogg",
            last_inbound_at=None,
            now=NOW,
        )

    [sent] = provider.sent
    assert (sent.kind, sent.body, sent.audio) == (OutboundKind.AUDIO, "Opción uno", b"ogg")


def test_a_template_goes_out_with_no_window_when_the_patient_opted_in() -> None:
    provider = FakeProvider()

    dispatch.send_template(
        provider, to=TO, template="recordatorio_cita", params=("María", "martes"), opted_in=True
    )

    [sent] = provider.sent
    assert (sent.kind, sent.template, sent.params) == (
        OutboundKind.TEMPLATE,
        "recordatorio_cita",
        ("María", "martes"),
    )


def test_a_template_without_opt_in_is_refused() -> None:
    provider = FakeProvider()

    with pytest.raises(dispatch.NoOptIn):
        dispatch.send_template(
            provider, to=TO, template="recordatorio_cita", params=(), opted_in=False
        )

    assert provider.sent == []
