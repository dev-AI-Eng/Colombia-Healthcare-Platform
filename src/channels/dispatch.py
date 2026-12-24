"""The outbound gate that is the provider's rule, not ours (ADR-06, ADR-19).

Two refusals, both raised rather than worked around:

- **Free text and voice need an open window.** Outside 24 hours since the
  patient's last message, only an approved template may be sent. Sending anyway
  is not a degraded success, it is a provider error after we told the patient
  something would arrive, so it is refused here before the provider is called.
- **A template needs the patient's opt-in on this channel.** Consent is recorded
  per channel before any business-initiated message goes out.

This module decides nothing about *what* is sent: the text it carries has already
passed the safety gate (rule 1). It only checks *whether* it may leave now.

Every send to a patient goes through `deliver`, which is also where a message a provider did
not take is counted for the monitoring.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Callable

from src.channels.provider import Outbound, OutboundKind, Provider
from src.channels.window import window_open
from src.core.ops import Signal, signal_apart


class NotAllowed(Exception):
    """The send was refused before the provider was called."""


class WindowClosed(NotAllowed):
    pass


class NoOptIn(NotAllowed):
    pass


async def deliver[**P](send: Callable[P, str], *args: P.args, **kwargs: P.kwargs) -> str:
    """Run one blocking send in a worker thread; it raises whatever the send raises.

    A failure is counted in a transaction of its own: a reply leaves after its turn has
    committed, and a sweep that fails later would take the count of this failure with it.
    `NotAllowed` is not counted, because there the provider was never asked.
    """
    try:
        return await asyncio.to_thread(send, *args, **kwargs)
    except NotAllowed:
        raise
    except Exception:
        await signal_apart(Signal.SEND_FAILED)
        raise


def send_text(
    provider: Provider,
    *,
    to: str,
    text: str,
    last_inbound_at: dt.datetime | None,
    now: dt.datetime,
) -> str:
    if not window_open(last_inbound_at, now):
        raise WindowClosed("free text only inside the 24-hour window; use a template")
    return provider.send(Outbound(to=to, kind=OutboundKind.TEXT, body=text))


def send_audio(
    provider: Provider,
    *,
    to: str,
    spoken_from: str,
    audio: bytes,
    last_inbound_at: dt.datetime | None,
    now: dt.datetime,
) -> str:
    """A voice message is free-form, so it follows the same window rule as text."""
    if not window_open(last_inbound_at, now):
        raise WindowClosed("a voice message is free-form: only inside the 24-hour window")
    return provider.send(Outbound(to=to, kind=OutboundKind.AUDIO, body=spoken_from, audio=audio))


def send_template(
    provider: Provider,
    *,
    to: str,
    template: str,
    params: tuple[str, ...],
    opted_in: bool,
) -> str:
    if not opted_in:
        raise NoOptIn("no opt-in recorded for this channel; a template may not be sent")
    return provider.send(
        Outbound(to=to, kind=OutboundKind.TEMPLATE, template=template, params=params)
    )
