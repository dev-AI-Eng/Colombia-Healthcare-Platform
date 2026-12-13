"""The messaging provider, as the rest of the system sees it (ADR-06).

A port, not an integration: the dispatcher and the graph talk to this protocol,
the WhatsApp Cloud API client implements it, and every test uses `FakeProvider`
(§6: tests never call a live provider). Swapping provider, or adding SMS and
email behind the same shape, touches nothing above this line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol


class OutboundKind(StrEnum):
    TEXT = "text"
    TEMPLATE = "template"
    AUDIO = "audio"


@dataclass(frozen=True)
class Outbound:
    #: E.164 with the "+".
    to: str
    kind: OutboundKind
    #: The text, for TEXT. For AUDIO, the text the voice was made from, kept so the
    #: audit log records what was spoken.
    body: str | None = None
    template: str | None = None
    #: Template variables, in order.
    params: tuple[str, ...] = ()
    #: The voice message, as OGG/Opus bytes, for AUDIO.
    audio: bytes | None = None


class Provider(Protocol):
    def send(self, outbound: Outbound) -> str:
        """Send it and return the provider's message id. Raises on failure."""
        ...

    def fetch_media(self, media_id: str) -> tuple[bytes, str]:
        """Download an inbound voice note: (bytes, mime type)."""
        ...


@dataclass
class FakeProvider:
    """Records what would have been sent. Never touches the network."""

    sent: list[Outbound] = field(default_factory=list)
    media: dict[str, tuple[bytes, str]] = field(default_factory=dict)

    def send(self, outbound: Outbound) -> str:
        self.sent.append(outbound)
        return f"fake-{len(self.sent)}"

    def fetch_media(self, media_id: str) -> tuple[bytes, str]:
        return self.media[media_id]
