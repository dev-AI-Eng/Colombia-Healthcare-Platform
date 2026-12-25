"""The video provider: a protocol, and a deterministic fake that is the default.

The plan defers the video provider to this milestone's technical spike, so the
provider is pluggable behind `VideoProvider` exactly as the OCR engine and the
speech engines are behind theirs. There is no real default: a commercial room
provider needs the client's chosen vendor and credentials. Until one is wired
up, `FakeVideoProvider` mints deterministic placeholder URLs so the rest of the
feature -- the session lifecycle and the time-boxed join links, which are ours,
not the provider's -- works and is testable without any patient data leaving the
machine.

Swapping in a real provider is a `provider_from` change, not a rewrite: the
session service only needs a `Room` back, and our own join route holds the time
box regardless of which provider minted the room.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Protocol

from src.core.config import Settings


@dataclass(frozen=True, slots=True)
class Room:
    """A provider meeting: its id and the two side-specific join URLs."""

    room_id: str
    patient_url: str
    doctor_url: str


class VideoProvider(Protocol):
    """Mints a video room for one consultation."""

    name: str

    def create_room(self, *, reference: str) -> Room:
        """Return a room for this appointment reference. Raises on a provider failure."""
        ...


@dataclass
class FakeVideoProvider:
    """Deterministic placeholder rooms for development and tests (no real vendor)."""

    name: str = "fake"
    base: str = "https://video.example"
    #: The references it was asked to mint rooms for.
    seen: list[str] = field(default_factory=list)

    def create_room(self, *, reference: str) -> Room:
        self.seen.append(reference)
        room_id = hashlib.sha256(reference.encode()).hexdigest()[:16]
        return Room(
            room_id=room_id,
            patient_url=f"{self.base}/{room_id}?role=patient",
            doctor_url=f"{self.base}/{room_id}?role=doctor",
        )


def provider_from(settings: Settings) -> VideoProvider:
    """The configured provider, or the fake when the spike's vendor is not wired up yet."""
    # A real provider adapter is added here when the client picks the vendor; its
    # credentials come from settings, like every other provider. Until then the
    # fake keeps the lifecycle and the join links working end to end.
    _ = settings.telemedicine_provider
    return FakeVideoProvider()
