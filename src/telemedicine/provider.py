"""Who hosts the video room: a protocol, a Jitsi Meet server, and a placeholder for development.

The plan leaves the vendor to the client (M9's technical spike). `JitsiProvider` needs no
account and no library: on a Jitsi Meet server a room is its address, so an unguessable name is
a room. Point `TELEMEDICINE_BASE_URL` at a server the clinic runs or contracts, with "secure
domain" on so that only the doctor opens a room; a public one would put the consultation on a
third party's computers. Another vendor implements the same protocol: the session service only
needs a `Room` back, and our own join route holds the time box whoever hosts it.

The placeholder exists only on a developer's machine and in CI. Elsewhere no provider means no
session, and staff are told so, rather than a link that opens nothing.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field
from typing import Final, Protocol

from src.core.config import Settings

#: The placeholder's name, stored with its sessions: the screen warns about them and the
#: worker never e-mails them.
FAKE: Final = "fake"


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


class JitsiProvider:
    """A room on a Jitsi Meet server: `https://server/room-name`, the same for both sides."""

    name = "jitsi"

    def __init__(self, base_url: str) -> None:
        self._base = base_url.rstrip("/")

    def create_room(self, *, reference: str) -> Room:
        # Whoever knows the name can knock, so it is random and says nothing of the
        # appointment. The id beside the encrypted address is only a fingerprint of it.
        room = f"consulta-{secrets.token_hex(20)}"
        url = f"{self._base}/{room}"
        return Room(hashlib.sha256(room.encode()).hexdigest()[:16], url, url)


@dataclass
class FakeVideoProvider:
    """Deterministic placeholder rooms for development and tests (no real vendor)."""

    name: str = FAKE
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


def provider_from(settings: Settings) -> VideoProvider | None:
    """The configured provider; without one, the placeholder in development and None elsewhere."""
    if settings.telemedicine_provider == "jitsi":
        return JitsiProvider(settings.telemedicine_base_url)
    return FakeVideoProvider() if settings.synthetic_data_mode else None
