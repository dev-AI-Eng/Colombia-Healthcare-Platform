"""Where a video room comes from, and the one link a message may carry."""

from __future__ import annotations

import dataclasses
import datetime as dt

import pytest
from pydantic import ValidationError

from src.conversation import templates as T
from src.conversation.facts import VerifiedFacts
from src.conversation.validator import MessageKind, validate
from src.core.config import Settings
from src.core.timezones import BOGOTA
from src.telemedicine.provider import FakeVideoProvider, JitsiProvider, provider_from

LINK = "https://panel.clinica.example/telemedicine/join/0b9b1074-752a/Lunes-12_Ab"
FACTS = VerifiedFacts(
    patient_given_name="Ana",
    clinic_name="Clínica Prueba",
    clinic_phone="+576015550101",
    appointment_starts_at=dt.datetime(2027, 2, 3, 9, 0, tzinfo=BOGOTA),
    video_link=LINK,
)


def _settings(**values: object) -> Settings:
    return Settings(_env_file=None, **{"app_env": "local", **values})


def test_a_room_cannot_be_guessed_and_says_nothing_of_the_appointment() -> None:
    provider = JitsiProvider("https://video.clinica.example/")
    one, two = (provider.create_room(reference="cita-1") for _ in range(2))
    assert one.patient_url != two.patient_url
    assert one.patient_url == one.doctor_url  # one room, two people
    assert one.patient_url.startswith("https://video.clinica.example/consulta-")
    assert "cita-1" not in one.patient_url
    # Stored in the clear beside the encrypted address, so it must not open the room.
    assert one.room_id not in one.patient_url


def test_the_placeholder_is_for_development_only() -> None:
    assert isinstance(provider_from(_settings()), FakeVideoProvider)
    # What makes it a real environment, without the secrets one refuses to start without.
    assert provider_from(_settings(allow_real_patient_data=True)) is None
    jitsi = _settings(telemedicine_provider="jitsi", telemedicine_base_url="https://v.example")
    assert isinstance(provider_from(jitsi), JitsiProvider)


@pytest.mark.parametrize("address", ["", "http://v.example", "v.example"])
def test_a_video_server_needs_an_https_address(address: str) -> None:
    with pytest.raises(ValidationError, match="https address"):
        _settings(telemedicine_provider="jitsi", telemedicine_base_url=address)


@pytest.mark.parametrize("template", [T.EMAIL_VIDEO_PATIENT, T.EMAIL_VIDEO_DOCTOR])
def test_the_gate_lets_through_the_recipients_own_link_and_no_other(template: str) -> None:
    text = T.render(template, FACTS)
    assert validate(text, FACTS, MessageKind.VIDEO_LINK).approved
    for other in (
        text.replace("panel.clinica", "panel.otra"),
        text.replace(LINK, LINK[:-3]),
        text.replace(LINK, "el enlace"),
        f"{text} Vea también https://otra.example/",
    ):
        assert not validate(other, FACTS, MessageKind.VIDEO_LINK).approved
    # Nor does a link pass in a message that was given none.
    without = dataclasses.replace(FACTS, video_link=None)
    assert not validate(text, without, MessageKind.REMINDER).approved
