"""The speech adapter reads what Whisper reports; the email sender checks whom it talks to."""

from __future__ import annotations

import math
import smtplib
import ssl
from email.message import EmailMessage
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from pydantic import SecretStr

from src.channels import email, speech
from src.core.config import Settings


def _segment(no_speech: float, logprob: float) -> SimpleNamespace:
    return SimpleNamespace(no_speech_prob=no_speech, avg_logprob=logprob)


@pytest.mark.parametrize(
    ("mime", "name"),
    [
        ("audio/ogg; codecs=opus", "voice.ogg"),
        ("AUDIO/OGG", "voice.ogg"),
        ("audio/mpeg", "voice.mp3"),
        ("audio/mp4", "voice.m4a"),
    ],
)
def test_a_readable_format_gets_the_file_name_the_endpoint_recognises(mime: str, name: str) -> None:
    assert speech.file_name(mime) == name


@pytest.mark.parametrize("mime", ["audio/aac", "audio/amr", "", "text/plain"])
def test_a_format_whisper_does_not_read_is_refused_not_converted(mime: str) -> None:
    with pytest.raises(speech.UnsupportedAudio):
        speech.file_name(mime)


def test_the_transcript_carries_duration_speech_and_the_mean_segment_confidence() -> None:
    result = SimpleNamespace(
        text=" Sí, confirmo ",
        duration=1.8,
        segments=[_segment(0.9, -0.1), _segment(0.1, -0.3)],
    )

    transcript = speech.transcript_of(result)

    assert transcript.text == " Sí, confirmo "
    assert transcript.duration_seconds == 1.8
    # One segment more likely speech than silence is enough to call it speech.
    assert transcript.speech_detected is True
    assert transcript.confidence == pytest.approx(math.exp(-0.2))


def test_segments_that_are_all_more_likely_silence_are_not_speech() -> None:
    result = SimpleNamespace(text="Gracias.", duration=2.0, segments=[_segment(0.8, -0.2)])

    assert speech.transcript_of(result).speech_detected is False


def test_an_answer_without_segments_has_no_confidence_rather_than_a_made_up_one() -> None:
    assert speech.transcript_of(SimpleNamespace(text="hola", duration=1.0)).confidence is None
    empty = speech.transcript_of(SimpleNamespace(text="", duration=None, segments=None))
    assert (empty.speech_detected, empty.duration_seconds) == (False, 0.0)


def test_no_speech_engine_is_built_without_a_key_and_a_model() -> None:
    # `_env_file=None`: a developer's .env with a real speech key would otherwise
    # supply the half this test leaves out.
    assert (
        speech.transcriber_from(Settings(_env_file=None, speech_to_text_model="whisper-1")) is None
    )
    assert (
        speech.transcriber_from(Settings(_env_file=None, speech_to_text_api_key=SecretStr("k")))
        is None
    )
    assert (
        speech.synthesizer_from(Settings(_env_file=None, text_to_speech_api_key=SecretStr("k")))
        is None
    )

    built = speech.transcriber_from(
        Settings(
            _env_file=None, speech_to_text_api_key=SecretStr("k"), speech_to_text_model="whisper-1"
        )
    )
    assert built is not None and built.model == "whisper-1"


class FakeSmtp:
    """Stands in for `smtplib.SMTP`; records the conversation instead of having it."""

    sessions: ClassVar[list[FakeSmtp]] = []

    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.address = (host, port)
        self.tls: ssl.SSLContext | None = None
        self.login_as: tuple[str, str] | None = None
        self.sent: list[EmailMessage] = []
        FakeSmtp.sessions.append(self)

    def __enter__(self) -> FakeSmtp:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def starttls(self, *, context: ssl.SSLContext | None = None) -> None:
        self.tls = context

    def login(self, user: str, password: str) -> None:
        self.login_as = (user, password)

    def send_message(self, message: EmailMessage) -> None:
        self.sent.append(message)


@pytest.fixture
def smtp(monkeypatch: pytest.MonkeyPatch) -> type[FakeSmtp]:
    FakeSmtp.sessions = []
    monkeypatch.setattr(smtplib, "SMTP", FakeSmtp)
    return FakeSmtp


def test_an_email_is_sent_over_a_certificate_checked_connection(smtp: type[FakeSmtp]) -> None:
    sender = email.SmtpSender(
        host="smtp.example", port=587, sender="citas@clinica.example", username="u", password="p"
    )

    message_id = sender.send_text(
        to="paciente@example.com", text="Le recordamos su cita.", subject="Recordatorio de su cita"
    )

    [session] = smtp.sessions
    assert session.address == ("smtp.example", 587)
    # Without a verifying context smtplib encrypts to whoever answers.
    assert session.tls is not None
    assert session.tls.verify_mode is ssl.CERT_REQUIRED and session.tls.check_hostname
    assert session.login_as == ("u", "p")
    [message] = session.sent
    assert message["To"] == "paciente@example.com"
    assert message["From"] == "citas@clinica.example"
    assert message["Subject"] == "Recordatorio de su cita"
    assert message["Message-ID"] == message_id
    assert message.get_content().strip() == "Le recordamos su cita."


def test_a_refused_address_is_not_in_the_error(
    smtp: type[FakeSmtp], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The callers log the whole error, and smtplib's own quotes the address."""

    def refuse(self: FakeSmtp, message: EmailMessage) -> None:
        raise smtplib.SMTPRecipientsRefused({"ana@example.com": (550, b"no such ana@example.com")})

    monkeypatch.setattr(smtp, "send_message", refuse)
    sender = email.SmtpSender(host="smtp.example", port=587, sender="citas@clinica.example")
    with pytest.raises(ConnectionError, match="550") as caught:
        sender.send_text(to="ana@example.com", text="Hola")
    assert "ana@" not in str(caught.value)
    assert caught.value.__suppress_context__  # nor in the traceback that is logged with it


def test_no_email_sender_without_a_host_and_a_from_address() -> None:
    assert email.from_settings(Settings(smtp_host="smtp.example")) is None
    assert email.from_settings(Settings(smtp_from="citas@clinica.example")) is None
    assert (
        email.from_settings(Settings(smtp_host="smtp.example", smtp_from="citas@clinica.example"))
        is not None
    )
