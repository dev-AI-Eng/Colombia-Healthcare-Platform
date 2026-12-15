"""Speech to text and text to speech, through any OpenAI-compatible endpoint (ADR-07, M4).

The two adapters behind `voice.Transcriber` and `Synthesizer`. One protocol, because it
is served by every candidate the measurement chooses between (research note of 13
December): OpenAI, Whisper on Groq, and self-hosted servers such as faster-whisper or
Kokoro, which keep the audio on our own machine. Which one is used is configuration
(`Settings.speech_to_text_*`, `text_to_speech_*`); with none configured, voice notes are
answered with "not understood", which asks the patient to write, and no voice reply is made.

The transcriber asks for `verbose_json` because that is where the duration and the
per-segment confidence come from, and `voice.interpret` needs both to refuse a guess.
Whisper-family models return it; `gpt-4o-transcribe` does not, and is not usable here.

Synchronous, like the WhatsApp client: callers run it in a worker thread.
"""

from __future__ import annotations

import math
from typing import Any, Final, Protocol

from src.conversation.voice import Transcript
from src.core.config import Settings

#: What a WhatsApp voice note may arrive as, and the file name the endpoint needs to
#: recognise it. AAC and AMR are WhatsApp formats Whisper does not read: refused, and the
#: patient is asked to write, rather than converted with a tool this project does not ship.
FORMATS: Final[dict[str, str]] = {
    "audio/ogg": "ogg",
    "audio/opus": "ogg",
    "audio/mpeg": "mp3",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/wav": "wav",
    "audio/webm": "webm",
}

#: Whisper's own default: a segment more likely silence than speech is not speech.
NO_SPEECH_PROBABILITY: Final = 0.6


class UnsupportedAudio(Exception):
    """A format the endpoint cannot read."""


def file_name(mime_type: str) -> str:
    """`voice.<ext>` for a mime type such as "audio/ogg; codecs=opus"."""
    base = mime_type.split(";", 1)[0].strip().lower()
    extension = FORMATS.get(base)
    if extension is None:
        raise UnsupportedAudio(f"{base or 'unknown'} is not a format the transcriber reads")
    return f"voice.{extension}"


def transcript_of(result: Any) -> Transcript:
    """A `Transcript` from a `verbose_json` answer.

    Speech is detected when any segment is more likely speech than silence. Confidence is
    the geometric mean of the segments' token probabilities, `exp(mean(avg_logprob))`,
    which is how Whisper's own decoder judges a segment.
    """
    segments = list(getattr(result, "segments", None) or [])
    text = str(getattr(result, "text", "") or "")
    if segments:
        speech = any(s.no_speech_prob < NO_SPEECH_PROBABILITY for s in segments)
        confidence: float | None = math.exp(sum(s.avg_logprob for s in segments) / len(segments))
    else:
        speech, confidence = bool(text.strip()), None
    return Transcript(
        text=text,
        duration_seconds=float(getattr(result, "duration", 0.0) or 0.0),
        speech_detected=speech,
        confidence=confidence,
    )


class OpenAITranscriber:
    def __init__(self, *, api_key: str, model: str, base_url: str | None = None) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=20.0)
        self.model = model

    def transcribe(self, audio: bytes, *, mime_type: str) -> Transcript:
        result = self._client.audio.transcriptions.create(
            model=self.model,
            file=(file_name(mime_type), audio, mime_type.split(";", 1)[0]),
            language="es",
            response_format="verbose_json",
        )
        return transcript_of(result)


class Synthesizer(Protocol):
    """Text to a voice message: OGG/Opus bytes, the format WhatsApp plays as a voice note."""

    model: str

    def synthesize(self, text: str) -> bytes: ...


class OpenAISynthesizer:
    def __init__(
        self, *, api_key: str, model: str, voice: str, base_url: str | None = None
    ) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=20.0)
        self.model, self._voice = model, voice

    def synthesize(self, text: str) -> bytes:
        response = self._client.audio.speech.create(
            model=self.model, voice=self._voice, input=text, response_format="opus"
        )
        return response.content


def transcriber_from(settings: Settings) -> OpenAITranscriber | None:
    """The configured transcriber, or None: no key or no model means voice notes are not read."""
    key = settings.speech_to_text_api_key.get_secret_value()
    if not (key and settings.speech_to_text_model):
        return None
    return OpenAITranscriber(
        api_key=key, model=settings.speech_to_text_model, base_url=settings.speech_to_text_base_url
    )


def synthesizer_from(settings: Settings) -> OpenAISynthesizer | None:
    """The configured synthesizer, or None: no voice replies are made."""
    key = settings.text_to_speech_api_key.get_secret_value()
    if not (key and settings.text_to_speech_model and settings.text_to_speech_voice):
        return None
    return OpenAISynthesizer(
        api_key=key,
        model=settings.text_to_speech_model,
        voice=settings.text_to_speech_voice,
        base_url=settings.text_to_speech_base_url,
    )
