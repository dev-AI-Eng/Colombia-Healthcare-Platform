"""The OCR engine: a protocol, the default adapter, and a fake for tests.

The plan defers the OCR provider to this milestone's technical spike, so the
engine is pluggable behind `OcrEngine` exactly as the speech engines are behind
their protocols. The default `OpenAIOcr` reuses the already-installed `openai`
SDK against a vision model, so no new dependency is added; a clinic that wants a
local engine (e.g. Tesseract) implements the same protocol instead.

Reading a document through a model is a disclosure of patient data: the caller
(`service.run_ocr`) audits it against the patient, with the engine's model name,
exactly as the voice path audits a transcription.

The accuracy exit criterion (a threshold on a representative sample of printed
clinic records) is not something this module can assert: it needs the client's
chosen provider, an agreed threshold, and real records, which rule 7 keeps out
until the compliance gate is signed. What this module guarantees is the pipeline
around the engine, not the engine's score.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from src.core.config import Settings

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionContentPartParam

#: What the engine is told to do. Verbatim extraction, Spanish documents.
_PROMPT = (
    "Extrae literalmente todo el texto de este documento escaneado, conservando "
    "los saltos de línea. No interpretes ni resumas; devuelve solo el texto."
)


class OcrEngine(Protocol):
    """Reads the text off a scanned page."""

    model: str

    def extract(self, image: bytes, *, mime_type: str) -> str:
        """Return the text found in the image. Raises on a provider failure."""
        ...


class OpenAIOcr:
    """The default engine: a vision model through the OpenAI-compatible SDK."""

    def __init__(self, *, api_key: str, model: str, base_url: str | None = None) -> None:
        from openai import OpenAI

        self._client = OpenAI(
            api_key=api_key, base_url=base_url or None, timeout=60.0, max_retries=1
        )
        self.model = model

    def extract(self, image: bytes, *, mime_type: str) -> str:
        data_url = f"data:{mime_type};base64,{base64.b64encode(image).decode('ascii')}"
        # Chat Completions takes a PDF as a file and refuses it as an image. The name is ours:
        # the clinic's own may hold the patient's.
        page: ChatCompletionContentPartParam = (
            {"type": "file", "file": {"filename": "documento.pdf", "file_data": data_url}}
            if mime_type == "application/pdf"
            else {"type": "image_url", "image_url": {"url": data_url}}
        )
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _PROMPT},
                        page,
                    ],
                }
            ],
            temperature=0,
        )
        return completion.choices[0].message.content or ""


@dataclass
class FakeOcr:
    """Returns a fixed text and records the images it was asked to read (tests)."""

    text: str = ""
    model: str = "fake-ocr"
    seen: list[tuple[bytes, str]] = field(default_factory=list)

    def extract(self, image: bytes, *, mime_type: str) -> str:
        self.seen.append((image, mime_type))
        return self.text


def engine_from(settings: Settings) -> OpenAIOcr | None:
    """The configured engine, or None: no key or model means OCR is not available."""
    key = settings.document_ocr_api_key.get_secret_value()
    if not (key and settings.document_ocr_model):
        return None
    return OpenAIOcr(
        api_key=key, model=settings.document_ocr_model, base_url=settings.document_ocr_base_url
    )
