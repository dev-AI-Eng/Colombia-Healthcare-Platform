"""How a scanned page is handed to the vision model. No call leaves the machine."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

import pytest

from src.documents.ocr import OpenAIOcr


@pytest.mark.parametrize(
    ("mime_type", "kind"), [("application/pdf", "file"), ("image/png", "image_url")]
)
def test_a_pdf_goes_as_a_file_and_a_picture_as_an_image(mime_type: str, kind: str) -> None:
    asked: list[dict[str, Any]] = []

    def create(**call: Any) -> SimpleNamespace:
        asked.append(call)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="texto"))])

    engine = OpenAIOcr(api_key="unused", model="m")
    engine._client = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    assert engine.extract(b"page", mime_type=mime_type) == "texto"
    part = asked[0]["messages"][0]["content"][1]
    assert part["type"] == kind
    sent = part["file"]["file_data"] if kind == "file" else part["image_url"]["url"]
    assert sent == f"data:{mime_type};base64,{base64.b64encode(b'page').decode()}"
