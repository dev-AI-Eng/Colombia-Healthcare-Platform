"""The second factor: the six-digit code of an authenticator app (RFC 6238).

SHA-1, six digits and thirty seconds, because those are the values every authenticator app
implements; several ignore the parameters that would ask for others.
"""

from __future__ import annotations

import base64
import hmac
import os
from datetime import datetime
from typing import Final

import segno
from cryptography.hazmat.primitives.hashes import SHA1
from cryptography.hazmat.primitives.twofactor.totp import TOTP

_STEP_SECONDS: Final = 30
_SECRET_BYTES: Final = 20
#: What the app shows above the code.
ISSUER: Final = "SOTA"


def new_secret() -> str:
    """A fresh secret in base32, the form a person can type when the camera fails."""
    return base64.b32encode(os.urandom(_SECRET_BYTES)).decode("ascii")


def _totp(secret: str) -> TOTP:
    # S303: SHA-1 inside HMAC is what RFC 6238 specifies and what the apps compute.
    return TOTP(base64.b32decode(secret), 6, SHA1(), _STEP_SECONDS)  # noqa: S303


def qr_data_uri(secret: str, *, account: str) -> str:
    """The QR code an authenticator app scans, as an SVG data URI.

    On white whatever the page's theme: many phone cameras do not read an inverted code.
    """
    uri = _totp(secret).get_provisioning_uri(account, ISSUER)
    return str(segno.make_qr(uri).svg_data_uri(scale=5, light="#fff"))


def matching_step(secret: str, code: str, *, at: datetime, last_step: int | None) -> int | None:
    """The thirty-second step this code belongs to, or None if it is not valid now.

    One step either side is accepted, for a phone whose clock is a little off. A step at or
    before the last one used is not: a code read over somebody's shoulder is worth nothing
    once its owner has used it.
    """
    current = int(at.timestamp()) // _STEP_SECONDS
    totp = _totp(secret)
    for step in (current - 1, current, current + 1):
        if last_step is not None and step <= last_step:
            continue
        if hmac.compare_digest(totp.generate(step * _STEP_SECONDS), code.encode("utf-8")):
            return step
    return None
