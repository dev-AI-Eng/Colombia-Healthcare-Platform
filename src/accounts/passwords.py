"""Password hashing and the rules a password must meet.

scrypt from the standard library, at a cost OWASP lists as equivalent to its first
recommendation: N=2^15, r=8, p=3, which is 32 MiB and about half a second. The cost is
stored with the hash, so raising it later leaves existing passwords valid.

Hashing runs in its own small pool. On the event loop half a second would stop every other
request; in the shared thread pool a burst of sign-ins would take 32 MiB for each of its
threads. Four at a time bounds it to 128 MiB, and the rest wait.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import os
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import Final

_N: Final = 2**15
_R: Final = 8
_P: Final = 3
_SALT_BYTES: Final = 16
#: OpenSSL refuses to run above this. scrypt needs 128*N*r bytes: 32 MiB at this cost.
_MAX_MEMORY: Final = 64 * 1024 * 1024
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="scrypt")

MIN_LENGTH: Final = 12
MAX_LENGTH: Final = 128
MIN_DISTINCT: Final = 5


def problem_with(password: str, *, email: str) -> str | None:
    """Why this password cannot be used, in Spanish, or None if it can.

    Length and not composition: requiring a digit and a symbol produces `Clinica2026!`.
    """
    if len(password) < MIN_LENGTH:
        return f"La contraseña debe tener al menos {MIN_LENGTH} caracteres."
    if len(password) > MAX_LENGTH:
        return f"La contraseña no puede tener más de {MAX_LENGTH} caracteres."
    if len(set(password)) < MIN_DISTINCT:
        return "La contraseña repite muy pocos caracteres. Use una frase."
    local_part = email.partition("@")[0].casefold()
    if len(local_part) >= 3 and local_part in password.casefold():
        return "La contraseña no puede contener su correo."
    return None


def _derive(password: str, *, salt: bytes, n: int, r: int, p: int) -> bytes:
    # NFKC, so a password typed on a phone and on a Mac is the same password: one sends
    # "ñ" as one character and the other as two.
    text = unicodedata.normalize("NFKC", password).encode("utf-8")
    return hashlib.scrypt(text, salt=salt, n=n, r=r, p=p, maxmem=_MAX_MEMORY, dklen=32)


def _hash(password: str) -> str:
    salt = os.urandom(_SALT_BYTES)
    digest = _derive(password, salt=salt, n=_N, r=_R, p=_P)
    encoded = (base64.b64encode(part).decode("ascii") for part in (salt, digest))
    return "$".join(("scrypt", str(_N), str(_R), str(_P), *encoded))


@cache
def _nobody() -> str:
    """A hash no password matches in practice, compared when there is no account to compare."""
    return _hash(base64.b64encode(os.urandom(32)).decode("ascii"))


def _verify(password: str, stored: str | None) -> bool:
    _scheme, n, r, p, salt, digest = (stored or _nobody()).split("$")
    computed = _derive(password, salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p))
    return hmac.compare_digest(computed, base64.b64decode(digest)) and stored is not None


async def hash_password(password: str) -> str:
    return await asyncio.get_running_loop().run_in_executor(_pool, _hash, password)


async def verify_password(password: str, stored: str | None) -> bool:
    """Whether this is the password. `stored=None` costs the same and is always False,
    so the time an answer takes does not say whether the account exists."""
    return await asyncio.get_running_loop().run_in_executor(_pool, _verify, password, stored)
