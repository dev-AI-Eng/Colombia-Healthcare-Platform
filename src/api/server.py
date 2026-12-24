"""Run the API under uvicorn.

    python main.py                 a developer's machine: provisions, migrates, seeds, serves
    python -m src.api.server       a deployed container: serves, and nothing else

The second one is why this is a command. A deployed API holds only the runtime account's
password; creating the database and migrating it need the owner's, and are a separate step.

psycopg's async mode cannot run on a ProactorEventLoop, which is what uvicorn's
default loop setting creates on Windows. Passing `asyncio:SelectorEventLoop` as
the loop makes uvicorn use a selector loop on every platform, including in the
child process started by `--reload`. On Linux and macOS the default loop is
already a selector loop, so behaviour there does not change.

In synthetic-data mode `serve` refuses to bind anywhere but the loopback interface. That
mode is a developer's machine: it serves the API's documentation, accepts a session cookie
over plain http, and holds the first account's activation link in its console. It is a
refusal rather than a warning because a warning is exactly what gets missed.
"""

from __future__ import annotations

import argparse
import ipaddress

import uvicorn

from src.core.config import get_settings

APP_FACTORY = "src.api.app:create_app"
# uvicorn imports a custom loop setting as a loop factory (uvicorn >= 0.36).
LOOP_FACTORY = "asyncio:SelectorEventLoop"


class UnsafeBindError(RuntimeError):
    """Raised when the requested bind address would publish a developer's API."""


def _is_loopback(host: str) -> bool:
    """True for an address reachable only from this machine.

    A hostname that is not an IP literal cannot be resolved to a single
    interface here, so only "localhost" is accepted by name.
    """
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_bind_address(host: str) -> None:
    """Refuse a bind address that would publish a developer's API to a network."""
    if get_settings().synthetic_data_mode and not _is_loopback(host):
        raise UnsafeBindError(
            f"Refusing to bind {host}: APP_ENV is local or ci, which is a developer's machine, "
            "so the API may be served on the loopback interface only. Use --host 127.0.0.1, or "
            "set APP_ENV=staging for a server."
        )


def serve(host: str = "127.0.0.1", port: int = 8000, *, reload: bool = False) -> None:
    check_bind_address(host)
    settings = get_settings()
    uvicorn.run(
        APP_FACTORY,
        factory=True,
        host=host,
        port=port,
        reload=reload,
        loop=LOOP_FACTORY,
        proxy_headers=True,
        forwarded_allow_ips=settings.forwarded_allow_ips,
        # uvicorn's access log writes the query string, and a search for a patient is one:
        # a phone, a document number or a name.
        access_log=settings.synthetic_data_mode,
        ssl_certfile=settings.api_tls_cert or None,
        ssl_keyfile=settings.api_tls_key or None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.api.server", description="Serve the API. Does not touch the schema."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    serve(host=args.host, port=args.port)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through `main`
    raise SystemExit(main())
