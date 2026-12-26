"""Fill the volumes the containers start from: secrets, certificates and folders to write in.

    secrets-manager-command | python setup_volumes.py [--renew-certificates]

Runs as root in a container of its own with no network (`setup` in compose.yml), because it
is the only step that needs to give files to other accounts. Standard input is one JSON
object, `{"NAME": "value"}`, from the secrets manager (deploy.sh). Each service gets a
folder with one file per secret it uses and no other, readable by its own account only.

Prints what it did and never a value.
"""

from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import json
import os
import sys
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

APP = 10001  # Dockerfile
POSTGRES = 999  # the official image, for the server and for the backup job
NODE = 1000  # the official image, for the dashboard
CADDY = 10002  # compose.yml

#: What the settings refuse to start without in staging and production.
_SETTINGS = ("app_db_password", "phi_encryption_key", "phi_blind_index_key", "audit_chain_key")

#: Service: its account, the secrets it cannot run without, and the ones it uses if there.
SECRETS: dict[str, tuple[int, tuple[str, ...], tuple[str, ...]]] = {
    "db": (POSTGRES, ("postgres_password", "backup_db_password"), ()),
    "backup": (POSTGRES, ("backup_db_password",), ("rclone_config",)),
    # The only one with the owner's password.
    "migrate": (APP, ("postgres_password", *_SETTINGS), ()),
    "api": (
        APP,
        _SETTINGS,
        (
            "openai_api_key",
            "groq_api_key",
            "whatsapp_app_secret",
            "whatsapp_verify_token",
            "whatsapp_access_token",
            "speech_to_text_api_key",
            "text_to_speech_api_key",
            "document_ocr_api_key",
        ),
    ),
    "worker": (APP, _SETTINGS, ("whatsapp_access_token", "smtp_password")),
}

#: Folders a service writes in, and its account.
WRITABLE = {"anchors": APP, "status": POSTGRES, "backups": POSTGRES, "caddy": CADDY}

#: The services that answer over TLS inside the server, and their account.
CERTIFICATES = {"db": POSTGRES, "api": APP, "web": NODE}
_TEN_YEARS = dt.timedelta(days=3650)


def _write(path: Path, content: bytes, owner: int, mode: int) -> None:
    """Whole or not at all, and never readable by anybody else on the way."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f".{path.name}.new")
    fresh.unlink(missing_ok=True)
    with os.fdopen(os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(content)
    _give(fresh, owner, mode)
    fresh.replace(path)


def _give(path: Path, owner: int, mode: int) -> None:
    if hasattr(os, "chown"):
        os.chown(path, owner, owner)
    path.chmod(mode)


def read_secrets(text: str) -> dict[str, str]:
    """The object, checked before anything is written. Never quotes what it refuses."""
    try:
        values = json.loads(text)
    except ValueError:
        raise SystemExit("The secrets command did not print a JSON object.") from None
    if not isinstance(values, dict) or not all(isinstance(value, str) for value in values.values()):
        raise SystemExit('The secrets must be one JSON object of texts: {"NAME": "value"}.')
    secrets = {name.lower(): value for name, value in values.items() if value}

    known = {name for _, needed, used in SECRETS.values() for name in (*needed, *used)}
    if unknown := sorted(set(secrets) - known):
        raise SystemExit(f"Nothing uses these secrets, so one is misspelt: {', '.join(unknown)}")
    needed = {name for _, required, _ in SECRETS.values() for name in required}
    if missing := sorted(needed - set(secrets)):
        raise SystemExit(f"These secrets are missing: {', '.join(missing)}")
    return secrets


def write_secrets(root: Path, secrets: dict[str, str]) -> None:
    for service, (owner, needed, used) in SECRETS.items():
        folder = root / "secrets" / service
        folder.mkdir(parents=True, exist_ok=True)
        _give(folder, owner, 0o500)
        wanted = {name for name in (*needed, *used) if name in secrets}
        for old in folder.iterdir():
            if old.name not in wanted:
                old.unlink()
        for name in sorted(wanted):
            _write(folder / name, secrets[name].encode(), owner, 0o400)
        print(f"secrets for {service}: {', '.join(sorted(wanted))}")


def _certificate(
    subject: str,
    key: ec.EllipticCurvePrivateKey,
    issuer: x509.Name,
    issuer_key: ec.EllipticCurvePrivateKey,
    now: dt.datetime,
    extensions: list[tuple[x509.ExtensionType, bool]],
) -> bytes:
    builder = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + _TEN_YEARS)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()), False
        )
    )
    for extension, critical in extensions:
        builder = builder.add_extension(extension, critical)
    return builder.sign(issuer_key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)


def _usage(*, authority: bool) -> x509.KeyUsage:
    return x509.KeyUsage(
        digital_signature=not authority,
        key_cert_sign=authority,
        crl_sign=authority,
        content_commitment=False,
        key_encipherment=False,
        data_encipherment=False,
        key_agreement=False,
        encipher_only=False,
        decipher_only=False,
    )


def write_certificates(root: Path, *, renew: bool) -> bool:
    """One authority for this server's own services. False when they are already there.

    Its key is never written: it signs these three certificates and is gone, so nobody can
    make a fourth. Renewing makes a new authority, and every service has to start again.
    """
    folder = root / "certs"
    if (folder / "web" / "server.key").exists() and not renew:
        return False
    now = dt.datetime.now(dt.UTC)
    authority_key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "clinic internal")])
    authority = _certificate(
        "clinic internal",
        authority_key,
        name,
        authority_key,
        now,
        [
            (x509.BasicConstraints(ca=True, path_length=0), True),
            (_usage(authority=True), True),
        ],
    )
    # `web` last: its key is what says that all of them were written.
    for service, owner in CERTIFICATES.items():
        key = ec.generate_private_key(ec.SECP256R1())
        names = x509.SubjectAlternativeName(
            [
                x509.DNSName(service),
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
            ]
        )
        certificate = _certificate(
            service,
            key,
            name,
            authority_key,
            now,
            [
                (x509.BasicConstraints(ca=False, path_length=None), True),
                (_usage(authority=False), True),
                (x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False),
                (names, False),
            ],
        )
        private = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        _write(folder / service / "ca.pem", authority, owner, 0o444)
        _write(folder / service / "server.pem", certificate, owner, 0o444)
        _write(folder / service / "server.key", private, owner, 0o400)
    # For the services that only check: the worker, the migrations, the backup, the proxy.
    _write(folder / "ca" / "ca.pem", authority, 0, 0o444)
    print("certificates: made")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("/volumes"))
    parser.add_argument("--renew-certificates", action="store_true")
    args = parser.parse_args(argv)

    secrets = read_secrets(sys.stdin.read())
    write_secrets(args.root, secrets)
    write_certificates(args.root, renew=args.renew_certificates)
    for name, owner in WRITABLE.items():
        folder = args.root / name
        folder.mkdir(parents=True, exist_ok=True)
        _give(folder, owner, 0o755 if name in ("anchors", "status") else 0o700)
    for folder in (args.root / "certs").iterdir():
        _give(folder, CERTIFICATES.get(folder.name, 0), 0o555)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
