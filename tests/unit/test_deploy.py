"""The parts of deploy/ with a decision in them. The whole of it is tried by rehearse.sh."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import shlex
import shutil
import ssl
import subprocess
import uuid
from pathlib import Path
from types import ModuleType

import pytest
from cryptography import x509

from src.accounts.manage import _parser

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def setup() -> ModuleType:
    spec = importlib.util.spec_from_file_location("setup_volumes", ROOT / "deploy/setup_volumes.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _all(setup: ModuleType) -> dict[str, str]:
    names = {name for _, needed, used in setup.SECRETS.values() for name in (*needed, *used)}
    return {name: f"value of {name}" for name in names}


@pytest.fixture(autouse=True)
def _no_other_accounts(setup: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only root can give a file away, and these tests are not run by root."""
    monkeypatch.setattr(setup, "_give", lambda path, owner, mode: None)


def test_each_service_gets_its_own_secrets_and_no_other(setup: ModuleType, tmp_path: Path) -> None:
    setup.write_secrets(tmp_path, _all(setup))
    held = {
        folder.name: {file.name for file in folder.iterdir()}
        for folder in (tmp_path / "secrets").iterdir()
    }
    # The account that owns the tables: the server that has it, and the step that uses it.
    assert {name for name, files in held.items() if "postgres_password" in files} == {
        "db",
        "migrate",
    }
    # Where the copies go: nobody who faces the network can delete them.
    assert {name for name, files in held.items() if "rclone_config" in files} == {"backup"}
    # What reads a patient's data out of a copy is never beside the copies.
    assert not {"phi_encryption_key", "audit_chain_key"} & (held["backup"] | held["db"])
    assert (tmp_path / "secrets/api/app_db_password").read_text() == "value of app_db_password"


def test_a_secret_taken_out_of_the_manager_leaves_the_server(
    setup: ModuleType, tmp_path: Path
) -> None:
    secrets = _all(setup)
    setup.write_secrets(tmp_path, secrets)
    del secrets["openai_api_key"]
    setup.write_secrets(tmp_path, secrets)
    assert not (tmp_path / "secrets/api/openai_api_key").exists()


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("not json s3cret", "JSON object"),
        ('["s3cret"]', "JSON object"),
        ('{"APP_DB_PASSWORD": 5}', "JSON object"),
        ('{"APP_DB_PASSWRD": "s3cret"}', "app_db_passwrd"),
        ('{"APP_DB_PASSWORD": "s3cret", "AUDIT_CHAIN_KEY": ""}', "audit_chain_key"),
    ],
)
def test_a_mistake_stops_before_writing_and_is_named_without_the_value(
    setup: ModuleType, text: str, said: str
) -> None:
    with pytest.raises(SystemExit) as refused:
        setup.read_secrets(text)
    assert said in str(refused.value)
    assert "s3cret" not in str(refused.value)


def test_the_names_are_the_settings_that_the_application_reads(setup: ModuleType) -> None:
    from src.core.config import Settings

    of_the_servers = {"backup_db_password", "rclone_config"}
    assert set(_all(setup)) - of_the_servers <= set(Settings.model_fields)


def test_certificates_are_valid_strictly_and_only_for_their_service(
    setup: ModuleType, tmp_path: Path
) -> None:
    assert setup.write_certificates(tmp_path, renew=False)
    certs = tmp_path / "certs"
    authority = x509.load_pem_x509_certificate((certs / "ca/ca.pem").read_bytes())
    for service in ("db", "api", "web"):
        certificate = x509.load_pem_x509_certificate((certs / service / "server.pem").read_bytes())
        certificate.verify_directly_issued_by(authority)
        basic = certificate.extensions.get_extension_for_class(x509.BasicConstraints).value
        assert not basic.ca, "it could sign others"
        names = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        assert names.get_values_for_type(x509.DNSName) == [service, "localhost"]
        # The pair fits, and OpenSSL reads both.
        ssl.create_default_context().load_cert_chain(
            certs / service / "server.pem", certs / service / "server.key"
        )
    # What signs is not left anywhere.
    assert not any("ca" in path.stem and path.suffix == ".key" for path in certs.rglob("*"))

    before = (certs / "api/server.pem").read_bytes()
    assert not setup.write_certificates(tmp_path, renew=False)
    assert (certs / "api/server.pem").read_bytes() == before
    assert setup.write_certificates(tmp_path, renew=True)
    assert (certs / "api/server.pem").read_bytes() != before


def _bash(script: str, *args: str, **more: object) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if bash is None or "system32" in bash.lower():
        bash = r"C:\Program Files\Git\bin\bash.exe"
    if not Path(bash).exists():
        pytest.skip("no bash here")
    return subprocess.run(  # noqa: S603
        [bash, script, *args], capture_output=True, text=True, cwd=ROOT, timeout=30, **more
    )


def test_old_copies_go_and_the_calendar_of_copies_stays() -> None:
    """A year and a half of hourly copies: 24 hours, 30 days and 12 months remain."""
    now = dt.datetime(2026, 12, 24, 13, 10)
    taken = [now - dt.timedelta(hours=hours) for hours in range(24 * 550)]
    names = {f"clinic-{moment:%Y%m%dT%H%M%S}Z.dump.age": moment for moment in taken}
    ran = _bash("deploy/postgres/backup.sh", "expired", input="\n".join([*names, "notes.txt"]))
    assert ran.returncode == 0, ran.stderr
    expired = set(ran.stdout.split())
    assert "notes.txt" not in expired
    kept = sorted((moment for name, moment in names.items() if name not in expired), reverse=True)
    assert kept[:24] == taken[:24]
    assert len({moment.date() for moment in kept if moment > now - dt.timedelta(days=30)}) == 30
    assert len({(moment.year, moment.month) for moment in kept}) == 12
    assert len(kept) <= 24 + 30 + 12


@pytest.mark.parametrize(
    "asked",
    [
        "",
        "compose exec db psql",
        "api latest",
        "api " + "a" * 39,
        "api " + "a" * 40 + "; id",
        "api " + "a" * 40 + "\nid",
        "status extra",
        "rollback db",
        "seed",
    ],
)
def test_the_pipelines_key_does_what_it_is_for_and_nothing_else(asked: str) -> None:
    import os

    ran = _bash("deploy/ssh-command.sh", env={**os.environ, "SSH_ORIGINAL_COMMAND": asked})
    assert ran.returncode == 2
    assert "Only:" in ran.stderr


def test_every_setting_of_the_server_is_explained_in_the_example() -> None:
    """A variable of compose.yml without a default has to be in the file people copy."""
    compose = (ROOT / "deploy/compose.yml").read_text(encoding="utf-8")
    example = (ROOT / "deploy/settings.env.example").read_text(encoding="utf-8")
    offered = set(re.findall(r"^([A-Z_]+)=", example, re.M))
    required = set(re.findall(r"\$\{([A-Z_]+):\?", compose))
    assert required <= offered
    known = set(re.findall(r"\$\{([A-Z_]+)", compose))
    assert offered - known == {"SECRETS_COMMAND"}


def test_the_monitor_understands_what_the_backup_job_writes(tmp_path: Path) -> None:
    """The two are different programs in different languages with one file between them."""
    from src.workers.monitor import _backup_problem

    script = (ROOT / "deploy/postgres/backup.sh").read_text(encoding="utf-8")
    line = re.search(r"printf '(\{.*\})\\n'", script)
    stamp = re.search(r'\$\(date -u \+(\S+)\)" "\$1"', script)
    assert line is not None and stamp is not None
    form = stamp[1].replace("%F", "%Y-%m-%d").replace("%T", "%H:%M:%S")
    now = dt.datetime.now(dt.UTC)
    for ok, copied, wrong in (
        ("true", "true", False),
        ("true", "false", True),
        ("false", "false", True),
    ):
        written = line[1] % (now.strftime(form), ok, copied, "a", 5)
        assert json.loads(written)["bytes"] == 5
        file = tmp_path / "backup.json"
        file.write_text(written, encoding="utf-8")
        assert (_backup_problem(file, now) is not None) is wrong


def test_the_runbooks_account_commands_are_real() -> None:
    runbook = (ROOT / "deploy/RUNBOOK.md").read_text(encoding="utf-8").replace("\\\n", " ")
    commands = re.findall(r"^\s*deploy/deploy\.sh .*src\.accounts\.manage (.+)$", runbook, re.M)
    assert len(commands) >= 5
    for command in commands:
        filled = command.replace("ID", str(uuid.UUID(int=1)))
        _parser().parse_args(shlex.split(filled))  # exits, and fails here, on a wrong one


def test_every_known_flaw_is_let_through_only_until_a_date() -> None:
    for name in (".trivyignore", ".trivyignore.caddy"):
        lines = (ROOT / "deploy" / name).read_text(encoding="utf-8").splitlines()
        entries = [line for line in lines if line and not line.startswith("#")]
        assert entries
        for entry in entries:
            assert re.fullmatch(r"CVE-\d{4}-\d+ exp:\d{4}-\d{2}-\d{2}", entry), entry
