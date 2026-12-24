"""The monitoring: what raises an alarm, who is told, and how often."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import psycopg
import pytest
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit import check as audit_check
from src.audit.context import AccessAction, AuditContext
from src.audit.service import Access, record_access, verify_chain
from src.channels import email
from src.core.config import Settings
from src.core.db import dispose_engine
from src.core.ops import OpsEvent, Signal
from src.scheduling import jobs
from src.workers import monitor

NOW = dt.datetime.now(dt.UTC)
MINUTE = dt.timedelta(minutes=1)
HOUR = dt.timedelta(hours=1)
DAY = dt.timedelta(days=1)


class Mailbox:
    """Stands in for the SMTP sender, and can be told to refuse."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.broken = False

    def send_text(self, *, to: str, text: str, subject: str = "") -> str:
        assert to == "quien-lo-administra@example.com"
        if self.broken:
            raise OSError("no route to host")
        self.sent.append((subject, text))
        return "id"


@pytest.fixture
async def mailbox(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, owner_connection: psycopg.Connection
) -> AsyncIterator[Mailbox]:
    await jobs.ensure_jobs_schema(settings)
    # Procrastinate's triggers name its tables without a schema.
    owner_connection.execute("SET search_path TO jobs")
    owner_connection.execute("DELETE FROM jobs.procrastinate_jobs")
    box = Mailbox()
    monkeypatch.setattr(email, "from_settings", lambda _: box)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(used=10, total=100))
    yield box
    await dispose_engine()


@pytest.fixture
def watched(settings: Settings, mailbox: Mailbox) -> Settings:
    return settings.model_copy(
        update={
            "alert_email_to": "quien-lo-administra@example.com",
            "audit_anchor_dir": "",
            "backup_status_file": "",
            "heartbeat_url": "",
            "app_env": "ci",
        }
    )


async def _happened(
    session: AsyncSession, name: Signal, times: int, *, ago: dt.timedelta = MINUTE
) -> None:
    rows = [{"name": name.value, "occurred_at": NOW - ago}] * times
    await session.execute(insert(OpsEvent), rows)
    await session.commit()


async def _failing(settings: Settings, *, now: dt.datetime = NOW) -> list[str]:
    return list(await monitor.run_once(settings, now=now))


async def test_a_quiet_system_raises_no_alarm(watched: Settings, mailbox: Mailbox) -> None:
    assert await _failing(watched) == []
    assert mailbox.sent == []


@pytest.mark.parametrize(
    ("check", "events", "alarm"),
    [
        ("evaluator", {Signal.EVALUATOR_REJECTION: 7, Signal.EVALUATOR_APPROVAL: 13}, True),
        ("evaluator", {Signal.EVALUATOR_REJECTION: 6, Signal.EVALUATOR_APPROVAL: 14}, False),
        # Too few to say anything about.
        ("evaluator", {Signal.EVALUATOR_REJECTION: 19}, False),
        ("voice", {Signal.VOICE_UNCERTAIN: 6, Signal.VOICE_UNDERSTOOD: 4}, True),
        ("voice", {Signal.VOICE_UNCERTAIN: 5, Signal.VOICE_UNDERSTOOD: 5}, False),
        ("voice", {Signal.VOICE_UNCERTAIN: 9}, False),
        ("sends", {Signal.SEND_FAILED: 3}, True),
        ("sends", {Signal.SEND_FAILED: 2}, False),
        ("errors", {Signal.UNHANDLED_ERROR: 5}, True),
        ("errors", {Signal.UNHANDLED_ERROR: 4}, False),
    ],
)
async def test_what_the_system_counts_raises_an_alarm(
    session: AsyncSession, watched: Settings, check: str, events: dict[Signal, int], alarm: bool
) -> None:
    for name, times in events.items():
        await _happened(session, name, times)
    assert await _failing(watched) == ([check] if alarm else [])


async def test_what_is_over_no_longer_counts(session: AsyncSession, watched: Settings) -> None:
    await _happened(session, Signal.SEND_FAILED, 9, ago=HOUR + MINUTE)
    await _happened(session, Signal.UNHANDLED_ERROR, 9, ago=HOUR + MINUTE)
    await _happened(session, Signal.EVALUATOR_REJECTION, 30, ago=DAY + MINUTE)
    await _happened(session, Signal.VOICE_UNCERTAIN, 30, ago=DAY + MINUTE)
    assert await _failing(watched) == []


def _job(owner: psycopg.Connection, status: str, *, scheduled: dt.datetime | None) -> int:
    row = owner.execute(
        "INSERT INTO jobs.procrastinate_jobs (queue_name, task_name, status, scheduled_at)"
        " VALUES ('outbound', 'outbound.send', %s, %s) RETURNING id",
        (status, scheduled),
    ).fetchone()
    assert row is not None
    return int(row[0])


async def test_a_worker_that_is_stuck_or_failing_raises_an_alarm(
    owner_connection: psycopg.Connection, watched: Settings
) -> None:
    _job(owner_connection, "todo", scheduled=NOW - 14 * MINUTE)
    _job(owner_connection, "succeeded", scheduled=NOW - DAY)
    # Put in the queue with no time of its own: waiting since then.
    waiting = _job(owner_connection, "todo", scheduled=None)
    assert await _failing(watched) == []

    # The trigger dated the event with the clock of the database; this moves it back.
    owner_connection.execute(
        "UPDATE jobs.procrastinate_events SET at = %s WHERE job_id = %s",
        (NOW - 16 * MINUTE, waiting),
    )
    late = await monitor.run_once(watched, now=NOW)
    assert late["queue"].startswith("1 tarea(s) llevan más de 15 minutos")

    owner_connection.execute("DELETE FROM jobs.procrastinate_jobs")
    failed = _job(owner_connection, "failed", scheduled=None)
    owner_connection.execute(
        "INSERT INTO jobs.procrastinate_events (job_id, type, at) VALUES (%s, 'failed', %s)",
        (failed, NOW - HOUR),
    )
    assert (await monitor.run_once(watched, now=NOW))["queue"].startswith("1 tarea(s) fallaron")
    assert await _failing(watched, now=NOW + DAY) == []


@pytest.mark.parametrize(
    ("left", "says"),
    [
        ({"finished_at": NOW - HOUR, "ok": True, "copied": True}, None),
        ({"finished_at": NOW - HOUR, "ok": True}, None),
        ({"finished_at": NOW - 4 * HOUR, "ok": True}, "La última copia terminó"),
        ({"finished_at": NOW - HOUR, "ok": False}, "falló"),
        ({"finished_at": NOW - HOUR, "ok": True, "copied": False}, "fuera del servidor"),
        ({"finished_at": "ayer", "ok": True}, "No hay registro"),
        # Without a zone it cannot be compared with anything.
        ({"finished_at": "2026-12-24T10:00:00", "ok": True}, "No hay registro"),
        ({"ok": True}, "No hay registro"),
        (["no", "es", "un", "registro"], "No hay registro"),
        (None, "No hay registro"),
    ],
)
async def test_a_backup_that_is_not_there_raises_an_alarm(
    watched: Settings, tmp_path: Path, left: Any, says: str | None
) -> None:
    file = tmp_path / "status.json"
    if left is not None:
        file.write_text(json.dumps(left, default=lambda at: at.isoformat()), encoding="utf-8")
    failing = await monitor.run_once(
        watched.model_copy(update={"backup_status_file": str(file)}), now=NOW
    )
    assert list(failing) == ([] if says is None else ["backup"])
    assert says is None or says in failing["backup"]


async def test_a_full_disk_raises_an_alarm(
    watched: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(used=85, total=100))
    assert await _failing(watched) == []
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(used=86, total=100))
    assert await _failing(watched) == ["disk"]


async def test_an_alarm_is_mailed_when_it_starts_once_a_day_and_when_it_ends(
    session: AsyncSession, watched: Settings, mailbox: Mailbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    def disk(used: int) -> None:
        monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(used=used, total=100))

    async def subjects(now: dt.datetime) -> list[str]:
        mailbox.sent.clear()
        await monitor.run_once(watched, now=now)
        return [subject for subject, _ in mailbox.sent]

    disk(90)
    assert await subjects(NOW) == ["Alerta (ci): El disco se está llenando"]
    [(_, body)] = mailbox.sent
    assert "El disco del servidor está al 90%." in body
    assert "deploy/RUNBOOK.md" in body
    assert await subjects(NOW + 5 * MINUTE) == []
    assert await subjects(NOW + DAY) == ["Alerta (ci): El disco se está llenando"]
    assert await subjects(NOW + DAY + 5 * MINUTE) == []
    disk(50)
    assert await subjects(NOW + DAY + 10 * MINUTE) == ["Resuelto (ci): El disco se está llenando"]
    assert await subjects(NOW + DAY + 15 * MINUTE) == []
    disk(90)
    assert await subjects(NOW + DAY + 20 * MINUTE) == ["Alerta (ci): El disco se está llenando"]


async def test_a_mail_that_did_not_go_out_is_tried_again_and_the_heartbeat_stops(
    watched: Settings, mailbox: Mailbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An alarm nobody can be told about is told by silence: the outside service writes when
    the calls stop."""
    calls: list[str] = []

    async def called(self: object, url: str) -> httpx.Response:
        calls.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", called)
    beating = watched.model_copy(update={"heartbeat_url": "https://latido.example/abc"})

    await monitor.run_once(beating, now=NOW)
    assert calls == ["https://latido.example/abc"]

    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(used=90, total=100))
    mailbox.broken = True
    await monitor.run_once(beating, now=NOW + 5 * MINUTE)
    assert len(calls) == 1

    mailbox.broken = False
    await monitor.run_once(beating, now=NOW + 10 * MINUTE)
    assert [subject for subject, _ in mailbox.sent] == ["Alerta (ci): El disco se está llenando"]
    assert len(calls) == 2

    # The end of an alarm is news too: the row waits until it could be sent.
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(used=10, total=100))
    mailbox.broken = True
    await monitor.run_once(beating, now=NOW + 15 * MINUTE)
    mailbox.broken = False
    await monitor.run_once(beating, now=NOW + 20 * MINUTE)
    assert mailbox.sent[-1][0] == "Resuelto (ci): El disco se está llenando"


async def test_the_audit_log_is_anchored_outside_the_database_every_hour_it_grows(
    session: AsyncSession, watched: Settings, staff_context: AuditContext, tmp_path: Path
) -> None:
    keeping = watched.model_copy(update={"audit_anchor_dir": str(tmp_path / "anchors")})
    # Anchors carry the real time, which `NOW` is minutes behind in a long run.
    start = dt.datetime.now(dt.UTC)

    async def grow() -> None:
        await record_access(session, AccessAction.READ, Access(resource="patient_list"))
        await session.commit()

    def anchors() -> int:
        return len(list((tmp_path / "anchors").glob("anchor-*.json")))

    await monitor.run_once(keeping, now=start)
    assert anchors() == 0, "there was nothing to witness"
    await grow()
    await monitor.run_once(keeping, now=start)
    assert anchors() == 1
    await grow()
    await monitor.run_once(keeping, now=start + 5 * MINUTE)
    assert anchors() == 1, "less than an hour later"
    await monitor.run_once(keeping, now=start + HOUR)
    assert anchors() == 2
    await monitor.run_once(keeping, now=start + 2 * HOUR)
    assert anchors() == 2, "the log did not grow"
    checked = await verify_chain(session, anchor_dir=tmp_path / "anchors")
    assert (checked.intact, checked.external_anchors) == (True, 2)

    # The command an auditor runs, on the log as it is and on one rewritten from the start.
    assert await audit_check.check(tmp_path / "anchors") == 0
    first = min((tmp_path / "anchors").iterdir())
    first.write_text(first.read_text().replace('"row_hash": "', '"row_hash": "00'))
    assert await audit_check.check(tmp_path / "anchors") == 1


@pytest.fixture
async def anchored(
    session: AsyncSession, watched: Settings, staff_context: AuditContext, tmp_path: Path
) -> tuple[Settings, Path]:
    """A log of three entries, the last one witnessed outside."""
    folder = tmp_path / "anchors"
    keeping = watched.model_copy(update={"audit_anchor_dir": str(folder)})
    for _ in range(3):
        await record_access(session, AccessAction.READ, Access(resource="patient_list"))
    await session.commit()
    assert await _failing(keeping) == []
    assert len(list(folder.iterdir())) == 1, "the anchor, and nothing left of writing it"
    return keeping, folder


async def test_entries_removed_after_the_anchor_saw_them_raise_an_alarm_that_stays(
    session: AsyncSession,
    anchored: tuple[Settings, Path],
    owner_connection: psycopg.Connection,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In the database's own copy of the anchors as well: whoever removes entries can."""
    keeping, folder = anchored
    with owner_connection.transaction():
        owner_connection.execute("SET LOCAL session_replication_role = replica")
        owner_connection.execute("DELETE FROM audit.chain_anchor")
        owner_connection.execute(
            "DELETE FROM audit.access_log WHERE id = (SELECT max(id) FROM audit.access_log)"
        )
    assert await _failing(keeping) == ["anchor"]
    # Growing again does not hide it, nor is a newer anchor left over it.
    await record_access(session, AccessAction.READ, Access(resource="patient_list"))
    await session.commit()
    assert await _failing(keeping, now=NOW + 2 * HOUR) == ["anchor"]
    assert len(list(folder.iterdir())) == 1
    assert await audit_check.check(folder) == 1
    assert "REWRITTEN" in capsys.readouterr().out


async def test_a_restored_copy_is_told_apart_from_a_rewritten_log(
    session: AsyncSession, anchored: tuple[Settings, Path]
) -> None:
    """A copy ends before what the newest anchor saw, and agrees with every one before."""
    _, folder = anchored
    [seen] = folder.iterdir()
    later = json.loads(seen.read_text()) | {"entry_id": 10**9, "row_hash": "ab"}
    (folder / f"anchor-{10**9:012d}-{99:012d}.json").write_text(json.dumps(later))
    found = await verify_chain(session, anchor_dir=folder)
    assert (found.ends_before_id, found.rewritten_at_id, found.truncated_after_id) == (
        10**9,
        None,
        None,
    )
    assert not found.intact


async def test_a_damaged_anchor_is_an_alarm_and_the_other_checks_go_on(
    session: AsyncSession, anchored: tuple[Settings, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    keeping, folder = anchored
    [seen] = folder.iterdir()
    seen.write_text('{"entry_id": 3, "row_')
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(used=90, total=100))
    assert sorted(await _failing(keeping)) == ["anchor", "disk"]
    assert await audit_check.check(folder) == 1


async def test_an_audit_log_that_is_not_being_anchored_raises_an_alarm(
    session: AsyncSession, watched: Settings, staff_context: AuditContext, tmp_path: Path
) -> None:
    """The directory cannot be written: its name is taken by a file."""
    (tmp_path / "anchors").write_text("", encoding="utf-8")
    keeping = watched.model_copy(update={"audit_anchor_dir": str(tmp_path / "anchors")})
    assert await _failing(keeping) == []
    await record_access(session, AccessAction.READ, Access(resource="patient_list"))
    await session.commit()
    assert await _failing(keeping) == ["anchor"]


async def test_old_counts_are_forgotten(
    session: AsyncSession, watched: Settings, owner_connection: psycopg.Connection
) -> None:
    await _happened(session, Signal.SEND_FAILED, 1, ago=31 * DAY)
    await _happened(session, Signal.SEND_FAILED, 1, ago=29 * DAY)
    await monitor.run_once(watched, now=NOW)
    assert owner_connection.execute("SELECT count(*) FROM ops.events").fetchone() == (1,)
