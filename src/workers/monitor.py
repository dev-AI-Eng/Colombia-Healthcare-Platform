"""Watches the running system and writes to whoever runs it when something stops working.

    python -m src.workers.monitor     # one pass, printed; the worker makes one every 5 minutes

Each check answers in words what is wrong, or nothing. One that answers is an alarm: a row in
`ops.alerts` from the run that first saw it until a run sees it pass. A mail goes to
`ALERT_EMAIL_TO` when it starts, once a day while it lasts, and when it is over. The mail says
what is failing and since when; nothing about a clinic or a patient is known here.

What cannot be told by mail is told by silence. Every run ends by calling `HEARTBEAT_URL`, an
address of an outside service that writes when the calls stop: because the worker died, or
because this run has an alarm and the mail did not go out.

It also leaves an anchor of the audit log outside the database once an hour, and checks that
somebody is still doing it.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Final

import httpx
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.audit.models import AccessLogEntry
from src.audit.service import anchor_chain, write_external_anchor
from src.channels import email
from src.core.config import Settings, get_settings
from src.core.db import configure_event_loop_policy, dispose_engine, get_sessionmaker
from src.core.logging import configure_logging, get_logger
from src.core.ops import OpsAlert, OpsEvent, Signal
from src.core.timezones import BOGOTA

log = get_logger(__name__)

KEEP_EVENTS: Final = dt.timedelta(days=30)
#: How often an alarm that goes on is written about again.
REMIND_AFTER: Final = dt.timedelta(days=1)

#: A job runs within seconds of being due; a quarter of an hour late, the worker is stuck.
LATE_JOB: Final = dt.timedelta(minutes=15)
#: Backups and anchors are hourly. Three hours is two of them missed.
MISSED_TWICE: Final = dt.timedelta(hours=3)
#: A little under an hour, so a run every 5 minutes takes it each hour and not each 65 minutes.
ANCHOR_EVERY: Final = dt.timedelta(minutes=57)
DISK_SHARE: Final = 0.85


async def _count(session: AsyncSession, name: Signal, since: dt.datetime) -> int:
    counted = await session.scalar(
        select(func.count())
        .select_from(OpsEvent)
        .where(OpsEvent.name == name.value, OpsEvent.occurred_at > since)
    )
    return counted or 0


async def _queue(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    late, failed = (
        await session.execute(
            text(
                """
                SELECT
                  (SELECT count(*) FROM jobs.procrastinate_jobs AS job
                    WHERE job.status = 'todo' AND :due > coalesce(job.scheduled_at,
                      (SELECT min(event.at) FROM jobs.procrastinate_events AS event
                        WHERE event.job_id = job.id))),
                  (SELECT count(DISTINCT job_id) FROM jobs.procrastinate_events
                    WHERE type = 'failed' AND at > :yesterday)
                """
            ),
            {"due": now - LATE_JOB, "yesterday": now - dt.timedelta(days=1)},
        )
    ).one()
    said = []
    if late:
        said.append(f"{late} tarea(s) llevan más de 15 minutos esperando su turno.")
    if failed:
        said.append(f"{failed} tarea(s) fallaron en las últimas 24 horas.")
    return " ".join(said) or None


async def _evaluator(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    since = now - dt.timedelta(hours=24)
    refused = await _count(session, Signal.EVALUATOR_REJECTION, since)
    judged = refused + await _count(session, Signal.EVALUATOR_APPROVAL, since)
    if judged < 20 or refused <= 0.3 * judged:
        return None
    return f"Rechazó {refused} de {judged} mensajes en las últimas 24 horas (o no respondió)."


async def _voice(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    since = now - dt.timedelta(hours=24)
    uncertain = await _count(session, Signal.VOICE_UNCERTAIN, since)
    heard = uncertain + await _count(session, Signal.VOICE_UNDERSTOOD, since)
    if heard < 10 or uncertain <= 0.5 * heard:
        return None
    return f"{uncertain} de {heard} notas de voz no se pudieron entender en las últimas 24 horas."


async def _sends(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    failed = await _count(session, Signal.SEND_FAILED, now - dt.timedelta(hours=1))
    return f"{failed} mensajes no salieron en la última hora." if failed >= 3 else None


async def _errors(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    errors = await _count(session, Signal.UNHANDLED_ERROR, now - dt.timedelta(hours=1))
    return f"{errors} errores inesperados en la última hora." if errors >= 5 else None


async def _backup(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    file = settings.backup_status_file
    return _backup_problem(Path(file), now) if file else None


def _backup_problem(file: Path, now: dt.datetime) -> str | None:
    """Reads what the backup job leaves after each run (deploy/postgres/backup.sh)."""
    try:
        status = json.loads(file.read_text(encoding="utf-8"))
        finished = dt.datetime.fromisoformat(status["finished_at"])
        age = now - finished
    except (OSError, ValueError, KeyError, TypeError):
        return "No hay registro de ninguna copia terminada."
    if age > MISSED_TWICE:
        return f"La última copia terminó el {_local(finished)}."
    if status.get("ok") is not True:
        return f"La copia del {_local(finished)} falló."
    if status.get("copied") is False:
        return f"La copia del {_local(finished)} no se pudo llevar fuera del servidor."
    return None


async def _disk(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    usage = shutil.disk_usage("/")
    share = usage.used / usage.total
    return f"El disco del servidor está al {share:.0%}." if share > DISK_SHARE else None


def _newest_anchor(directory: Path) -> tuple[int, str, dt.datetime] | None:
    """The last entry anchored outside the database, its hash, and when. File names sort in
    that order."""
    files = sorted(directory.glob("anchor-*.json"))
    if not files:
        return None
    content = json.loads(files[-1].read_text(encoding="utf-8"))
    taken = dt.datetime.fromisoformat(content["anchored_at"])
    return int(content["entry_id"]), str(content["row_hash"]), taken


async def _contradicted(session: AsyncSession, settings: Settings) -> int | None:
    """The entry the newest anchor witnessed, if the log does not have it as it was. The whole
    log is checked by `python -m src.audit.check`; this is cheap enough for every run."""
    newest = _newest_anchor(Path(settings.audit_anchor_dir)) if settings.audit_anchor_dir else None
    if newest is None:
        return None
    entry_id, witnessed, _ = newest
    row_hash = await session.scalar(
        select(AccessLogEntry.row_hash).where(AccessLogEntry.id == entry_id)
    )
    return entry_id if row_hash is None or row_hash.hex() != witnessed else None


async def _unwitnessed(session: AsyncSession, settings: Settings, now: dt.datetime) -> dt.timedelta:
    """How long the newest entries of the audit log have had no anchor. Zero when they have
    one, or when no directory is configured to leave it in."""
    tip = await session.scalar(select(func.max(AccessLogEntry.id)))
    if not settings.audit_anchor_dir or tip is None:
        return dt.timedelta(0)
    newest = _newest_anchor(Path(settings.audit_anchor_dir))
    if newest is None:
        return dt.timedelta.max
    entry_id, _, taken = newest
    return now - taken if tip > entry_id else dt.timedelta(0)


async def _anchor(session: AsyncSession, settings: Settings, now: dt.datetime) -> str | None:
    if entry_id := await _contradicted(session, settings):
        return (
            f"La bitácora ya no tiene el registro {entry_id} como lo vio una constancia externa: "
            "alguien borró o cambió registros."
        )
    if await _unwitnessed(session, settings, now) <= MISSED_TWICE:
        return None
    return "La bitácora de accesos lleva más de 3 horas sin dejar constancia externa."


type Check = Callable[[AsyncSession, Settings, dt.datetime], Awaitable[str | None]]

#: Every check by the name its alarm is kept under, with what the mail calls it.
#: deploy/RUNBOOK.md says what to do about each.
CHECKS: Final[dict[str, tuple[str, Check]]] = {
    "queue": ("Las tareas automáticas están atrasadas o fallan", _queue),
    "evaluator": ("El evaluador rechaza demasiados mensajes", _evaluator),
    "voice": ("Las notas de voz no se están entendiendo", _voice),
    "sends": ("Hay mensajes que no salen", _sends),
    "errors": ("El sistema está fallando", _errors),
    "backup": ("La copia de seguridad no está al día", _backup),
    "disk": ("El disco se está llenando", _disk),
    "anchor": ("La constancia externa de la bitácora falta o no coincide", _anchor),
}


def _local(moment: dt.datetime) -> str:
    return moment.astimezone(BOGOTA).strftime("%d/%m/%Y %H:%M")


def _mail(settings: Settings, sounding: list[OpsAlert], over: list[OpsAlert]) -> tuple[str, str]:
    """The subject and the text."""
    titles = [CHECKS[alert.name][0] for alert in sounding or over]
    lines = []
    if sounding:
        lines += ["Necesita atención:", ""]
        for alert in sounding:
            lines += [f"- {CHECKS[alert.name][0]} (desde el {_local(alert.since)})."]
            lines += [f"  {alert.detail}", ""]
    if over:
        lines += ["Ya se resolvió:", ""]
        lines += [f"- {CHECKS[alert.name][0]} (desde el {_local(alert.since)})." for alert in over]
        lines += [""]
    lines += ["Qué hacer en cada caso está en deploy/RUNBOOK.md, sección Alertas."]
    kind = "Alerta" if sounding else "Resuelto"
    return f"{kind} ({settings.app_env}): {'; '.join(titles)}", "\n".join(lines)


async def _send(settings: Settings, sounding: list[OpsAlert], over: list[OpsAlert]) -> bool:
    """Whether the mail went out. A failure is logged: the next run tries again."""
    sender = email.from_settings(settings)
    if not settings.alert_email_to or sender is None:
        return False
    subject, body = _mail(settings, sounding, over)
    try:
        await asyncio.to_thread(
            sender.send_text, to=settings.alert_email_to, text=body, subject=subject
        )
    except Exception as error:
        log.error("monitor.mail_failed", error_type=type(error).__name__)
        return False
    return True


async def _leave_anchor(settings: Settings, now: dt.datetime) -> None:
    """Anchor the audit log outside the database, once an hour while it grows. Not over a
    contradiction: a newer anchor would end the alarm about it."""
    try:
        async with get_sessionmaker()() as session, session.begin():
            if await _contradicted(session, settings) or (
                await _unwitnessed(session, settings, now) < ANCHOR_EVERY
            ):
                return
            write_external_anchor(await anchor_chain(session), Path(settings.audit_anchor_dir))
    except (SQLAlchemyError, OSError, ValueError, KeyError, TypeError):
        # The `anchor` check raises the alarm if this goes on.
        log.exception("monitor.anchor_failed")


async def run_once(settings: Settings, *, now: dt.datetime | None = None) -> dict[str, str]:
    """One pass. Returns the alarms sounding: the name of each check that failed, and why."""
    moment = now or dt.datetime.now(dt.UTC)
    await _leave_anchor(settings, moment)
    async with get_sessionmaker()() as session, session.begin():
        await session.execute(delete(OpsEvent).where(OpsEvent.occurred_at < moment - KEEP_EVENTS))
        failing: dict[str, str] = {}
        for name, (_, check) in CHECKS.items():
            try:
                async with session.begin_nested():
                    problem = await check(session, settings, moment)
            except Exception as error:
                # One check that cannot run is an alarm of its own, not the end of the others.
                log.exception("monitor.check_failed", check=name)
                problem = f"No se pudo revisar ({type(error).__name__})."
            if problem:
                failing[name] = problem

        alerts = {alert.name: alert for alert in await session.scalars(select(OpsAlert))}
        for name, problem in failing.items():
            if name in alerts:
                alerts[name].detail = problem
                continue
            log.error("monitor.alarm", check=name, detail=problem)
            alerts[name] = OpsAlert(name=name, detail=problem, since=moment)
            session.add(alerts[name])

        sounding = [
            alert
            for name, alert in alerts.items()
            if name in failing
            and (alert.last_sent_at is None or moment - alert.last_sent_at >= REMIND_AFTER)
        ]
        over = [alert for name, alert in alerts.items() if name not in failing]
        told = [alert for alert in over if alert.last_sent_at is not None]
        sent = bool(sounding or told) and await _send(settings, sounding, told)
        if sent:
            for alert in sounding:
                alert.last_sent_at = moment
        for alert in over:
            # Kept until whoever was told of the alarm is told that it is over, unless there
            # is nobody left to tell.
            if sent or alert.last_sent_at is None or not settings.alert_email_to:
                log.info("monitor.recovered", check=alert.name)
                await session.delete(alert)

    if sent or not sounding:
        await _heartbeat(settings)
    return failing


async def _heartbeat(settings: Settings) -> None:
    if not settings.heartbeat_url:
        return
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            (await client.get(settings.heartbeat_url)).raise_for_status()
    except httpx.HTTPError as error:
        # Not the address: whoever has it can keep the outside service quiet.
        log.warning("monitor.heartbeat_failed", error_type=type(error).__name__)


async def _main() -> int:
    try:
        failing = await run_once(get_settings())
    finally:
        await dispose_engine()
    for name, problem in failing.items():
        print(f"{CHECKS[name][0]}: {problem}")
    if not failing:
        print("Todo en orden.")
    return 1 if failing else 0


if __name__ == "__main__":  # pragma: no cover - `run_once` is what is tested
    configure_logging(get_settings().log_level)
    configure_event_loop_policy()
    raise SystemExit(asyncio.run(_main()))
