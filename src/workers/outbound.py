"""Everything the system sends on its own, in one pass: reminders, video links, then the ladder.

The background worker runs `run_once` every few minutes (`scheduling.jobs`), and
`python -m src.workers.outbound` runs it once by hand. Each clinic is its own transaction,
so one clinic's provider failing does not hold back another's reminders.

Nothing goes out at night: outside `reminders.SENDING_HOURS` (7 a.m. to 7 p.m., clinic time)
the pass does nothing, and what was due goes out on the first run after 7 a.m.

What can be sent depends on what is configured, and nothing is pretended:

- **First messages and reminders** need a WhatsApp access token and the clinic's Meta number
  (`cloud.NUMBER_SETTING`). A clinic without either gets none, and they stay due.
- **The SMS fallback** needs an SMS provider. None is integrated yet: the provider and
  the sender registration are the client's to choose (Rev3, client-side dependencies),
  so the ladder sends email only, even for a clinic with `sms_enabled` on.
- **The email fallback** needs an SMTP host and From address (`email.from_settings`).
- **The links of a video consultation** need the same SMTP host.
- **The emergency-contact notice** goes through WhatsApp, as the reminders do.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
from dataclasses import dataclass

from sqlalchemy import select

from src.channels import email
from src.channels.cloud import NUMBER_SETTING, WhatsAppCloudProvider
from src.core.config import Settings, get_settings
from src.core.db import configure_event_loop_policy, get_sessionmaker
from src.core.logging import configure_logging, get_logger
from src.core.ops import Signal, signal_apart
from src.registry.models import Clinic
from src.scheduling.reminders import within_sending_hours
from src.wellness import dispatch as wellness_dispatch
from src.workers import no_response, reminder_dispatch, video_links

log = get_logger(__name__)


@dataclass(frozen=True)
class OutboundReport:
    clinics: int = 0
    reminders_sent: int = 0
    reminders_failed: int = 0
    reminders_skipped: int = 0
    fallbacks: int = 0
    escalated: int = 0
    notices: int = 0
    ladder_failed: int = 0
    #: Clinics whose reminders could not be sent because WhatsApp is not configured for them.
    no_whatsapp: int = 0
    #: Wellness check-ins sent and failed this pass (M7).
    wellness_sent: int = 0
    wellness_failed: int = 0
    #: Links of video consultations e-mailed and failed this pass (M9).
    video_links_sent: int = 0
    video_links_failed: int = 0


async def run_once(settings: Settings, *, now: dt.datetime | None = None) -> OutboundReport:
    moment = now or dt.datetime.now(dt.UTC)
    if not within_sending_hours(moment):
        log.info("outbound.outside_sending_hours")
        return OutboundReport()
    async with get_sessionmaker()() as session:
        clinics = (await session.execute(select(Clinic.id, Clinic.settings))).all()

    token = settings.whatsapp_access_token.get_secret_value()
    mail = email.from_settings(settings)
    totals = dict.fromkeys(OutboundReport.__dataclass_fields__, 0)
    totals["clinics"] = len(clinics)
    for clinic_id, config in clinics:
        number = (config or {}).get(NUMBER_SETTING)
        whatsapp = (
            WhatsAppCloudProvider(
                access_token=token,
                phone_number_id=str(number),
                api_version=settings.whatsapp_api_version,
            )
            if token and number
            else None
        )
        try:
            if whatsapp is None:
                totals["no_whatsapp"] += 1
            else:
                sent = await reminder_dispatch.sweep_clinic(
                    clinic_id=clinic_id, now=moment, provider=whatsapp
                )
                totals["reminders_sent"] += sent.sent
                totals["reminders_failed"] += sent.failed
                totals["reminders_skipped"] += sent.skipped
                wellness = await wellness_dispatch.sweep_clinic(
                    clinic_id=clinic_id, now=moment, provider=whatsapp
                )
                totals["wellness_sent"] += wellness.sent
                totals["wellness_failed"] += wellness.failed
            if mail is not None:
                links = await video_links.sweep_clinic(
                    clinic_id=clinic_id, now=moment, sender=mail, base_url=settings.app_base_url
                )
                totals["video_links_sent"] += links.sent
                totals["video_links_failed"] += links.failed
            ladder = await no_response.sweep_clinic(
                clinic_id=clinic_id,
                now=moment,
                senders=no_response.Senders(sms=None, email=mail, whatsapp=whatsapp),
            )
        except Exception:
            # One clinic's failure is logged and the walk goes on: the next run retries it.
            log.exception("outbound.clinic_failed", clinic_id=str(clinic_id))
            # The run itself succeeds, so without this nothing says that a clinic's messages
            # stopped. In a transaction of its own: the clinic's has rolled back.
            await signal_apart(Signal.UNHANDLED_ERROR)
            continue
        totals["fallbacks"] += ladder.fallbacks
        totals["escalated"] += ladder.escalated
        totals["notices"] += ladder.notices
        totals["ladder_failed"] += ladder.failed

    report = OutboundReport(**totals)
    log.info("outbound.run", **totals)
    return report


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m src.workers.outbound",
        description="Send the reminders that are due and move the no-reply ladder one step.",
    ).parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_event_loop_policy()
    report = asyncio.run(run_once(settings))
    print(
        f"{report.reminders_sent} reminder(s) sent, {report.reminders_failed} failed, "
        f"{report.reminders_skipped} skipped; {report.no_whatsapp} clinic(s) without WhatsApp "
        f"configured. No-reply ladder: {report.fallbacks} fallback(s), {report.escalated} "
        f"case(s), {report.notices} emergency-contact notice(s), {report.ladder_failed} failed. "
        f"Wellness: {report.wellness_sent} sent, {report.wellness_failed} failed. "
        f"Video links: {report.video_links_sent} sent, {report.video_links_failed} failed."
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through `main`
    raise SystemExit(main())
