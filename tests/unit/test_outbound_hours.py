"""Nothing the system sends on its own goes out at night (the client's point 30, 29 December).

His WhatsApp test of 16 December got its first message at 11:16 p.m. The worker's pass is the
one place every automatic message goes through, so it is where the window is kept.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from src.core.config import Settings
from src.core.timezones import BOGOTA
from src.scheduling.reminders import within_sending_hours
from src.workers import no_response, outbound, reminder_dispatch


@pytest.mark.parametrize(
    ("hour", "minute", "inside"),
    [(6, 59, False), (7, 0, True), (12, 0, True), (18, 59, True), (19, 0, False), (23, 16, False)],
)
def test_the_window_is_seven_to_seven_in_bogota(hour: int, minute: int, inside: bool) -> None:
    moment = dt.datetime(2026, 12, 16, hour, minute, tzinfo=BOGOTA)
    assert within_sending_hours(moment) is inside
    assert within_sending_hours(moment.astimezone(dt.UTC)) is inside


async def test_a_pass_at_night_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def must_not_run(*_: Any, **__: Any) -> Any:
        raise AssertionError("an automatic message was attempted at night")

    monkeypatch.setattr(outbound, "get_sessionmaker", must_not_run)
    monkeypatch.setattr(reminder_dispatch, "sweep_clinic", must_not_run)
    monkeypatch.setattr(no_response, "sweep_clinic", must_not_run)

    night = dt.datetime(2026, 12, 16, 23, 16, tzinfo=BOGOTA)
    report = await outbound.run_once(Settings(_env_file=None), now=night)

    assert report == outbound.OutboundReport()
