"""The 24-hour window: free text inside it, templates only outside (ADR-06)."""

from __future__ import annotations

import datetime as dt

import pytest

from src.channels.window import window_open

T0 = dt.datetime(2026, 12, 14, 9, 0, tzinfo=dt.UTC)


def test_the_window_was_never_opened_when_the_patient_has_not_written() -> None:
    assert window_open(None, T0) is False


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        (dt.timedelta(0), True),
        (dt.timedelta(hours=23, minutes=59, seconds=59), True),
        (dt.timedelta(hours=24), False),
        (dt.timedelta(hours=24, seconds=1), False),
        (dt.timedelta(days=3), False),
    ],
)
def test_the_boundary_is_exclusive_at_twenty_four_hours(
    elapsed: dt.timedelta, expected: bool
) -> None:
    assert window_open(T0, T0 + elapsed) is expected


def test_a_message_from_the_future_does_not_open_the_window() -> None:
    assert window_open(T0 + dt.timedelta(minutes=1), T0) is False


def test_naive_times_are_refused_rather_than_guessed() -> None:
    with pytest.raises(ValueError):
        window_open(dt.datetime(2026, 12, 14, 9, 0), T0)
