"""Historical calendars for daily event studies."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from importlib.resources import files
from urllib.request import urlopen


@dataclass(frozen=True)
class CalendarEvent:
    """A release day in the market's calendar and whether it occurred after close."""

    date: date
    label: str
    after_close: bool = False
    symbol: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class EventCalendar:
    """Events accepted by ``event_study``, including caller-supplied releases."""

    events: tuple[CalendarEvent, ...]


EVENT_CALENDAR_URL = (
    "https://raw.githubusercontent.com/orloworks/nanuquant/calendar-data/event-calendars.json"
)


def _read_calendar(raw: str | bytes) -> EventCalendar:
    records = json.loads(raw)
    if not isinstance(records, list):
        raise ValueError("event calendar must be a JSON array")
    events = []
    for row in records:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("date"), str)
            or not isinstance(row.get("label"), str)
            or not isinstance(row.get("afterClose"), bool)
            or "symbol" not in row
            or (row["symbol"] is not None and not isinstance(row["symbol"], str))
            or not isinstance(row.get("sourceUrl"), str)
        ):
            raise ValueError("invalid event calendar record")
        day = date.fromisoformat(row["date"])
        if day.isoformat() != row["date"]:
            raise ValueError("event date must use YYYY-MM-DD")
        events.append(
            CalendarEvent(day, row["label"], row["afterClose"], row["symbol"], row["sourceUrl"])
        )
    return EventCalendar(tuple(events))


@lru_cache(maxsize=1)
def _load() -> EventCalendar:
    raw = files("nanuquant.core").joinpath("event_calendars.json").read_text(encoding="utf-8")
    return _read_calendar(raw)


def fetch_event_calendar(*, url: str = EVENT_CALENDAR_URL, timeout: float = 15) -> EventCalendar:
    """Fetch the shared, nightly refreshed snapshot for both kinds of calendar events."""
    with urlopen(url, timeout=timeout) as response:
        return _read_calendar(response.read())


def _event_day(value: date) -> date:
    if isinstance(value, datetime):
        if value.utcoffset() is not None:
            value = value.astimezone(timezone.utc)
        return value.date()
    if not isinstance(value, date):
        raise TypeError("event dates must be dates or datetimes")
    return value


def _filter(events: Iterable[CalendarEvent], start: date | None, end: date | None) -> EventCalendar:
    start = _event_day(start) if start is not None else date.min
    end = _event_day(end) if end is not None else date.max
    if start > end:
        raise ValueError("calendar start must be on or before end")
    return EventCalendar(tuple(event for event in events if start <= event.date <= end))


def fomc_calendar(
    *,
    start: date | None = None,
    end: date | None = None,
    snapshot: EventCalendar | None = None,
) -> EventCalendar:
    """Federal Reserve policy statements from 2006 onward."""
    calendar = _load() if snapshot is None else snapshot
    return _filter((event for event in calendar.events if event.symbol is None), start, end)


def earnings_calendar(
    *,
    symbols: str | Sequence[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    snapshot: EventCalendar | None = None,
) -> EventCalendar:
    """Magnificent Seven quarterly earnings from 2010 or each issuer's IPO."""
    calendar = _load() if snapshot is None else snapshot
    available = {event.symbol for event in calendar.events if event.symbol is not None}
    requested = (symbols,) if isinstance(symbols, str) else symbols
    selected = available if requested is None else {symbol.strip().upper() for symbol in requested}
    if "GOOG" in selected:
        selected.remove("GOOG")
        selected.add("GOOGL")
    unknown = selected - available
    if unknown:
        raise ValueError(f"unsupported earnings symbols: {', '.join(sorted(unknown))}")
    return _filter((event for event in calendar.events if event.symbol in selected), start, end)
