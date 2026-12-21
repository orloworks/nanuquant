"""Observation windows around explicit event dates, adapted from gs-quant. See NOTICE."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from datetime import date
from numbers import Integral

import polars as pl

from nanuquant.core.event_calendars import CalendarEvent, EventCalendar, _event_day
from nanuquant.core.utils import to_float_series
from nanuquant.core.validation import _calendar_days, validate_benchmark_match, validate_returns

_EVENT_SCHEMA = {
    "event_date": pl.Date,
    "matched_date": pl.Date,
    "date": pl.Date,
    "offset": pl.Int64,
    "abnormal_return": pl.Float64,
    "cumulative_abnormal_return": pl.Float64,
}


_CALENDAR_COLUMNS = {
    "event_label": pl.String,
    "event_symbol": pl.String,
    "event_after_close": pl.Boolean,
    "event_source_url": pl.String,
}


def _calendar_events(calendar: EventCalendar) -> list[tuple[date, CalendarEvent]]:
    events: dict[tuple[date, bool, str, str], CalendarEvent] = {}
    for event in calendar.events:
        key = (_event_day(event.date), event.after_close, event.label, event.symbol or "")
        events.setdefault(key, event)
    return [(key[0], events[key]) for key in sorted(events)]


def event_study(
    returns: pl.Series,
    dates: pl.Series,
    event_dates: Sequence[date] | pl.Series | EventCalendar,
    *,
    benchmark: pl.Series | None = None,
    before: int = 14,
    after: int = 14,
) -> pl.DataFrame:
    """Calculate abnormal returns and their running sum for each event window.

    The benchmark provides expected returns on the same rows and defaults to zero.
    Windows count observations with offset zero at the nearest in-range date
    (ties go to the earlier observation). Duplicate event days are coalesced and
    windows may overlap. A missing return or benchmark value makes the running
    sum unavailable for the remainder of that event's window.

    Calendar events use the first observation on or after the release date.
    After-close events use the first observation strictly after the release date.
    The output adds the event label, symbol, after-close flag, and source URL.
    """
    for window in (before, after):
        if isinstance(window, bool) or not isinstance(window, Integral) or window < 0:
            raise ValueError("before and after must be non-negative integers")
    days = _calendar_days(dates, len(returns))
    events: Sequence[tuple[date, CalendarEvent | None]]
    if isinstance(event_dates, EventCalendar):
        events = _calendar_events(event_dates)
        schema = {**_EVENT_SCHEMA, **_CALENDAR_COLUMNS}
    else:
        events = [(day, None) for day in sorted({_event_day(day) for day in event_dates})]
        schema = _EVENT_SCHEMA
    actual = to_float_series(validate_returns(returns, allow_empty=True, drop_nulls=False))
    if benchmark is not None:
        validate_benchmark_match(returns, benchmark)
        expected = to_float_series(validate_returns(benchmark, allow_empty=True, drop_nulls=False))
        actual = actual - expected
    abnormal = actual.set(~actual.is_finite(), None).to_list()

    rows: list[tuple[object, ...]] = []
    for event, metadata in events:
        if not days or event < days[0] or event > days[-1]:
            continue
        if metadata is not None and metadata.after_close:
            center = bisect_right(days, event)
        else:
            center = bisect_left(days, event)
        if center == len(days):
            continue
        if metadata is None and center > 0 and event - days[center - 1] <= days[center] - event:
            center -= 1
        total: float | None = 0.0
        for i in range(max(0, center - before), min(len(days), center + after + 1)):
            value = abnormal[i]
            total = None if value is None or total is None else total + value
            row = (event, days[center], days[i], i - center, value, total)
            if metadata is not None:
                rows.append(
                    (
                        *row,
                        metadata.label,
                        metadata.symbol,
                        metadata.after_close,
                        metadata.source_url,
                    )
                )
            else:
                rows.append(row)
    return pl.DataFrame(rows, schema=schema, orient="row")
