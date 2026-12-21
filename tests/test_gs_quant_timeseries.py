"""Reference and edge-case tests for the gs-quant-inspired time series functions."""

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import nanuquant as nq


def test_winsorize_clips_without_dropping_rows() -> None:
    values = pl.Series("x", [-10.0, 0.0, None, 0.0, float("nan"), 0.0, 10.0])
    assert nq.winsorize(values, 1.0).to_list() == [
        -math.sqrt(50),
        0.0,
        None,
        0.0,
        None,
        0.0,
        math.sqrt(50),
    ]
    assert nq.winsorize(pl.Series([None, 10]), 0).to_list() == [None, 10]
    assert nq.winsorize(pl.Series([])).is_empty()
    with pytest.raises(ValueError, match="limit"):
        nq.winsorize(values, -1)
    with pytest.raises(ValueError, match="finite"):
        nq.winsorize(pl.Series([math.inf]))


@pytest.mark.parametrize("period", [3, 4])
def test_seasonal_additive_even_and_odd_filters(period: int) -> None:
    phases = [i - (period - 1) / 2 for i in range(period)]
    values = pl.Series("y", [20 + 0.5 * i + phases[i % period] for i in range(5 * period)])
    half = period // 2
    baseline = [20 + i * 0.5 for i in range(half, len(values) - half)]
    for output in (nq.trend(values, period), nq.seasonally_adjusted(values, period)):
        assert output.name == "y"
        assert output[:half].null_count() == output[-half:].null_count() == half
        assert output[half:-half].to_list() == pytest.approx(baseline)


def test_seasonal_multiplicative_model_and_monthly_cadence() -> None:
    dates = pl.Series([date(2025, i, 1) for i in range(1, 10)])
    values = pl.Series([50.0, 100.0, 150.0] * 3)
    result = nq.seasonally_adjusted(values, dates=dates, freq="quarter", method="multiplicative")
    assert result[0] is None and result[-1] is None
    assert result[1:-1].to_list() == pytest.approx([100.0] * 7)
    with pytest.raises(ValueError, match="incompatible"):
        nq.trend(values, dates=dates, freq="week")
    with pytest.raises(ValueError, match="two complete cycles"):
        nq.trend(values, period=5)
    with pytest.raises(ValueError, match="positive"):
        nq.seasonally_adjusted(values - 50, 3, method="multiplicative")


def test_weekday_inference_fills_an_internal_missing_day() -> None:
    days = [date(2025, 1, 6) + timedelta(days=i) for i in range(19) if i % 7 < 5]
    positions = [i for i in range(15) if i != 5]
    values = pl.Series([float(i + 1) for i in positions])
    dates = pl.Series([days[i] for i in positions])
    filled = pl.Series([float(i + 1) if i != 5 else 5.0 for i in range(15)])
    inferred = nq.trend(values, dates=dates, freq="week")
    assert inferred.to_list() == nq.trend(filled, 5).gather(positions).to_list()


@pytest.mark.parametrize("beta", [0, 0.2, 0.75, 0.99])
def test_exponential_volatility_matches_pandas(beta: float) -> None:
    values = [100.0, 105.0, 107.0, None, 90.0, 101.0, 109.0, 111.0]
    pd_values = pd.Series(values)
    examples = [
        (nq.exponential_volatility, pd_values.pct_change(fill_method=None), 100),
        (nq.exponential_spread_volatility, pd_values.diff(), 1),
    ]
    for measure, changes, scale in examples:
        expected = changes.ewm(alpha=1 - beta, adjust=False).std() * (2 * scale)
        actual = measure(pl.Series("level", values), beta, periods_per_year=4)
        assert actual.name == "level"
        assert actual.to_numpy() == pytest.approx(expected.to_numpy(), nan_ok=True)
    assert nq.exponential_spread_volatility(pl.Series([-2, 0, -2]), periods_per_year=1)[2] == (
        pytest.approx(math.sqrt(8))
    )


def test_exponential_volatility_retains_debiasing_after_long_gaps() -> None:
    values = pl.Series([0.0, 1.0, 3.0] + [None] * 200 + [7.0, 12.0])
    result = nq.exponential_spread_volatility(values, 0.01, periods_per_year=1)
    assert result[-2] == pytest.approx(math.sqrt(0.5))
    # The decayed observations still correct the sample estimate in the limit.
    assert result[-1] == pytest.approx(math.sqrt((0.0099 + (5 - 1.99) ** 2) / 2))


def test_event_study_aligns_windows_and_resets_cumulative_returns() -> None:
    days = [date(2025, 1, day) for day in (2, 3, 7, 8, 9)]
    result = nq.event_study(
        pl.Series([0.01, 0.03, 0.04, None, 0.06]),
        pl.Series(days),
        [days[2], date(2025, 1, 5), date(2025, 1, 5), date(2025, 1, 20)],
        benchmark=pl.Series([0.0, 0.01, 0.0, 0.0, 0.0]),
        before=1,
        after=2,
    )
    assert result["matched_date"].to_list() == [days[1]] * 4 + [days[2]] * 4
    assert result["offset"].to_list() == [-1, 0, 1, 2] * 2
    assert result["abnormal_return"].to_numpy() == pytest.approx(
        [0.01, 0.02, 0.04, math.nan, 0.02, 0.04, math.nan, 0.06], nan_ok=True
    )
    assert result["cumulative_abnormal_return"].to_numpy() == pytest.approx(
        [0.01, 0.03, 0.07, math.nan, 0.02, 0.06, math.nan, math.nan], nan_ok=True
    )


def test_event_study_normalizes_utc_and_checks_dates() -> None:
    timestamp = datetime(2025, 1, 2, 23, tzinfo=timezone(timedelta(hours=-3)))
    values = pl.Series([0.02])
    dates = pl.Series([date(2025, 1, 3)])
    assert nq.event_study(values, dates, [timestamp])["offset"].to_list() == [0]
    assert nq.event_study(values, dates, []).is_empty()
    assert nq.event_study(pl.Series([]), pl.Series([]), [timestamp]).is_empty()
    with pytest.raises(ValueError, match="one observation per"):
        nq.event_study(pl.Series([0, 0]), pl.concat([dates, dates]), [timestamp])


def test_published_calendars_and_inclusive_filters() -> None:
    fomc = nq.fomc_calendar()
    assert fomc.events[0].date == date(2006, 1, 31)
    assert fomc.events[-1].date == date(2026, 12, 9)
    emergency = nq.fomc_calendar(start=date(2020, 3, 3), end=date(2020, 3, 15)).events
    assert [(event.date, event.after_close) for event in emergency] == [
        (date(2020, 3, 3), False),
        (date(2020, 3, 15), True),
    ]
    assert emergency[-1].source_url == (
        "https://www.federalreserve.gov/newsevents/pressreleases/monetary20200315a.htm"
    )

    earnings = nq.earnings_calendar()
    symbols = {"AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "TSLA"}
    assert {event.symbol for event in earnings.events} == symbols
    assert all(nq.earnings_calendar(symbols=s, end=date(2013, 12, 31)).events for s in symbols)
    assert nq.earnings_calendar(symbols=["GOOG", "GOOGL"]) == nq.earnings_calendar(symbols="GOOGL")
    assert not nq.earnings_calendar(
        symbols="TSLA", start=date(2026, 10, 2), end=date(2026, 10, 2)
    ).events
    nov = nq.earnings_calendar(symbols=" nvda ", start=date(2026, 11, 17)).events
    assert [(event.date, event.symbol, event.after_close) for event in nov] == [
        (date(2026, 11, 17), "NVDA", True)
    ]
    assert nq.earnings_calendar(start=date(2030, 1, 1)).events == ()
    with pytest.raises(ValueError, match="unsupported earnings symbols: SPY"):
        nq.earnings_calendar(symbols="SPY")
    with pytest.raises(ValueError, match="on or before"):
        nq.fomc_calendar(start=date(2026, 2, 1), end=date(2026, 1, 1))


def test_fetch_schedule_snapshot_and_filter_without_changing_offline_calendar(
    tmp_path: Path,
) -> None:
    path = tmp_path / "snapshot.json"
    path.write_text(
        json.dumps(
            [
                {
                    "date": "2027-01-27",
                    "label": "FOMC statement",
                    "afterClose": False,
                    "symbol": None,
                    "sourceUrl": "https://example.com/fed",
                },
                {
                    "date": "2027-01-27",
                    "label": "Earnings release",
                    "afterClose": True,
                    "symbol": "GOOGL",
                    "sourceUrl": "https://example.com/earnings",
                },
            ]
        )
    )
    snapshot = nq.fetch_event_calendar(url=path.as_uri())
    assert nq.fomc_calendar(snapshot=snapshot).events[0].date == date(2027, 1, 27)
    assert nq.earnings_calendar(symbols="GOOG", snapshot=snapshot).events[0].symbol == "GOOGL"
    assert not nq.fomc_calendar(start=date(2027, 1, 1)).events
    path.write_text('[{"date": "2027-02-30"}]')
    with pytest.raises(ValueError, match="invalid event calendar record"):
        nq.fetch_event_calendar(url=path.as_uri())


def test_calendar_study_separates_same_day_earnings_and_fomc() -> None:
    release = date(2026, 1, 28)
    events = nq.EventCalendar(
        (
            *nq.earnings_calendar(symbols="MSFT", start=release, end=release).events,
            *nq.fomc_calendar(start=release, end=release).events,
        )
    )
    days = pl.Series([date(2026, 1, 27), release, date(2026, 1, 29)])
    rows = nq.event_study(pl.Series([0.01, 0.02, 0.03]), days, events, before=0, after=0)
    assert rows["event_date"].to_list() == [release, release]
    assert rows["matched_date"].to_list() == [release, days[2]]
    assert rows["event_symbol"].to_list() == [None, "MSFT"]
    assert rows["event_after_close"].to_list() == [False, True]
    assert rows["cumulative_abnormal_return"].to_list() == [0.02, 0.03]


def test_calendar_study_rolls_forward_without_extrapolating_edges() -> None:
    days = pl.Series([date(2025, 1, 3), date(2025, 1, 6), date(2025, 1, 7)])
    event = nq.CalendarEvent(date(2025, 1, 4), "Weekend release")
    calendar = nq.EventCalendar(
        (
            nq.CalendarEvent(days[0], "Friday after close", after_close=True),
            event,
            event,
            nq.CalendarEvent(days[2], "Last day after close", after_close=True),
            nq.CalendarEvent(date(2025, 1, 2), "Before sample"),
        )
    )
    values = pl.Series([0.1, 0.2, 0.3])
    rows = nq.event_study(values, days, calendar, before=1, after=0)
    assert rows["event_label"].to_list() == ["Friday after close"] * 2 + ["Weekend release"] * 2
    assert rows["matched_date"].to_list() == [days[1]] * 4
    assert rows["offset"].to_list() == [-1, 0, -1, 0]
    assert rows["cumulative_abnormal_return"].to_list() == pytest.approx([0.1, 0.3] * 2)
    empty = nq.event_study(values, days, nq.EventCalendar(()))
    assert empty.is_empty() and empty.schema == rows.schema
