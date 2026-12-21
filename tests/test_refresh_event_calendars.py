"""Regression checks for nightly event calendar generation."""

from datetime import date, datetime

from scripts.refresh_event_calendars import (
    FED,
    Filing,
    announces_results,
    fed_statements,
    match_quarters,
)


def test_match_tesla_results_and_not_deliveries() -> None:
    def filing(kind: str, period: str, eastern: str) -> Filing:
        return Filing(1318605, eastern, kind, period, datetime.fromisoformat(eastern), "test.htm")

    deliveries = filing("8-K", "2026-10-02", "2026-10-02T09:04:26-04:00")
    earnings = filing("8-K", "2026-10-21", "2026-10-21T16:41:42-04:00")
    quarter = filing("10-Q", "2026-09-30", "2026-10-21T20:12:41-04:00")
    actual = match_quarters([deliveries, earnings, quarter], date(2026, 12, 21))
    assert actual == [earnings]
    assert actual[0].as_event("TSLA")["afterClose"]
    assert not announces_results(
        "Item 2.02 Results of Operations and Financial Condition. Tesla published the quarter's "
        "vehicle production and deliveries. Item 9.01 Exhibits. Financial Results."
    )
    assert announces_results(
        "Item 2.02 Results of Operations and Financial Condition. Tesla published "
        "its quarterly financial results. Item 9.01 Exhibits."
    )


def test_fomc_refresh_uses_confirmed_statements_and_skips_seeded_records() -> None:
    index = f"{FED}/newsevents/pressreleases/2026-press-fomc.htm"
    statement = f"{FED}/newsevents/pressreleases/monetary20260318a.htm"
    pages = {
        index: """<a href="/newsevents/pressreleases/monetary20260128a.htm">
          <em>Federal Reserve issues FOMC statement</em></a>
          <a href="/newsevents/pressreleases/monetary20260318a.htm">
          <em>Federal Reserve issues FOMC statement</em></a>
          <a href="/newsevents/pressreleases/monetary20260318b.htm">
          <em>Federal Reserve releases economic projections</em></a>
          <a href="/newsevents/pressreleases/monetary20260429a.htm">
          <em>Federal Reserve issues FOMC statement</em></a>""",
        statement: "<p>For release at 2:00 p.m. EDT</p>",
    }
    assert list(
        fed_statements(pages.__getitem__, 2026, date(2026, 3, 18), {("2026-01-28", None)})
    ) == [
        {
            "date": "2026-03-18",
            "label": "FOMC statement",
            "afterClose": False,
            "symbol": None,
            "sourceUrl": statement,
        }
    ]
