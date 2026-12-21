"""Refresh the NanuQuant event snapshot using the Federal Reserve and SEC EDGAR."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from html import unescape
from pathlib import Path
from typing import TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

FED = "https://www.federalreserve.gov"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions"
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
USER_AGENT = "NanuQuant calendar research engineering@launchstack.dev"
EASTERN = ZoneInfo("America/New_York")
FOMC_START = 2006
EARNINGS_START = date(2010, 1, 1)
COMPANIES = {
    "AAPL": (320193,),
    "AMZN": (1018724,),
    "GOOGL": (1652044, 1288776),  # Alphabet and its predecessor, Google Inc.
    "META": (1326801,),
    "MSFT": (789019,),
    "NVDA": (1045810,),
    "TSLA": (1318605,),
}
# A few historic filings differ from the publication date or session the issuer reported.
RELEASE_CORRECTIONS = {
    "0001045810-10-000038": (
        "2010-11-11",
        True,
        "https://nvidianews.nvidia.com/news/nvidia-reports-financial-results-for-third-quarter-fiscal-2011",
    ),
    "0001193125-12-450383": (
        "2012-11-05",
        True,
        "https://ir.tesla.com/press?page=89&view=all",
    ),
}
STATEMENT_LINK = re.compile(
    r'<a\b[^>]*href="(/[^"]+?([0-9]{8})[a-z]?\.htm)"[^>]*>\s*(?:<em>\s*)?'
    r"(?:Statement|FOMC statement|Federal Reserve issues FOMC statement)\s*"
    r"(?:</em>\s*)?</a>",
    re.IGNORECASE,
)
RELEASE_TIME = re.compile(r"For release at\s+(\d{1,2})(?::\d{2})?\s*([ap])\.?m\.?", re.IGNORECASE)
QUARTERLY_RESULTS = re.compile(
    r"\b(?:financial|earnings|quarterly) results\b|"
    r"\b(?:results|earnings)\b.{0,90}\b(?:quarter|fiscal year)\b|"
    r"\b(?:quarter|fiscal year)\b.{0,90}\b(?:results|earnings)\b",
    re.IGNORECASE,
)


class Record(TypedDict):
    date: str
    label: str
    afterClose: bool
    symbol: str | None
    sourceUrl: str


# Tesla furnished this shareholder letter under Item 2.01.
ISSUER_RELEASES: tuple[Record, ...] = (
    {
        "date": "2011-11-02",
        "label": "Earnings release",
        "afterClose": True,
        "symbol": "TSLA",
        "sourceUrl": "https://ir.tesla.com/press-release/tesla-motors-releases-third-quarter-2011-financial-results",
    },
)


@dataclass(frozen=True)
class Filing:
    cik: int
    accession: str
    form: str
    report_date: str
    accepted: datetime
    document: str

    @property
    def day(self) -> date:
        return self.accepted.date()

    @property
    def base_url(self) -> str:
        return f"{SEC_ARCHIVES}/{self.cik}/{self.accession.replace('-', '')}"

    def as_event(self, symbol: str) -> Record:
        day, after_close, source = RELEASE_CORRECTIONS.get(
            self.accession,
            (
                self.day.isoformat(),
                self.accepted.hour >= 16,
                f"{self.base_url}/{self.accession}-index.htm",
            ),
        )
        return {
            "date": day,
            "label": "Earnings release",
            "afterClose": after_close,
            "symbol": symbol,
            "sourceUrl": source,
        }


def download(url: str) -> str:
    # Stay below EDGAR's request budget even when several documents are needed.
    for attempt in range(3):
        time.sleep(0.2)
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            with urlopen(request, timeout=25) as response:
                return response.read().decode("utf-8")
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except URLError:
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f"Could not download {url}")


def fed_statements(
    fetch: Callable[[str], str],
    start_year: int,
    through: date,
    known: set[tuple[str, str | None]],
) -> Iterable[Record]:
    for year in range(start_year, through.year + 1):
        if year < 2021:
            index = f"{FED}/monetarypolicy/fomchistorical{year}.htm"
        else:
            index = f"{FED}/newsevents/pressreleases/{year}-press-fomc.htm"
        new_year = year == through.year and through.month <= 2
        try:
            links = STATEMENT_LINK.findall(fetch(index))
        except HTTPError as error:
            if new_year and error.code == 404:
                continue
            raise
        if not links and not new_year:
            raise ValueError(f"No FOMC statement links found in {index}")
        for path, stamp in links:
            day = datetime.strptime(stamp, "%Y%m%d").date()
            if day.year != year or day > through or (day.isoformat(), None) in known:
                continue
            url = FED + path
            text = unescape(re.sub(r"<[^>]*>", " ", fetch(url)))
            clock = RELEASE_TIME.search(text)
            if clock is None and "for immediate release" not in " ".join(text.lower().split()):
                raise ValueError(f"No statement release time found in {url}")
            close = clock is not None and clock[2].lower() == "p" and 4 <= int(clock[1]) < 12
            yield {
                "date": day.isoformat(),
                "label": "FOMC statement",
                "afterClose": close,
                "symbol": None,
                "sourceUrl": url,
            }


def company_filings(
    fetch: Callable[[str], str], cik: int, since: date, *, backfill: bool
) -> Iterable[Filing]:
    filings = json.loads(fetch(f"{SEC_SUBMISSIONS}/CIK{cik:010d}.json"))["filings"]
    columns = [filings["recent"]]
    if backfill:
        for archive in filings["files"]:
            if archive["filingTo"] >= since.isoformat():
                columns.append(json.loads(fetch(f"{SEC_SUBMISSIONS}/{archive['name']}")))
    fields = (
        "form",
        "reportDate",
        "acceptanceDateTime",
        "items",
        "accessionNumber",
        "primaryDocument",
    )
    for block in columns:
        for form, period, timestamp, items, accession, document in zip(
            *(block[field] for field in fields), strict=True
        ):
            codes = frozenset(items.split(","))
            if form not in {"10-Q", "10-K"} and (form != "8-K" or "2.02" not in codes):
                continue
            if not timestamp:
                continue
            accepted = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone(EASTERN)
            if accepted.date() >= since:
                yield Filing(cik, accession, form, period, accepted, document)


def match_quarters(filings: Iterable[Filing], through: date) -> list[Filing]:
    periodic: dict[str, Filing] = {}
    releases: list[Filing] = []
    for filing in sorted(filings, key=lambda filing: filing.accepted):
        if filing.day > through:
            continue
        if filing.form == "8-K":
            releases.append(filing)
        elif filing.report_date:
            periodic.setdefault(filing.report_date, filing)

    matched: list[Filing] = []
    for period, report in sorted(periodic.items()):
        earliest = max(
            date.fromisoformat(period) + timedelta(days=7), report.day - timedelta(days=35)
        )
        candidates = [filing for filing in releases if earliest <= filing.day <= report.day]
        if candidates:
            matched.append(candidates[-1])
    return matched


def announces_results(text: str) -> bool:
    plain = " ".join(unescape(re.sub(r"<[^>]*>", " ", text)).split())
    start = re.search(r"Item\s*2\.02\b", plain, re.IGNORECASE)
    if start is None:
        return False
    section = plain[start.end() :]
    section = re.split(
        r"\bItem\s*[3-9]\.\d\d\b|\bSIGNATURES\b", section, maxsplit=1, flags=re.IGNORECASE
    )[0]
    # The heading is shared by all Item 2.02 filings, including Tesla deliveries.
    section = re.sub(
        r"^\s*\.?\s*Results of Operations and Financial Condition\.?\s*",
        "",
        section,
        flags=re.IGNORECASE,
    )
    return QUARTERLY_RESULTS.search(section) is not None


def earnings_releases(
    fetch: Callable[[str], str],
    through: date,
    known: set[tuple[str, str | None]],
    *,
    backfill: bool,
) -> Iterable[Record]:
    for symbol, ciks in COMPANIES.items():
        since = EARNINGS_START if backfill else through - timedelta(days=180)
        filings = [
            filing
            for cik in (ciks if backfill else ciks[:1])
            for filing in company_filings(fetch, cik, since, backfill=backfill)
            if filing.day <= through
        ]
        if not filings:
            raise ValueError(f"No recent SEC filings found for {symbol}")
        matched = match_quarters(filings, through)
        for filing in matched:
            yield filing.as_event(symbol)

        last = max(
            [through - timedelta(days=60)]
            + [filing.day for filing in matched]
            + [date.fromisoformat(day) for day, ticker in known if ticker == symbol]
        )
        # Before the 10-Q/K is published, confirm new releases from the item text.
        for filing in filings:
            if filing.form == "8-K" and filing.day > last and filing.document:
                if announces_results(fetch(f"{filing.base_url}/{filing.document}")):
                    yield filing.as_event(symbol)


def refresh(
    seeds: Iterable[Record],
    fetch: Callable[[str], str],
    through: date,
    *,
    backfill: bool,
) -> list[Record]:
    records = {
        (row["date"], row["symbol"]): row
        for row in (*ISSUER_RELEASES, *seeds)
        if row["date"] <= through.isoformat()
    }
    known = set(records)
    year = FOMC_START if backfill else max(FOMC_START, through.year - 1)
    for row in fed_statements(fetch, year, through, known):
        records.setdefault((row["date"], row["symbol"]), row)
    for row in earnings_releases(fetch, through, known, backfill=backfill):
        records.setdefault((row["date"], row["symbol"]), row)
    return sorted(
        records.values(),
        key=lambda row: (row["date"], row["afterClose"], row["label"], row["symbol"] or ""),
    )


def write_snapshot(out: Path, rows: list[Record]) -> None:
    content = "[\n" + ",\n".join("  " + json.dumps(row) for row in rows) + "\n]\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out.parent, delete=False) as staged:
        try:
            staged.write(content)
            staged.close()
            Path(staged.name).replace(out)
        finally:
            Path(staged.name).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--through", type=date.fromisoformat, default=datetime.now(EASTERN).date())
    parser.add_argument("--backfill", action="store_true")
    args = parser.parse_args()
    seeds = [row for path in args.seed for row in json.loads(path.read_text(encoding="utf-8"))]
    rows = refresh(seeds, download, args.through, backfill=args.backfill)
    write_snapshot(args.output, rows)
    print(f"Wrote {len(rows)} events through {args.through} to {args.output}")


if __name__ == "__main__":
    main()
