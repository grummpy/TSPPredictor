"""Point-in-time historical fund comparisons and directional-neutral news context."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tsppredictor import FUNDS, I_FUND_BREAK

PRICE_SOURCE = "https://www.tsp.gov/share-price-history/"
FUND_SOURCE = "https://www.tsp.gov/funds-individual/"
MONTHLY_SOURCE = "https://www.tsp.gov/rates-return/"
RULES_SOURCE = "https://www.ecfr.gov/current/title-5/section-1601.32"
I_SOURCE = "https://www.frtib.gov/pdf/reading-room/PressRel/PR_2023-11-14_I-Fund-Benchmark-Change.pdf"

EXPOSURES = {
    "G": ("Government securities", "Special U.S. Treasury securities",
          "Designed for principal stability. Inflation can erode purchasing power; it can lag stocks in a rally."),
    "F": ("U.S. bonds", "Bloomberg U.S. Aggregate Bond Index",
          "Bond prices can fall as market yields rise. This is not a principal-guaranteed fund."),
    "C": ("Large U.S. stocks", "S&P 500 Index",
          "Captures large U.S. companies. Share prices can climb or fall quickly when growth expectations change."),
    "S": ("Other U.S. stocks", "Dow Jones U.S. Completion Total Stock Market Index",
          "Covers U.S. stocks outside the S&P 500. Smaller companies can be particularly sensitive to financing conditions."),
    "I": ("International stocks", "MSCI ACWI IMI ex USA ex China ex Hong Kong Index",
          "Foreign equity and currency exposure. The benchmark changed in 2024; older results are not directly comparable."),
}

FEEDS = {
    "fed": ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml", {"www.federalreserve.gov"}),
    "bls": ("Bureau of Labor Statistics", "https://www.bls.gov/feed/bls_latest.rss", {"www.bls.gov"}),
}

TOPICS = (
    ("Monetary policy", re.compile(r"\b(FOMC|federal open market committee|monetary policy|federal funds|discount rate)\b", re.I),
     ("G", "F", "C", "S", "I"), "Rates and expectations can affect bond prices, equity valuations, currencies and future G Fund accrual. The G rate does not reset one-for-one with a Fed decision."),
    ("Inflation", re.compile(r"\b(consumer price index|CPI|producer price index|PPI|inflation)\b", re.I),
     ("G", "F", "C", "S", "I"), "Inflation can change the purchasing power of G and the expectations for bond yields, equity valuations and exchange rates."),
    ("Labor market", re.compile(r"\b(employment situation|nonfarm payrolls?|job openings|labor turnover|unemployment)\b", re.I),
     ("F", "C", "S"), "U.S. jobs data can change growth and interest-rate expectations, affecting domestic bonds and equities."),
)

MAX_RSS_BYTES = 512_000
MAX_NEWS_ITEMS = 50
NEWS_AGE_DAYS = 21
NEWS_CACHE_MAX_AGE_HOURS = 48
PRICE_AGE_DAYS = 4
MIN_WINDOWS = 40
WINDOW = 21


def tag_decision_bias(entry: dict) -> dict:
    """Journal/reflection helper: tag panic G-Fund moves and other emotional overrides."""
    from tsppredictor.dec26_pack import tag_journal_bias

    return tag_journal_bias(entry)


def _url(link: str, source: str) -> str | None:
    if not isinstance(link, str) or len(link) > 400 or any(char.isspace() or ord(char) < 32 for char in link):
        return None
    try:
        obj = urlsplit(link)
        allowed = FEEDS[source][2]
        if obj.scheme != "https" or not obj.path.startswith("/") or obj.hostname not in allowed:
            return None
        if obj.username or obj.password or obj.port not in {None, 443} or obj.fragment:
            return None
    except (KeyError, ValueError):
        return None
    return link


def _published(value: str) -> datetime:
    stamp = parsedate_to_datetime(value)
    if stamp.tzinfo is None:
        raise ValueError("Publication timezone was not supplied")
    return stamp.astimezone(UTC)


def parse_feed(payload: bytes, source: str, *, retrieved_at: datetime) -> list[dict]:
    """Parse bounded official RSS metadata, without following or displaying markup."""
    if source not in FEEDS or not isinstance(payload, bytes) or len(payload) > MAX_RSS_BYTES:
        raise ValueError("Unknown or oversized news feed")
    # Strict UTF-8 and no declarations avoids DTD/entity expansion or hidden encodings.
    try:
        document = payload.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("Expected a UTF-8 feed") from exc
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", document, re.I):
        raise ValueError("DTD and entity declarations are not supported")
    try:
        root = ET.fromstring(document)
    except ET.ParseError as exc:
        raise ValueError("Invalid RSS document") from exc
    channel = root.find("channel")
    if root.tag != "rss" or channel is None:
        raise ValueError("Expected an RSS channel")
    if retrieved_at.tzinfo is None:
        raise ValueError("Retrieval timestamp must be timezone-aware")
    rows = []
    for item in channel.findall("item")[:MAX_NEWS_ITEMS]:
        title = " ".join((item.findtext("title", "") or "").split())
        link = _url((item.findtext("link", "") or "").strip(), source)
        if not title or len(title) > 220 or "<" in title or ">" in title or link is None:
            continue
        try:
            stamp = _published(item.findtext("pubDate", ""))
        except (ValueError, TypeError, OverflowError):
            continue
        if not retrieved_at - timedelta(days=NEWS_AGE_DAYS) <= stamp <= retrieved_at:
            continue
        rows.append({"source": source, "published_at": stamp.isoformat(), "title": title, "url": link})
    return rows


def _topics():
    from tsppredictor.dec01_pack import load_topics  # data/news_topics.json, else built-in TOPICS
    return load_topics()


def _topic(title: str) -> dict | None:
    for label, pattern, funds, mechanism in _topics():
        if pattern.search(title):
            return {"topic": label, "funds": list(funds), "mechanism": mechanism}
    return None


def _health(cache: dict, source: str) -> dict:
    h = cache.get("health", {}).get(source) if isinstance(cache.get("health"), dict) else None
    if not isinstance(h, dict):
        return {}
    failures = h.get("failures", 0)
    return {"last_good_at": h.get("last_good_at") if isinstance(h.get("last_good_at"), str) else None,
            "failures": failures if type(failures) is int and failures >= 0 else 0}


def news_context(cache: dict | None, *, now: datetime) -> dict:
    """Revalidate cached input at display time. Context is never a model feature."""
    if not isinstance(cache, dict) or cache.get("schema_version") != 1 or not isinstance(cache.get("feeds"), dict):
        return {"state": "not loaded", "rows": [], "feeds": [
            {"name": name, "url": url, "state": "not loaded", "retrieved_at": None}
            for name, url, _ in FEEDS.values()
        ]}
    feed_states = []
    rows = {}
    for source in FEEDS:
        record = cache["feeds"].get(source)
        state = "unavailable"
        if isinstance(record, dict):
            try:
                retrieved = datetime.fromisoformat(record.get("retrieved_at", ""))
                if not timedelta(0) <= now - retrieved <= timedelta(hours=NEWS_CACHE_MAX_AGE_HOURS):
                    state = "stale or future-dated"
                elif isinstance(record.get("rows"), list):
                    state = "loaded"
                    for item in record["rows"][:MAX_NEWS_ITEMS]:
                        if not isinstance(item, dict):
                            continue
                        title = item.get("title")
                        link = _url(item.get("url"), source)
                        if not isinstance(title, str) or not title or len(title) > 220 or link is None:
                            continue
                        if "<" in title or ">" in title or any(ord(c) < 32 for c in title):
                            continue
                        try:
                            stamp = datetime.fromisoformat(item.get("published_at", ""))
                            if not now - timedelta(days=NEWS_AGE_DAYS) <= stamp <= retrieved <= now:
                                continue
                        except (ValueError, TypeError, OverflowError):
                            continue
                        topic = _topic(title)
                        if topic and link not in rows:
                            rows[link] = {
                                **topic, "title": title, "url": link, "published_at": stamp.astimezone(UTC).isoformat(),
                                "date": stamp.astimezone(ZoneInfo("America/New_York")).date().isoformat(),
                                "publisher": FEEDS[source][0],
                            }
            except (TypeError, ValueError, OverflowError):
                state = "unavailable"
        feed_states.append({"name": FEEDS[source][0], "url": FEEDS[source][1], "state": state,
                            "retrieved_at": retrieved.astimezone(UTC).isoformat() if state == "loaded" else None,
                            "last_good_at": _health(cache, source).get("last_good_at") or (record.get("retrieved_at") if isinstance(record, dict) else None),
                            "failures": _health(cache, source).get("failures", 0)})
    loaded = sum(row["state"] == "loaded" for row in feed_states)
    return {"state": "loaded" if loaded == len(FEEDS) else "partial" if loaded else "unavailable",
            "rows": sorted(rows.values(), key=lambda row: row["published_at"], reverse=True)[:8], "feeds": feed_states}


def _return(column: pd.Series, intervals: int) -> float | None:
    window = column.iloc[-intervals - 1 :].to_numpy(dtype=float, na_value=np.nan)
    if len(window) != intervals + 1 or not np.isfinite(window).all() or (window <= 0).any():
        return None
    return float(window[-1] / window[0] - 1)


def _historical(column: pd.Series, baseline: pd.Series) -> dict:
    n, wins, ties = 0, 0, 0
    # The same anchors remain when more data arrives. Never use overlapping outcomes.
    for start in range(0, len(column) - WINDOW, WINDOW):
        y = _return(column.iloc[start : start + WINDOW + 1], WINDOW)
        g = _return(baseline.iloc[start : start + WINDOW + 1], WINDOW)
        if y is None or g is None:
            continue
        n += 1
        if math.isclose(y, g, abs_tol=1e-10, rel_tol=0):
            ties += 1
        elif y > g:
            wins += 1
    if n < MIN_WINDOWS:
        return {"windows": n, "wins": None, "ties": None, "rate": None}
    return {"windows": n, "wins": wins, "ties": ties, "rate": round(wins / n, 4)}


def _band(prices: pd.DataFrame, fund: str) -> dict | None:
    from tsppredictor.dec01_pack import bootstrap_band
    try:
        return bootstrap_band(prices, fund) if fund in prices else None
    except (ValueError, KeyError, ZeroDivisionError):
        return None


def _quarter_close(as_of: str | None) -> int | None:
    if as_of is None:
        return None
    from datetime import date as _date

    from tsppredictor.calendar import project_tsp_days
    from tsppredictor.dec01_pack import quarter_close_countdown
    d = _date.fromisoformat(as_of)
    try:
        return quarter_close_countdown(d, project_tsp_days(d, _date(d.year + (d.month > 9), (d.month + 3) % 12 or 12, 28)))
    except ValueError:
        return None


def benchmark_snapshot(monthly: pd.DataFrame | None, as_of: str | None) -> dict | None:
    """Read TSP-published index returns, in percent, for one fully elapsed month."""
    if monthly is None or as_of is None or "month" not in monthly:
        return None
    periods = monthly["month"].astype(str)
    month_end = pd.to_datetime(periods.str.cat(pd.Series("-01", index=periods.index)), errors="coerce") + pd.offsets.MonthEnd()
    candidates = monthly.loc[periods.str.fullmatch(r"\d{4}-\d{2}") & month_end.le(pd.Timestamp(as_of))]
    candidates = candidates.loc[~candidates["month"].duplicated(keep=False)].sort_values("month")
    if candidates.empty:
        return None
    current = candidates.iloc[-1]
    from tsppredictor.dec01_pack import benchmark_gaps, i_benchmark_column, i_benchmark_label
    # The vendor CSV still names the I Fund benchmark column "EAFE"; pair I with its period-correct index.
    pairs = {"F": "U.S. Aggregate Index", "C": "S&P 500", "S": "DJ TSM", "I": i_benchmark_column(monthly) or "EAFE"}
    observations = []
    for fund, column in pairs.items():
        # The vendor's historical CSV header still says EAFE after the index change.
        # Do not attach a new benchmark label to an old/transition-month result.
        if fund == "I" and current["month"] <= I_FUND_BREAK[:7]:
            continue
        try:
            value = float(current[column])
            fund_value = float(current[f"{fund} Fund"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value) and math.isfinite(fund_value):
            label = i_benchmark_label(current["month"]) if fund == "I" else EXPOSURES[fund][1]
            observations.append({"fund": fund, "label": label, "index_pct": value, "fund_pct": fund_value})
    gaps = benchmark_gaps(monthly)
    return {"month": current["month"], "rows": observations, "gap_months": gaps} if observations else None


def build_reflection(prices: pd.DataFrame, news: dict | None, *, now: datetime,
                     monthly: pd.DataFrame | None = None) -> dict:
    """Compare actual fund share prices; never synthesize live indexes or action odds."""
    if now.tzinfo is None:
        raise ValueError("Reflection clock needs an explicit timezone")
    today = now.astimezone(ZoneInfo("America/New_York")).date()
    original = prices.sort_index()
    origin_day = original.index[-1].date() if len(original) else None
    if origin_day is not None and origin_day > today:
        selected = original.iloc[:0]
        state = "future-dated data"
    else:
        selected = original.loc[~original.index.duplicated(keep=False)]
        if selected.empty:
            state = "unavailable"
        else:
            age = (today - selected.index[-1].date()).days
            state = "stale" if age > PRICE_AGE_DAYS else "recent"
    g = selected["G"] if "G" in selected else pd.Series(dtype=float, index=selected.index)
    returns = {period: _return(g, period) for period in (5, WINDOW)}
    funds = []
    for fund in FUNDS:
        column = selected[fund] if fund in selected else pd.Series(dtype=float, index=selected.index)
        cohort = column.loc[I_FUND_BREAK:] if fund == "I" else column
        if fund == "I" and I_FUND_BREAK in cohort.index:
            cohort = cohort.iloc[1:]  # no transition-day valuation within a new-benchmark cohort
        history = _historical(cohort, g.reindex(cohort.index)) if fund != "G" else None
        short, longer = _return(column, 5), _return(column, WINDOW)
        quarter = _return(column, 63)
        baseline = returns[WINDOW]
        name, benchmark, risk = EXPOSURES[fund]
        funds.append({
            "fund": fund, "exposure": name, "benchmark": benchmark, "risk": risk,
            "five": short, "twenty_one": longer, "sixty_three": quarter,
            "band": _band(selected, fund) if fund != "G" else None,
            "relative": longer - baseline if fund != "G" and longer is not None and baseline is not None else None,
            "history": history,
            "first_window_anchor": cohort.index[0].date().isoformat() if len(cohort) and fund != "G" else None,
            "last_window_end": cohort.index[((len(cohort) - 1) // WINDOW) * WINDOW].date().isoformat()
                if len(cohort) > WINDOW and fund != "G" else None,
        })
    as_of = selected.index[-1].date().isoformat() if len(selected) else None
    return {
        "as_of": as_of,
        "benchmarks": benchmark_snapshot(monthly, as_of), "monthly_source": MONTHLY_SOURCE,
        "quarter_close_sessions": _quarter_close(as_of),
        "state": state,
        "price_age_days": PRICE_AGE_DAYS, "min_windows": MIN_WINDOWS, "window": WINDOW,
        "clock_as_of": today.isoformat(),
        "price_source": PRICE_SOURCE, "fund_source": FUND_SOURCE, "rules_source": RULES_SOURCE, "i_source": I_SOURCE,
        "funds": funds, "news": news_context(news, now=now),
    }
