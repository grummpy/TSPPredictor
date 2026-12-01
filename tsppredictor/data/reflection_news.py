"""Explicit, no-key official RSS refresh. No news network access during a build."""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from tsppredictor.paths import cache_dir
from tsppredictor.reflection import FEEDS, MAX_RSS_BYTES, parse_feed

MAX_CACHE_BYTES = 1_000_000


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, newurl):
        raise URLError("Feed redirected; validate the official endpoint before updating it")


def _fetch(url: str) -> bytes:
    if url not in {feed[1] for feed in FEEDS.values()}:
        raise ValueError("Official feed URL is not allowlisted")
    request = Request(url, headers={"User-Agent": "TSPPredictor/0.1 (optional public economic headlines)",
                                   "Accept": "application/rss+xml, application/xml, text/xml"})
    with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=7) as response:
        return response.read(MAX_RSS_BYTES + 1)


def _path() -> Path:
    return cache_dir() / "reflection-news.json"


def load_cached_news(path: Path | None = None) -> dict | None:
    path = _path() if path is None else path
    try:
        with path.open("rb") as handle:
            value = handle.read(MAX_CACHE_BYTES + 1)
        if len(value) > MAX_CACHE_BYTES:
            return None
        value = json.loads(value)
        return value if isinstance(value, dict) and value.get("schema_version") == 1 else None
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None


def refresh_news(*, fetch=_fetch, now=None, path: Path | None = None) -> dict:
    path = _path() if path is None else path
    clock = now or (lambda: datetime.now(UTC))
    previous = (load_cached_news(path) or {}).get("feeds")
    previous = previous if isinstance(previous, dict) else {}
    updated = {key: previous[key] for key in FEEDS if key in previous}
    old_health = (load_cached_news(path) or {}).get("health")
    health = {k: v for k, v in (old_health or {}).items() if k in FEEDS and isinstance(v, dict)}
    outcome = {}
    for key, (_, url, _) in FEEDS.items():
        try:
            raw = fetch(url)
            stamp = clock().astimezone(UTC)
            rows = parse_feed(raw, key, retrieved_at=stamp)
            updated[key] = {"retrieved_at": stamp.isoformat(), "rows": rows}
            outcome[key] = {"status": "updated", "parsed": len(rows)}
            health[key] = {"last_good_at": stamp.isoformat(), "failures": 0, "last_error": None}
        except (OSError, ValueError, TypeError) as exc:
            outcome[key] = {"status": "refresh failed; previous cache retained" if key in updated else "refresh failed"}
            h = dict(health.get(key) or {})
            h["failures"] = int(h.get("failures", 0)) + 1
            h["last_error"] = type(exc).__name__[:80]
            h.setdefault("last_good_at", (updated.get(key) or {}).get("retrieved_at"))
            health[key] = h
    if any(row["status"] == "updated" for row in outcome.values()) or (updated and path.exists()):
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"schema_version": 1, "feeds": updated, "health": health}, ensure_ascii=False)
        if len(text.encode()) > MAX_CACHE_BYTES:
            raise ValueError("News cache exceeded local size budget; previous cache retained")
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(text)
                handle.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    return outcome
