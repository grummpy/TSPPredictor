"""Dec 7-9 connectors: off by default, "not configured" without keys, keys never from params, cached with a stale
fallback, parsers on fixtures shaped like the real feeds. No test touches the network."""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from tsppredictor.connectors import dec07_09 as c

NOW = datetime(2026, 12, 9, 15, tzinfo=UTC)
RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>FERS pay raise &amp; TSP news</title><link>https://www.fedsmith.com/2026/12/08/x/</link><pubDate>Tue, 08 Dec 2026 10:00:00 -0500</pubDate></item>
<item><title>Sunshine Act Meeting</title><link>https://www.federalregister.gov/documents/2026/12/01/a</link><pubDate>Tue, 01 Dec 2026 10:00:00 -0500</pubDate></item>
<item><title>bad link</title><link>http://insecure.example/x</link></item></channel></rss>"""
ATOM = b"""<?xml version="1.0" encoding="UTF-8"?><feed xmlns="http://www.w3.org/2005/Atom"><title>Bogleheads.org</title>
<entry><title type="html"><![CDATA[TSP: G vs F in 2027?]]></title><link href="https://www.bogleheads.org:80/forum/viewtopic.php?t=1"/><updated>2026-12-09T10:00:00-06:00</updated></entry></feed>"""
BEA = ("BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:U.S. International Trade in Goods and Services\\, November 2024\r\nDTSTART;VALUE=DATE-TIME:20250107T133000Z\r\nEND:VEVENT\r\n"
       "BEGIN:VEVENT\r\nSUMMARY:Gross Domestic Product\\, 4th Quarter and Year 2024 (Advance Estima\r\n te)\r\nDTSTART;VALUE=DATE-TIME:20250130T133000Z\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n")
TREASURY = ('Date,"1 Mo","1.5 Month","2 Mo","3 Mo","4 Mo","6 Mo","1 Yr","2 Yr","3 Yr","5 Yr","7 Yr","10 Yr","20 Yr","30 Yr"\n'
            "12/08/2026,4.29,4.32,4.36,4.37,4.47,4.54,4.71,4.83,4.81,4.85,4.92,5.01,5.42,5.38\n"
            "12/07/2026,4.28,4.32,4.36,4.37,4.46,4.54,4.68,4.79,4.78,4.84,4.91,5.01,5.41,5.37\n")


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    for s in c.SPECS.values():
        for k in ("key_env", "user_env", "url_env", "repo_env"):
            if s.get(k):
                monkeypatch.delenv(s[k], raising=False)


def test_nineteen_specs_every_one_off_by_default(tmp_path):
    assert len(c.SPECS) == 19 and {s["day"] for s in c.SPECS.values()} == {"dec07", "dec08", "dec09"}
    for cid, spec in c.SPECS.items():
        if spec["mode"] in ("local",):
            continue
        r = c.call(cid, cache=tmp_path) if spec["mode"] != "webdav" else c.webdav_put(cid, tmp_path / "x", "x")
        assert r["ran"] is False and r["reason"] == "off unless enabled"


def test_not_configured_and_keys_from_env_only(tmp_path):
    for cid, env in (("regulations_gov", "REGULATIONS_GOV_API_KEY"), ("fred_bulk", "FRED_API_KEY")):
        r = c.call(cid, enabled=True, cache=tmp_path, fetch=lambda *a: pytest.fail("must not fetch"))
        assert r == {"connector": cid, "ran": False, "reason": f"not configured: set {env}"}
    assert c.call("google_sheets_export", enabled=True)["reason"].startswith("stub:")
    reason = c.webdav_put("nextcloud_webdav", tmp_path / "x", "x", enabled=True)["reason"]
    assert reason.startswith("not configured") and all(k in reason for k in ("NEXTCLOUD_WEBDAV_URL", "NEXTCLOUD_USER", "NEXTCLOUD_APP_PASSWORD"))
    with pytest.raises(ValueError, match="environment only"):
        c.call("fedsmith_rss", enabled=True, params={"api_key": "x"})
    with pytest.raises(ValueError):
        c.call("nope")


def test_rss_atom_and_filter(tmp_path):
    rows = c.parse_feed(RSS)
    assert [r["title"] for r in rows] == ["FERS pay raise & TSP news", "Sunshine Act Meeting"]
    assert c.parse_feed(RSS, pattern=c.SPECS["frtib_meetings"]["filter"])[0]["title"] == "Sunshine Act Meeting"
    atom = c.parse_feed(ATOM)
    assert atom == [{"title": "TSP: G vs F in 2027?", "url": "https://www.bogleheads.org/forum/viewtopic.php?t=1", "published": "2026-12-09T10:00:00-06:00"}]
    with pytest.raises(ValueError, match="DTD"):
        c.parse_feed(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><rss/>')
    r = c.call("bogleheads_rss", enabled=True, fetch=lambda url, h, p: ATOM, cache=tmp_path, now=NOW)
    assert r["ran"] and not r["stale"] and "opinion" in r["label"] and "never a model input" in r["label"]


def test_cache_and_stale_fallback(tmp_path):
    ok = c.call("fedsmith_rss", enabled=True, fetch=lambda *a: RSS, cache=tmp_path, now=NOW)
    assert len(ok["rows"]) == 2 and (tmp_path / "fedsmith_rss.json").exists()

    def down(*a):
        raise ConnectionError("offline")
    stale = c.call("fedsmith_rss", enabled=True, fetch=down, cache=tmp_path)
    assert stale["stale"] and stale["rows"] == ok["rows"] and stale["retrieved_at"] == NOW.isoformat() and "offline" in stale["error"]
    empty = c.call("federal_news_network_rss", enabled=True, fetch=down, cache=tmp_path)
    assert empty["stale"] and empty["rows"] == []


def test_regulations_with_env_key(tmp_path, monkeypatch):
    monkeypatch.setenv("REGULATIONS_GOV_API_KEY", "k-test")
    seen = {}

    def fetch(url, headers, params):
        seen.update(url=url, headers=headers, params=params)
        return json.dumps({"data": [{"id": "FRTIB-2026-0001-0001", "attributes": {"title": "TSP rule", "documentType": "Rule", "postedDate": "2026-12-01"}}]}).encode()
    r = c.call("regulations_gov", enabled=True, fetch=fetch, cache=tmp_path)
    assert r["rows"][0]["url"] == "https://www.regulations.gov/document/FRTIB-2026-0001-0001"
    assert seen["headers"]["X-Api-Key"] == "k-test" and "k-test" not in json.dumps(seen["params"])
    assert "k-test" not in (tmp_path / "regulations_gov.json").read_text()


def test_bea_ics_github_fred_treasury(tmp_path, monkeypatch):
    gdp = c.call("bea_gdp_releases", enabled=True, fetch=lambda *a: BEA.encode(), cache=tmp_path)["rows"]
    assert gdp == [{"title": "Gross Domestic Product, 4th Quarter and Year 2024 (Advance Estimate)", "date": "2025-01-30", "time": "13:30 UTC"}]

    runs = {"workflow_runs": [{"name": "tests", "head_branch": "main", "status": "completed", "conclusion": "failure", "created_at": "2026-12-09T12:00:00Z", "html_url": "https://github.com/x"}]}
    seen = {}

    def gh(url, headers, params):
        seen.update(url=url, headers=headers)
        return json.dumps(runs).encode()
    r = c.call("github_actions_status", enabled=True, fetch=gh, cache=tmp_path)
    assert seen["url"] == "https://api.github.com/repos/grummpy/TSPPredictor/actions/runs" and "Authorization" not in seen["headers"]
    assert c.ci_summary(r["rows"]) == "Latest CI run (tests on main): failure."
    with pytest.raises(ValueError):
        c._pull("github_actions_status", c.SPECS["github_actions_status"], gh, {"repo": "../etc"}, NOW)

    monkeypatch.setenv("FRED_API_KEY", "f-test")
    fred = c.call("fred_bulk", enabled=True, params={"series": ["DGS10"]}, cache=tmp_path,
                  fetch=lambda url, h, p: json.dumps({"observations": [{"date": "2026-12-07", "value": "4.1"}, {"date": "2026-12-08", "value": "."}]}).encode())
    assert fred["rows"][0]["last"] == {"date": "2026-12-07", "value": 4.1} and "FRED terms" in fred["label"]
    assert "f-test" not in (tmp_path / "fred_bulk.json").read_text()
    assert c.call("fred_bulk", enabled=True, params={"series": ["bad id!"]}, cache=tmp_path, fetch=lambda *a: b"{}")["stale"]

    urls = []
    tr = c.call("treasury_yield_curve", enabled=True, params={"year": 2026}, cache=tmp_path, fetch=lambda url, h, p: urls.append(url) or TREASURY.encode())
    assert "daily-treasury-rates.csv/2026/all" in urls[0] and tr["rows"][0]["date"] == "2026-12-07"
    snap = c.yield_curve_snapshot(tr["rows"])
    assert snap["date"] == "2026-12-08" and snap["spread_10y_3m"] == 0.64 and snap["inverted"] is False


def test_https_only():
    for bad in ("http://x.example/", "https://user:pw@x.example/", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            c._https_only(bad)


def test_webdav_put_get(tmp_path, monkeypatch):
    monkeypatch.setenv("KOOFR_USER", "me@example.com")
    monkeypatch.setenv("KOOFR_APP_PASSWORD", "app-pw")
    calls = []

    class Resp:
        status_code = 201
        content = b'{"kind":"tsp_decision_journal"}'

        def raise_for_status(self):
            pass

    class Session:
        def put(self, url, data, auth, timeout):
            calls.append(("put", url, auth, data))
            return Resp()

        def get(self, url, auth, timeout):
            calls.append(("get", url, auth))
            return Resp()
    f = tmp_path / "j.json"
    f.write_text("{}")
    r = c.webdav_put("koofr_webdav", f, "TSP/tsp-journal.json", enabled=True, session=Session())
    assert r["uploaded"] == "TSP/tsp-journal.json" and calls[0][1] == "https://app.koofr.net/dav/Koofr/TSP/tsp-journal.json"
    assert calls[0][2] == ("me@example.com", "app-pw")
    with pytest.raises(ValueError):
        c.webdav_put("koofr_webdav", f, "../x", enabled=True, session=Session())
    got = c.webdav_get("koofr_webdav", "TSP/tsp-journal.json", tmp_path / "in.json", enabled=True, session=Session())
    assert got["bytes"] == len(Resp.content) and (tmp_path / "in.json").read_bytes() == Resp.content
    monkeypatch.setenv("KOOFR_WEBDAV_URL", "http://insecure.example/dav")
    with pytest.raises(ValueError):
        c.webdav_put("koofr_webdav", f, "x", enabled=True, session=Session())


def test_offline_writers(tmp_path):
    entries = [{"id": "journal-abc12345", "date": "2026-12-01", "fund": "C", "confidence": 0.5, "reason": "plan", "tags": ["news"]}]
    r = c.logseq_export(entries, tmp_path / "graph")
    page = next((tmp_path / "graph" / "pages").glob("*.md")).read_text()
    assert r["pages"] == 1 and "id:: journal-abc12345" in page and "tags:: tsp-journal, news" in page
    g = c.gnucash_csv([{"fund": "C", "date": "2026-12-01", "tags": ["a", "b"]}], tmp_path / "x.csv")
    assert (tmp_path / "x.csv").read_text().splitlines() == ["date,fund,tags", "2026-12-01,C,a;b"] and g["rows"] == 1

    from tsppredictor.data.release_calendar import Release
    ics = c.release_dates_ics([Release("bls_cpi", "2026-11", __import__("datetime").date(2026, 12, 10), "bls-ics", None), {"title": "GDP", "date": "2026-12-23"}], tmp_path / "r.ics")
    assert "SUMMARY:CPI release (2026-11)" in ics and "DTSTART;VALUE=DATE:20261223" in ics and (tmp_path / "r.ics").exists()
    items = c.transfer_window_items(["2027-01", "2026-12"])
    assert items[0]["date"] == "2027-01-04" and items[1]["date"] == "2026-12-01"
    script = c.reminders_applescript(items + [{"title": 'Say "hi"', "date": "2027-02-01"}])
    assert script.startswith("-- Review") and 'tell application "Reminders"' in script and 'Say \\"hi\\"' in script and "set year of d to 2027" in script


def test_stubs_send_nothing():
    s = c.sheets_payload([{"fund": "C", "ret": 0.1}])
    assert s["stub"] and s["values"] == [["fund", "ret"], ["C", 0.1]]
    h = c.hud_payload({"as_of": "2026-10-05", "funds": [{"fund": "C", "twenty_one": 0.01}]})
    assert h["stub"] and "not financial advice" in h["not_advice"] and h["funds"][0]["fund"] == "C"
    assert set(c.STUBS) == {cid for cid, s in c.SPECS.items() if s["mode"] == "stub"}
