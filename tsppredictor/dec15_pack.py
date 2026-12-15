"""Dec 15, 2026 idea pack: TSP Predictor section (improvements, functions, add-ons, connector helpers).

Educational decision support, not financial advice. Offline and deterministic: nothing in this module makes a
network call, reads a TSP account, sends anything, or invents a number. Every figure comes from the bundled
TSP.gov snapshot, a file you point at, or a rule quoted from the source named beside it. Example inputs (a salary,
a loan, a birth year) are labelled as examples and are yours to replace. The bundled share prices end 2026-10-05;
run `tsp update` yourself to extend them.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import FUNDS
from tsppredictor.dec03_pack import _page, _table
from tsppredictor.dec13_pack import EDU
from tsppredictor.dec14_pack import _esc, line_chart_svg

ILLUSTRATION = "Illustration only, not advice. Past returns do not predict future returns."
SMALL_N = 20  # fewer observations than this is flagged as thin, never as a finding


def _frac(x: float, digits: int = 4) -> float:
    return round(float(x), digits)


def _dollars(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    return f"{sign}${abs(cents) / 100:,.2f}"


def _need_cents(**kw) -> None:
    for name, v in kw.items():
        if type(v) is not int or v < 0:
            raise ValueError(f"{name} must be whole cents, zero or more")


# ================================================================ improvements
# ---- I2 ensemble ablation: re-score the ensemble with each member removed
ENSEMBLE_MEMBERS = ("logistic", "rule", "hgb")


def ensemble_ablation(features: pd.DataFrame, prices: pd.DataFrame, h: int = 1, lag: int = 1, cadence: str = "monthly",
                      fit_hgb: bool = True, columns: list[str] | None = None) -> dict:
    """I2: rebuild the walk-forward ensemble from its own members, then again with each one removed, and score every
    variant over the SAME out-of-sample window (the full ensemble's). Uses the build's own functions (refit schedule,
    probability average, policy, transfer-limited simulation); nothing is re-tuned per variant. Descriptive only:
    one path per variant, no interval, so a small gap between rows is not evidence that a member helps or hurts."""
    from tsppredictor.backtest.metrics import annualized_vol, cagr, max_drawdown
    from tsppredictor.backtest.walkforward import forward_excess
    from tsppredictor.build import _finite_start, _simulate
    from tsppredictor.features.spec import model_feature_names
    from tsppredictor.models.ensemble import average_probabilities, best_rule_probabilities, policy_over_folds
    from tsppredictor.models.ml import walk_forward_models
    from tsppredictor.models.rules import all_rules

    cols = columns or [c for c in model_feature_names() if c in features.columns]
    labels, excess = forward_excess(prices, h, lag)
    ml = walk_forward_models(features, labels, cols, h=h, lag=lag, cadence=cadence, fit_hgb=fit_hgb)
    rule_p, _which = best_rule_probabilities(all_rules(features), labels, h, lag)
    members = {"logistic": ml["logistic"], "rule": rule_p}
    if fit_hgb:
        members["hgb"] = ml["hgb"]
    if len(members) < 2:
        raise ValueError("an ablation needs at least two ensemble members")
    dates = pd.DatetimeIndex(features.index)
    periods = 252 if cadence == "daily" else 12
    min_hold = 21 if cadence == "daily" else 1

    def policy(names: Sequence[str]) -> np.ndarray:
        p = average_probabilities(*[members[n] for n in names])
        return policy_over_folds(p, excess, ml["retrain_points"], h, lag, prices)[0]

    variants = {"full ensemble": policy(list(members))}
    for gone in members:
        variants[f"without {gone}"] = policy([n for n in members if n != gone])
    start = _finite_start(variants["full ensemble"])
    if start is None:
        raise ValueError("the full ensemble produced no out-of-sample decisions")
    rows = []
    for name, matrix in variants.items():
        sim = _simulate(dates, prices, matrix, lag, min_hold, start)
        wealth = np.asarray(sim["wealth"], dtype=float)[start:]
        wd = dates[start:]
        weights = np.asarray(sim["weights"], dtype=float)[start:]
        chosen = np.argmax(weights, axis=1)
        rows.append({"variant": name, "cagr": _frac(cagr(wealth, wd)), "max_drawdown": _frac(max_drawdown(wealth)[0]),
                     "ann_vol": _frac(annualized_vol(np.r_[0.0, wealth[1:] / wealth[:-1] - 1.0], periods)),
                     "fund_changes": int(np.count_nonzero(np.diff(chosen))),
                     "final_wealth": _frac(wealth[-1], 4)})
    base = rows[0]["cagr"]
    for r in rows:
        r["cagr_vs_full_pp"] = _frac((r["cagr"] - base) * 100, 2)
    return {"window": {"start": str(dates[start].date()), "end": str(dates[-1].date()), "periods": len(dates) - start},
            "cadence": cadence, "h": h, "lag": lag, "members": list(members), "rows": rows,
            "note": ("Each variant is one historical path over the same window. Differences are descriptive: no interval is "
                     "claimed, the window is short, and a member that looks useless here may matter in another period. " + EDU)}


def ensemble_ablation_page(result: Mapping) -> str:
    w = result["window"]
    body = (f"<p>{_esc(result['cadence'])} cadence, horizon {result['h']}, execution lag {result['lag']}. Out-of-sample window "
            f"{_esc(w['start'])} to {_esc(w['end'])} ({w['periods']} periods). Members: {_esc(', '.join(result['members']))}.</p>"
            + _table([{"variant": r["variant"], "CAGR": f"{r['cagr'] * 100:+.2f}%", "vs full (pp)": f"{r['cagr_vs_full_pp']:+.2f}",
                       "max drawdown": f"{r['max_drawdown'] * 100:.1f}%", "ann. vol": f"{r['ann_vol'] * 100:.1f}%",
                       "fund changes": r["fund_changes"]} for r in result["rows"]]))
    return _page("Ensemble ablation table", body, result["note"])


# ---- I3 regime transition matrix
def regime_transition_matrix(labels: pd.Series, min_runs: int = SMALL_N) -> dict:
    """I3: how often the rule regime moves from one label to another. Two views of the same labels:
    session-to-session (so 'stay' dominates) and run-to-run (given a change, where it went). 'Unavailable' sessions
    are dropped before counting, so a gap never counts as a regime change. Rows with fewer than min_runs exits are thin."""
    s = pd.Series(labels).dropna()
    s = s[s != "Unavailable"]
    if len(s) < 2:
        raise ValueError("need at least two labelled sessions")
    vals = s.astype(str).to_numpy()
    states = sorted(set(vals))
    sess = {a: dict.fromkeys(states, 0) for a in states}
    for a, b in zip(vals[:-1], vals[1:], strict=True):
        sess[a][b] += 1
    runs = [vals[0]]
    lengths = [1]
    for v in vals[1:]:
        if v == runs[-1]:
            lengths[-1] += 1
        else:
            runs.append(v)
            lengths.append(1)
    run = {a: dict.fromkeys(states, 0) for a in states}
    for a, b in zip(runs[:-1], runs[1:], strict=True):
        run[a][b] += 1

    def probs(counts):
        out = {}
        for a, row in counts.items():
            tot = sum(row.values())
            out[a] = {b: (_frac(n / tot) if tot else None) for b, n in row.items()}
        return out

    exits = {a: sum(row.values()) for a, row in run.items()}
    avg_len = {a: _frac(float(np.mean([n for r, n in zip(runs, lengths, strict=True) if r == a])), 1) for a in states}
    return {"states": states, "session_counts": sess, "session_probs": probs(sess), "run_counts": run, "run_probs": probs(run),
            "stay_prob": {a: (_frac(sess[a][a] / sum(sess[a].values())) if sum(sess[a].values()) else None) for a in states},
            "avg_run_sessions": avg_len, "exits": exits, "thin": [a for a in states if exits[a] < min_runs],
            "n_sessions": len(vals), "n_runs": len(runs), "first": str(s.index[0])[:10], "last": str(s.index[-1])[:10],
            "note": f"Counts of what already happened to the rule labels; a row with under {min_runs} exits is thin. " + EDU}


def regime_labels_from_snapshot(snap) -> pd.Series:
    """The bundled rule regime label for every session (same feature build as the report, no optional caches)."""
    from tsppredictor.features.pipeline import build_features
    from tsppredictor.models.regimes import rule_regime_labels

    prices = snap.daily[list(FUNDS)]
    feats = build_features(prices, snap.h15, snap.bls, snap.gpr_daily, snap.events)
    return rule_regime_labels(feats)


def regime_transition_page(res: Mapping) -> str:
    def grid(key_counts, key_probs, title):
        head = "<tr><th>from \\ to</th>" + "".join(f"<th>{_esc(b)}</th>" for b in res["states"]) + "</tr>"
        rows = ""
        for a in res["states"]:
            tds = ""
            for b in res["states"]:
                p, n = res[key_probs][a][b], res[key_counts][a][b]
                shade = 0 if p is None else p
                label = "" if p is None else f"{p * 100:.1f}%"
                tds += f"<td style='background:rgba(60,130,182,{shade:.2f})' title='{n} times'>{label} <small>({n})</small></td>"
            thin = " (thin)" if a in res["thin"] else ""
            rows += f"<tr><th>{_esc(a)}{thin}</th>{tds}</tr>"
        return f"<h2>{_esc(title)}</h2><table>{head}{rows}</table>"

    body = (f"<p>{res['n_sessions']} labelled sessions, {res['n_runs']} runs, {_esc(res['first'])} to {_esc(res['last'])}.</p>"
            + grid("run_counts", "run_probs", "Given a change, where did it go (run to run)")
            + grid("session_counts", "session_probs", "Next session (session to session)"))
    return _page("Regime transition matrix", body, res["note"])


# ---- I5 H.15 gap note
def h15_gap_note(h15: pd.DataFrame, trading_days: pd.DatetimeIndex, columns: Sequence[str] | None = None) -> dict:
    """I5: where the H.15 series has no value. For each column: blank rows (the file lists the day, no rate published, as on
    a holiday), weekdays absent from the file, the longest gap, and how many TSP sessions had to use an older H.15 value
    (the feature join carries the last published value forward). Counts only; nothing is filled in here."""
    from tsppredictor.data.snapshot import clean_h15

    frame = clean_h15(h15)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date").sort_index()
    cols = list(columns or [c for c in frame.columns if c != "effr"] + (["effr"] if "effr" in frame.columns else []))
    sessions = pd.DatetimeIndex(trading_days)
    out = {}
    for col in cols:
        s = frame[col]
        first, last = s.first_valid_index(), s.last_valid_index()
        if first is None:
            out[col] = {"available": False}
            continue
        window = s.loc[first:last]
        blank = window.index[window.isna()]
        absent = pd.bdate_range(first, last).difference(window.index)
        gaps = sorted(set(blank) | set(absent))
        spans: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
        for d in gaps:
            if spans and np.busday_count(spans[-1][1].date(), d.date()) <= 1:
                spans[-1] = (spans[-1][0], d, spans[-1][2] + 1)
            else:
                spans.append((d, d, 1))
        published = s.dropna().index
        live = sessions[(sessions >= first)]
        pos = published.searchsorted(live, side="right") - 1
        carried = int(np.count_nonzero(published[np.clip(pos, 0, None)] != live))
        stale_tail = int(np.busday_count(last.date(), sessions[-1].date())) if sessions[-1] > last else 0
        out[col] = {"available": True, "first": str(first.date()), "last": str(last.date()), "published_days": int(len(published)),
                    "blank_rows": int(len(blank)), "absent_weekdays": int(len(absent)),
                    "longest_gap_days": max((n for _a, _b, n in spans), default=0),
                    "gap_spans_recent": [{"from": str(a.date()), "to": str(b.date()), "days": n} for a, b, n in spans[-5:]],
                    "sessions_using_older_value": carried, "weekdays_behind_latest_session": stale_tail}
    notes = []
    for col, v in out.items():
        if not v.get("available"):
            notes.append(f"{col}: no published values.")
            continue
        notes.append(f"{col}: {v['blank_rows']} blank and {v['absent_weekdays']} absent weekdays between {v['first']} and {v['last']}; "
                     f"{v['sessions_using_older_value']} TSP sessions use an older value carried forward"
                     + (f"; the series ends {v['weekdays_behind_latest_session']} weekdays before the latest TSP session." if v["weekdays_behind_latest_session"] else "."))
    return {"series": out, "notes": notes, "note": "A gap is labelled, never filled. A blank row is usually a federal holiday. " + EDU}


# ---- I6 LocalSend receipt
def localsend_receipt(path: Path, host: str, *, device: str | None = None, result: Mapping | None = None,
                      error: str | None = None, now: datetime | None = None) -> dict:
    """I6: what was sent, to which device, with a hash of the exact bytes. status is 'sent' only when LocalSend's own
    upload call returned; any failure is recorded as 'failed' with the reason (never a silent success)."""
    data = Path(path).read_bytes()
    sent = result is not None and bool(result.get("sent")) and error is None
    return {"at": (now or datetime.now(UTC)).astimezone().isoformat(timespec="seconds"), "file": Path(path).name, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "device": device or "(unnamed)", "host": host,
            "status": "sent" if sent else "failed", "error": None if sent else (error or "LocalSend did not confirm the upload")}


def append_receipt(user_dir: Path, receipt: Mapping) -> Path:
    """Append one receipt line to localsend_receipts.jsonl (kept next to the journal, never uploaded anywhere)."""
    p = Path(user_dir) / "localsend_receipts.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(receipt), sort_keys=True) + "\n")
    return p


def read_receipts(user_dir: Path) -> list[dict]:
    p = Path(user_dir) / "localsend_receipts.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # a torn last line is skipped, not repaired
    return out


def send_with_receipt(send, path: Path, host: str, user_dir: Path, *, device: str | None = None, **kw) -> dict:
    """Call a LocalSend sender (connectors.localsend.send_file) and always write a receipt, success or failure."""
    try:
        result = send(path, host, **kw)
    except Exception as exc:
        append_receipt(user_dir, localsend_receipt(path, host, device=device, error=str(exc)[:200]))
        raise
    receipt = localsend_receipt(path, host, device=device, result=result)
    append_receipt(user_dir, receipt)
    return {**result, "receipt": receipt}


# ---- I8 model fact sheets
_FEATURE_REF = re.compile(r"features\[\"([a-z0-9_]+)\"\]")
_FEATURE_FSTRING = re.compile(r"features\[f\"\{[a-z_]+\}([a-z0-9_]+)\"\]")  # e.g. features[f"{fund}_dual_mom"]


def model_fact_sheets(features: pd.DataFrame | None = None, picks: Mapping[str, pd.Series] | None = None) -> list[dict]:
    """I8: one card per model (each bundled rule, the logistic model, gradient boosting and the ensemble). Data, features and
    weaknesses are read from the code and the feature dictionary, not typed here: a rule's features come from its own source,
    each feature's publication lag and vintage caveat come from features/spec.py, and the data window comes from the
    frames you pass. Weaknesses are limited to what those sources state."""
    from tsppredictor.features.spec import FEATURES, model_feature_names
    from tsppredictor.models.ml import retrain_start_points
    from tsppredictor.models.rules import RULES

    spec = {f.name: f for f in FEATURES}
    cards = []

    def caveats(names):
        out = []
        for n in names:
            f = spec.get(n)
            if f is None:
                continue
            if re.search(r"latest vintage|not a real-time", f.description, re.I):
                out.append(f"{n}: {f.description}")
        return out

    def window(frame_or_series):
        if frame_or_series is None or len(frame_or_series) == 0:
            return None
        idx = frame_or_series.dropna().index if isinstance(frame_or_series, pd.Series) else frame_or_series.index
        return {"first": str(idx[0])[:10], "last": str(idx[-1])[:10], "rows": int(len(idx))}

    for key, (title, fn) in RULES.items():
        src = inspect.getsource(fn)
        used = set(_FEATURE_REF.findall(src))
        for suffix in _FEATURE_FSTRING.findall(src):  # a templated name stands for every feature that ends that way
            used.update(n for n in spec if n.endswith(suffix) and n[: -len(suffix)].isalpha() and len(n) - len(suffix) == 1)
        used = sorted(used)
        pk = (picks or {}).get(title)
        cards.append({"id": key, "name": title, "kind": "rule", "what": " ".join((fn.__doc__ or "").split()),
                      "data": [{"feature": n, "source": spec[n].source, "publication_lag": spec[n].publication_lag} for n in used if n in spec],
                      "unknown_features": [n for n in used if n not in spec],
                      "period": window(pk[pk != "Unavailable"] if pk is not None else None),
                      "weaknesses": caveats(used) + ["Fixed rule, not fitted: it cannot adapt, and was written after seeing history."]})
    model_names = model_feature_names()
    all_caveats = caveats(model_names)
    base = window(features)
    for key, name, what, extra in (
        ("logistic", "Logistic model", "Multinomial logistic regression refit on past rows only.",
         ["Linear in the features; refit on purged past rows only, so early folds see little data."]),
        ("hgb", "Gradient boosting", "Histogram gradient boosting refit on past rows only.",
         ["Small data for a flexible model: tree depth is capped, but it can still fit noise."]),
        ("ensemble", "Ensemble", "Average of the finite member probabilities (logistic, best purged rule, gradient boosting).",
         ["Averaging does not remove a shared blind spot; a missing member is not counted, so early rows rest on fewer members."])):
        cards.append({"id": key, "name": name, "kind": "model", "what": what, "data": {"features_in_model": len(model_names), "names": model_names},
                      "unknown_features": [], "period": base, "weaknesses": all_caveats[:6] + extra,
                      "more_caveats_in_feature_dictionary": max(0, len(all_caveats) - 6)})
    if features is not None and len(features):
        d_first = retrain_start_points(pd.DatetimeIndex(features.index), 21, 1, "daily")
        for c in cards:
            if c["kind"] == "model" and d_first:
                c["first_daily_refit_row"] = int(d_first[0])
    return cards


def model_fact_sheets_page(cards: Iterable[Mapping]) -> str:
    parts = []
    for c in cards:
        data = c["data"]
        if isinstance(data, dict):
            data_html = f"<p>{data['features_in_model']} model features (see the feature dictionary on the Methods page).</p>"
        else:
            data_html = _table(data) if data else "<p>No features read.</p>"
        per = c.get("period")
        per_html = f"<p>Data window: {_esc(per['first'])} to {_esc(per['last'])} ({per['rows']} rows).</p>" if per else "<p>Data window: not supplied.</p>"
        weak = "<ul>" + "".join(f"<li>{_esc(w)}</li>" for w in c["weaknesses"]) + "</ul>"
        parts.append(f"<section><h2>{_esc(c['name'])} <small>({_esc(c['kind'])})</small></h2><p>{_esc(c['what'])}</p>{data_html}{per_html}"
                     f"<h3>Known weaknesses</h3>{weak}</section>")
    return _page("Model fact sheets", "".join(parts), "Read from the code and the feature dictionary. " + EDU)


# ---- I10 report card search (Python side; the browser box is in app.js)
class _CardParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.page = None
        self.cards: list[dict] = []
        self._cur = None
        self._depth = 0
        self._in_h2 = False
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "section" and "page" in (a.get("class") or "").split():
            self.page = a.get("id")
        if tag in ("script", "style"):
            self._skip += 1
        if tag == "article" and "card" in (a.get("class") or "").split() and self._cur is None:
            self._cur = {"page": self.page, "id": a.get("id"), "title": "", "text": []}
            self._depth = 1
            return
        if self._cur is not None:
            if tag == "article":
                self._depth += 1
            if tag == "h2":
                self._in_h2 = True

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        if self._cur is not None:
            if tag == "h2":
                self._in_h2 = False
            if tag == "article":
                self._depth -= 1
                if self._depth == 0:
                    self._cur["text"] = " ".join(" ".join(self._cur["text"]).split())
                    self.cards.append(self._cur)
                    self._cur = None

    def handle_data(self, data):
        if self._cur is not None and not self._skip:
            if self._in_h2 and not self._cur["title"]:
                self._cur["title"] = data.strip()
            self._cur["text"].append(data)


def report_cards(html_text: str) -> list[dict]:
    """I10: every card of the built report (page id, id, heading, plain text) so a search can run offline."""
    p = _CardParser()
    p.feed(html_text)
    return p.cards


def search_cards(cards: Iterable[Mapping], query: str, limit: int = 20) -> list[dict]:
    """Cards whose heading or text contains every word of the query (case-insensitive). Heading hits rank first."""
    words = [w for w in re.split(r"\s+", query.lower().strip()) if w]
    if not words:
        raise ValueError("type at least one word to search for")
    hits = []
    for c in cards:
        title, text = c["title"].lower(), c["text"].lower()
        if all(w in title or w in text for w in words):
            score = sum(w in title for w in words) * 50 + sum(text.count(w) for w in words)
            i = min(text.find(w) for w in words if w in text) if any(w in text for w in words) else 0
            hits.append({"page": c["page"], "id": c["id"], "title": c["title"], "score": score,
                         "snippet": c["text"][max(0, i - 40): i + 120]})
    return sorted(hits, key=lambda h: (-h["score"], h["title"]))[:limit]


# ================================================================ functions
# ---- F11 C-S spread tracker
def cs_spread_tracker(prices: pd.DataFrame, window: int = 63, start: str | None = None) -> dict:
    """F11: C Fund relative to S Fund over time. 'relative' is C divided by S, both rebased to 100 at the first common
    session; 'rolling' is C's trailing return minus S's over `window` sessions (positive: C ahead). Share prices only."""
    if window < 2:
        raise ValueError("window must be at least 2 sessions")
    px = prices[["C", "S"]].dropna()
    if start:
        px = px.loc[start:]
    if len(px) <= window:
        raise ValueError("not enough common C and S history for that window")
    rel = (px["C"] / px["C"].iloc[0]) / (px["S"] / px["S"].iloc[0]) * 100.0
    roll = (px["C"].pct_change(window) - px["S"].pct_change(window)).dropna()
    sign = np.sign(roll.to_numpy())
    flips = int(np.count_nonzero(np.diff(sign[sign != 0]) != 0))
    return {"relative": rel, "rolling": roll, "window": window,
            "summary": {"first": str(px.index[0].date()), "last": str(px.index[-1].date()), "sessions": int(len(px)),
                        "relative_end": _frac(rel.iloc[-1], 2), "c_ahead_share": _frac((roll > 0).mean()),
                        "lead_changes": flips, "latest_rolling_pp": _frac(roll.iloc[-1] * 100, 2),
                        "largest_c_lead_pp": _frac(roll.max() * 100, 2), "largest_s_lead_pp": _frac(-roll.min() * 100, 2)},
            "note": "A relative-performance history, not a signal: which fund led over a past window says little about the next one. " + EDU}


def cs_spread_page(res: Mapping) -> str:
    s = res["summary"]
    rel = res["relative"].to_frame("C relative to S (100 = first day)")
    roll = (res["rolling"] * 100).to_frame(f"C minus S, trailing {res['window']} sessions (pp)")
    body = (f"<p>{_esc(s['first'])} to {_esc(s['last'])}, {s['sessions']} common sessions. C was ahead over the trailing window "
            f"{s['c_ahead_share'] * 100:.0f}% of the time; the lead changed hands {s['lead_changes']} times.</p>"
            + line_chart_svg(rel, "C relative to S") + line_chart_svg(roll, "Rolling difference (percentage points)"))
    return _page("C vs S spread tracker", body, res["note"])


# ---- F12 return calendar heatmap
def return_calendar(monthly: pd.DataFrame, fund: str) -> dict:
    """F12: official TSP monthly returns for one fund as a year x month grid. Missing months stay blank and a year's
    compounded total is shown only when all 12 months exist."""
    col = f"{fund} Fund" if len(fund) == 1 else fund
    if col not in monthly:
        raise ValueError(f"unknown fund {fund!r}")
    ser = pd.to_numeric(monthly.set_index(monthly["month"].astype(str).str.slice(0, 7))[col], errors="coerce")
    ser = ser[~ser.index.duplicated(keep="last")]
    years = sorted({int(m[:4]) for m in ser.index})
    grid, totals = {}, {}
    for y in years:
        row = {mo: (None if pd.isna(ser.get(f"{y}-{mo:02d}")) else float(ser[f"{y}-{mo:02d}"])) for mo in range(1, 13)}
        grid[y] = row
        vals = list(row.values())
        totals[y] = (_frac((np.prod([1 + v / 100 for v in vals]) - 1) * 100, 2) if all(v is not None for v in vals) else None)
    flat = [v for r in grid.values() for v in r.values() if v is not None]
    return {"fund": fund, "grid": grid, "year_totals_pct": totals, "months": len(flat), "best_pct": max(flat) if flat else None,
            "worst_pct": min(flat) if flat else None, "note": "Official monthly returns as published; blank means no value. " + EDU}


def return_calendar_html(cal: Mapping) -> str:
    peak = max(abs(cal["best_pct"] or 0), abs(cal["worst_pct"] or 0)) or 1.0
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    head = "<tr><th>Year</th>" + "".join(f"<th>{n}</th>" for n in names) + "<th>Year</th></tr>"
    body = ""
    for y, row in cal["grid"].items():
        tds = ""
        for mo in range(1, 13):
            v = row[mo]
            if v is None:
                tds += "<td style='background:#eee'>&ndash;</td>"
            else:
                tone = "60,160,90" if v >= 0 else "200,60,40"
                tds += f"<td style='background:rgba({tone},{min(1.0, abs(v) / peak):.2f})' title='{v:+.2f}%'>{v:+.1f}</td>"
        tot = cal["year_totals_pct"][y]
        body += f"<tr><th>{y}</th>{tds}<td>{'' if tot is None else format(tot, '+.1f')}</td></tr>"
    return f"<table class='return-calendar'>{head}{body}</table>"


# ---- F13 post-transfer adverse move study
def post_ift_adverse_moves(entries: Iterable[Mapping], prices: pd.DataFrame, days: int = 21) -> dict:
    """F13: for each journal entry, the largest drop below the decision-day close in the next `days` sessions (the same
    base close as the journal outcome table: the last close at or before the decision). A window still running is reported
    so far and marked partial; an entry before any price is 'no_price'. Fund share prices only; the date of the actual
    posting and your fills are not modelled."""
    idx = pd.DatetimeIndex(prices.index)
    rows = []
    for e in entries:
        fund = e["fund"]
        decided = pd.Timestamp(e["date"])
        start = int(idx.searchsorted(decided, side="right"))
        if start == 0 or fund not in prices:
            rows.append({"id": str(e.get("id", "")), "date": str(e["date"])[:10], "fund": fund, "status": "no_price"})
            continue
        base_i = start - 1
        px = prices[fund].to_numpy(dtype=float)
        stop = min(base_i + days, len(idx) - 1)
        if stop == base_i or not np.isfinite(px[base_i]):
            rows.append({"id": str(e.get("id", "")), "date": str(e["date"])[:10], "fund": fund, "status": "pending"})
            continue
        path = px[base_i + 1: stop + 1] / px[base_i] - 1.0
        k = int(np.nanargmin(path))
        rows.append({"id": str(e.get("id", "")), "date": str(e["date"])[:10], "fund": fund, "base_close": str(idx[base_i].date()),
                     "status": "complete" if base_i + days <= len(idx) - 1 else "partial", "sessions_seen": int(len(path)),
                     "worst_move": _frac(min(0.0, float(path[k]))), "worst_on": str(idx[base_i + 1 + k].date()),
                     "end_move": _frac(float(path[-1])), "ever_below_entry": bool(path[k] < 0)})
    done = [r for r in rows if r["status"] in ("complete", "partial")]
    worst = min(done, key=lambda r: r["worst_move"]) if done else None
    return {"days": days, "rows": rows, "entries": len(rows), "scored": len(done), "small_sample": len(done) < SMALL_N,
            "worst": worst, "share_ever_below": (_frac(sum(r["ever_below_entry"] for r in done) / len(done)) if done else None),
            "note": "A look back at what the share price did after each decision. It says nothing about the next one. " + EDU}


# ---- F14 resampled equity ribbons
def equity_ribbons(returns: pd.Series, n_boot: int = 500, block: int = 21, seed: int = 0, quantiles=(5, 25, 75, 95),
                   max_points: int = 400) -> dict:
    """F14: bands around one equity curve from resampled history. Blocks of `block` consecutive returns are drawn at random
    (same seed, same bands) and compounded; the band at each date is the chosen percentiles across the resamples. It shows
    how much of the curve depends on the order of returns. It is not a forecast and not a probability."""
    r = pd.Series(returns).dropna().astype(float)
    n = len(r)
    if n < block * 4:
        raise ValueError("need at least four blocks of history")
    if not 1 <= n_boot <= 5000 or block < 1 or any(not 0 < q < 100 for q in quantiles) or list(quantiles) != sorted(quantiles):
        raise ValueError("n_boot must be 1 to 5000, block at least 1, quantiles ascending inside (0, 100)")
    rng = np.random.default_rng(seed)
    vals = r.to_numpy()
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    take = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    paths = np.cumprod(1.0 + vals[take], axis=1)
    bands = np.percentile(paths, list(quantiles), axis=0)
    actual = np.cumprod(1.0 + vals)
    keep = np.unique(np.linspace(0, n - 1, min(n, max_points)).astype(int))
    return {"dates": [str(d.date()) for d in r.index[keep]], "actual": actual[keep].round(6).tolist(),
            "quantiles": list(quantiles), "bands": {str(q): bands[i][keep].round(6).tolist() for i, q in enumerate(quantiles)},
            "n_boot": n_boot, "block": block, "seed": seed, "sessions": n,
            "actual_end": _frac(actual[-1], 4), "share_resamples_below_actual_end": _frac(float((paths[:, -1] < actual[-1]).mean())),
            "note": f"{n_boot} resamples of {block}-session blocks of history, seed {seed}. A picture of path dependence, not a forecast "
                    "and not a probability of future returns. " + EDU}


def equity_ribbons_svg(res: Mapping, title: str = "Equity curve with resampled bands", width: int = 900, height: int = 300) -> str:
    qs = res["quantiles"]
    lo_key, hi_key = str(qs[0]), str(qs[-1])
    allv = res["bands"][lo_key] + res["bands"][hi_key] + res["actual"]
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1.0
    n = len(res["dates"])

    def pt(i, v):
        return f"{40 + i / max(1, n - 1) * (width - 60):.1f},{height - 40 - (v - lo) / span * (height - 80):.1f}"

    def poly(vals):
        return " ".join(pt(i, v) for i, v in enumerate(vals))

    outer = poly(res["bands"][lo_key]) + " " + " ".join(pt(i, v) for i, v in reversed(list(enumerate(res["bands"][hi_key]))))
    parts = [f"<polygon points='{outer}' fill='rgba(60,130,182,0.25)' stroke='none'><title>{qs[0]}th to {qs[-1]}th percentile</title></polygon>"]
    if len(qs) >= 4:
        mid_lo, mid_hi = str(qs[1]), str(qs[-2])
        inner = poly(res["bands"][mid_lo]) + " " + " ".join(pt(i, v) for i, v in reversed(list(enumerate(res["bands"][mid_hi]))))
        parts.append(f"<polygon points='{inner}' fill='rgba(60,130,182,0.35)' stroke='none'><title>{qs[1]}th to {qs[-2]}th percentile</title></polygon>")
    parts.append(f"<polyline fill='none' stroke='#c0392b' stroke-width='1.6' points='{poly(res['actual'])}'/>")
    axis = (f"<text x='4' y='{height - 40}' font-size='10'>{lo:.2f}</text><text x='4' y='44' font-size='10'>{hi:.2f}</text>"
            f"<text x='40' y='{height - 24}' font-size='10'>{_esc(res['dates'][0])}</text>"
            f"<text x='{width - 100}' y='{height - 24}' font-size='10'>{_esc(res['dates'][-1])}</text>"
            f"<text x='50' y='{height - 8}' font-size='11' fill='#c0392b'>actual path</text>"
            f"<text x='160' y='{height - 8}' font-size='11' fill='#3c82b6'>shaded: {qs[0]}th to {qs[-1]}th percentile of resamples</text>")
    return (f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(title)}'><text x='40' y='20' font-size='13'>{_esc(title)}</text>"
            + "".join(parts) + axis + "</svg>")


# ---- F16 IFT timing slippage
MARKET_CLOSE_HOUR_ET = 16


def ift_timing_slippage(requests: Iterable[Mapping], prices: pd.DataFrame, calendar) -> dict:
    """F16: what the price did between the last close you could have seen when you asked and the close your request posted at.
    A request made before noon ET posts at that day's close; at or after noon, or on a non-business day, at the next business
    day's close (TSPCalendar.posting_date). The last close known when asking is that day's if you asked at or after 4 pm ET
    on a business day, otherwise the previous business day's. 'pending' means the posting date is past the share-price file."""
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    idx = pd.DatetimeIndex(prices.index)
    rows = []
    for rq in requests:
        at = datetime.fromisoformat(str(rq["requested_at"]))
        at = at.replace(tzinfo=et) if at.tzinfo is None else at.astimezone(et)
        fund = rq["fund"]
        post = calendar.posting_date(at)
        day = at.date()
        known = day if (calendar.is_business_day(day) and at.hour >= MARKET_CLOSE_HOUR_ET) else calendar.previous_business_day(day)
        row = {"id": str(rq.get("id", "")), "requested_at": at.isoformat(timespec="minutes"), "fund": fund,
               "last_known_close": str(known) if known else None, "posts_at_close": str(post)}
        k, p = pd.Timestamp(known) if known else None, pd.Timestamp(post)
        if k is None or k not in idx or fund not in prices:
            row["status"] = "no_price"
        elif p not in idx:
            row["status"] = "pending" if p > idx[-1] else "no_price"
        else:
            row["status"] = "complete"
            row["sessions_between"] = int(idx.get_loc(p) - idx.get_loc(k))
            row["fund_move"] = _frac(float(prices[fund].loc[p] / prices[fund].loc[k] - 1.0))
            row["g_move"] = _frac(float(prices["G"].loc[p] / prices["G"].loc[k] - 1.0))
            row["fund_vs_g_pp"] = _frac((row["fund_move"] - row["g_move"]) * 100, 2)
            row["month_end_trap"] = bool(calendar.is_month_end_trap(at))
        rows.append(row)
    done = [r for r in rows if r["status"] == "complete"]
    return {"rows": rows, "scored": len(done), "small_sample": len(done) < SMALL_N,
            "average_fund_move": (_frac(float(np.mean([r["fund_move"] for r in done]))) if done else None),
            "note": "Slippage here is the share-price change between what you could see and what you were posted at. It can be positive "
                    "or negative and is not a cost you can avoid, only one you can see. " + EDU}


# ---- F17 curve inversion markers
def inversion_runs(h15: pd.DataFrame, column: str = "spread_10y_3m") -> list[dict]:
    """F17: stretches where the 10-year minus 3-month (or 10y-2y) Treasury spread was below zero in the H.15 data. Days with
    no published value neither start nor end a stretch; only published readings decide."""
    from tsppredictor.data.snapshot import clean_h15

    f = clean_h15(h15)
    f["date"] = pd.to_datetime(f["date"])
    s = f.set_index("date")[column].dropna().sort_index()
    runs, cur = [], None
    for d, v in s.items():
        if v < 0:
            if cur is None:
                cur = {"start": d, "end": d, "obs": 0, "deepest": v, "deepest_on": d}
            cur["end"], cur["obs"] = d, cur["obs"] + 1
            if v < cur["deepest"]:
                cur["deepest"], cur["deepest_on"] = v, d
        elif cur is not None:
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    return [{"start": str(r["start"].date()), "end": str(r["end"].date()), "readings": r["obs"], "deepest": _frac(r["deepest"], 2),
             "deepest_on": str(r["deepest_on"].date()), "still_inverted_at_last_reading": r["end"] == s.index[-1]} for r in runs]


def inversion_chart_svg(h15: pd.DataFrame, column: str = "spread_10y_3m", since: str | None = "1990-01-01",
                        width: int = 900, height: int = 260) -> str:
    from tsppredictor.data.snapshot import clean_h15

    f = clean_h15(h15)
    f["date"] = pd.to_datetime(f["date"])
    s = f.set_index("date")[column].dropna().sort_index()
    if since:
        s = s.loc[since:]
    if s.empty:
        return "<p>No data to draw.</p>"
    lo, hi = float(min(s.min(), 0)), float(max(s.max(), 0))
    span = (hi - lo) or 1.0
    t0, t1 = s.index[0].value, s.index[-1].value

    def xy(d, v):
        return 40 + (d.value - t0) / max(1, t1 - t0) * (width - 60), height - 40 - (v - lo) / span * (height - 80)

    shade = ""
    for r in inversion_runs(h15.loc[pd.to_datetime(h15["date"]) >= s.index[0]], column):
        x0, _ = xy(pd.Timestamp(r["start"]), 0)
        x1, _ = xy(pd.Timestamp(r["end"]), 0)
        shade += (f"<rect x='{x0:.1f}' y='30' width='{max(1.5, x1 - x0):.1f}' height='{height - 70}' fill='rgba(200,60,40,0.25)'>"
                  f"<title>Inverted {r['start']} to {r['end']}, deepest {r['deepest']} on {r['deepest_on']}</title></rect>")
    step = max(1, len(s) // 800)
    pts = " ".join(f"{x:.1f},{y:.1f}" for d, v in list(s.items())[::step] for x, y in [xy(d, v)])
    zero = xy(s.index[0], 0)[1]
    return (f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(column)} with inversions shaded'>"
            f"<text x='40' y='20' font-size='13'>{_esc(column)} (percentage points); shaded where below zero</text>{shade}"
            f"<line x1='40' x2='{width - 20}' y1='{zero:.1f}' y2='{zero:.1f}' stroke='#666' stroke-dasharray='3 3'/>"
            f"<polyline fill='none' stroke='#1f4e9c' stroke-width='1.2' points='{pts}'/>"
            f"<text x='4' y='{height - 40}' font-size='10'>{lo:.2f}</text><text x='4' y='44' font-size='10'>{hi:.2f}</text>"
            f"<text x='40' y='{height - 24}' font-size='10'>{s.index[0].date()}</text>"
            f"<text x='{width - 100}' y='{height - 24}' font-size='10'>{s.index[-1].date()}</text></svg>")


# ---- F18 year-over-year overlay
def yearly_overlay(prices: pd.DataFrame, fund: str, first_year: int | None = None) -> dict:
    """F18: each calendar year's path for one fund on a common axis (session number in the year), rebased to 100 at the prior
    year's last close. The first year in the file has no prior close and starts at its own first close (marked partial)."""
    if fund not in prices:
        raise ValueError(f"unknown fund {fund!r}")
    s = prices[fund].dropna()
    years = sorted(set(s.index.year))
    out = {}
    for y in years:
        if first_year and y < first_year:
            continue
        cur = s[s.index.year == y]
        prior = s[s.index.year < y]
        base = float(prior.iloc[-1]) if len(prior) else float(cur.iloc[0])
        out[y] = {"path": (cur / base * 100.0).round(4).tolist(), "sessions": int(len(cur)), "partial_start": not len(prior),
                  "ends": str(cur.index[-1].date()), "return_pct": _frac((cur.iloc[-1] / base - 1.0) * 100, 2),
                  "partial_end": cur.index[-1].month < 12 or cur.index[-1].day < 24}
    return {"fund": fund, "years": out, "note": "Same fund, one line per calendar year, each starting from the prior year's close. A seasonal look at what happened, not a pattern to trade. " + EDU}


def yearly_overlay_svg(res: Mapping, width: int = 900, height: int = 320) -> str:
    years = res["years"]
    allv = [v for y in years.values() for v in y["path"]]
    lo, hi = min(allv), max(allv)
    span = (hi - lo) or 1.0
    longest = max(y["sessions"] for y in years.values())
    latest = max(years)
    lines, legend = "", ""
    for y, d in years.items():
        pts = " ".join(f"{40 + i / max(1, longest - 1) * (width - 60):.1f},{height - 40 - (v - lo) / span * (height - 80):.1f}" for i, v in enumerate(d["path"]))
        hot = y == latest
        lines += (f"<polyline fill='none' stroke='{'#c0392b' if hot else '#7b8fa8'}' stroke-opacity='{1 if hot else 0.45}' "
                  f"stroke-width='{2.2 if hot else 1}' points='{pts}'><title>{y}: {d['return_pct']:+.2f}%{' (partial year)' if d['partial_end'] else ''}</title></polyline>")
    legend = (f"<text x='50' y='{height - 8}' font-size='11' fill='#c0392b'>{latest} (latest, highlighted)</text>"
              f"<text x='260' y='{height - 8}' font-size='11' fill='#7b8fa8'>other years (hover a line for its year)</text>")
    return (f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(res['fund'])} Fund by calendar year'>"
            f"<text x='40' y='20' font-size='13'>{_esc(res['fund'])} Fund, each year rebased to 100 at the prior close</text>{lines}{legend}"
            f"<text x='4' y='{height - 40}' font-size='10'>{lo:.0f}</text><text x='4' y='44' font-size='10'>{hi:.0f}</text></svg>")


# ---- F19 G Fund opportunity meter
def g_fund_opportunity(held: pd.Series, monthly: pd.DataFrame, baseline: str = "C", lag: int = 1) -> dict:
    """F19: months a path sat in the G Fund and what the baseline fund did in those same months, from official monthly returns.
    `held` is the fund chosen at each month end (letters); the choice applies to the following month (lag 1, as the
    monthly rules are simulated). A positive 'cost' means the baseline beat G in that month, a negative one that G saved you.
    History only: it prices the past, it does not say G is a mistake."""
    col = f"{baseline} Fund" if len(baseline) == 1 else baseline
    if col not in monthly or "G Fund" not in monthly:
        raise ValueError("monthly returns need G Fund and the baseline fund column")
    m = monthly.copy()
    m["key"] = m["month"].astype(str).str.slice(0, 7)
    m = m.drop_duplicates("key", keep="last").set_index("key")
    g_ret = pd.to_numeric(m["G Fund"], errors="coerce") / 100.0
    b_ret = pd.to_numeric(m[col], errors="coerce") / 100.0
    rows = []
    h = pd.Series(held).dropna()
    for ts, fund in h.items():
        if str(fund) != "G":
            continue
        key = (pd.Timestamp(ts).to_period("M") + lag).strftime("%Y-%m")
        if key not in m.index or pd.isna(g_ret[key]) or pd.isna(b_ret[key]):
            continue
        rows.append({"month": key, "g_pct": _frac(g_ret[key] * 100, 2), "baseline_pct": _frac(b_ret[key] * 100, 2),
                     "cost_pp": _frac((b_ret[key] - g_ret[key]) * 100, 2)})
    if not rows:
        return {"baseline": baseline, "months_in_g": 0, "rows": [], "note": "No G Fund months with monthly returns for the baseline. " + EDU}
    costs = np.array([r["cost_pp"] for r in rows])
    g_growth = float(np.prod([1 + r["g_pct"] / 100 for r in rows]))
    b_growth = float(np.prod([1 + r["baseline_pct"] / 100 for r in rows]))
    return {"baseline": baseline, "months_in_g": len(rows), "months_baseline_ahead": int((costs > 0).sum()),
            "months_g_ahead": int((costs < 0).sum()), "sum_cost_pp": _frac(costs[costs > 0].sum(), 2),
            "sum_saved_pp": _frac(-costs[costs < 0].sum(), 2), "net_pp": _frac(costs.sum(), 2),
            "g_growth_in_those_months": _frac(g_growth - 1, 4), "baseline_growth_in_those_months": _frac(b_growth - 1, 4),
            "worst_cost_month": max(rows, key=lambda r: r["cost_pp"]), "best_saved_month": min(rows, key=lambda r: r["cost_pp"]),
            "small_sample": len(rows) < SMALL_N, "rows": rows,
            "note": "Compounded separately over only the G months; not what a whole account would have earned. " + EDU}


# ---- F30 model disagreement diary
def disagreement_diary(picks_a: pd.Series, picks_b: pd.Series, monthly: pd.DataFrame, name_a: str, name_b: str, lag: int = 1) -> dict:
    """F30: months when two models chose different funds and what each fund returned the next month (official monthly return).
    Months with an 'Unavailable' pick, or without a return yet, are left out and counted as such."""
    both = pd.concat({"a": picks_a, "b": picks_b}, axis=1).dropna()
    both = both[(both["a"] != "Unavailable") & (both["b"] != "Unavailable")]
    m = monthly.copy()
    m["key"] = m["month"].astype(str).str.slice(0, 7)
    m = m.drop_duplicates("key", keep="last").set_index("key")
    rows, pending = [], 0
    for ts, r in both.iterrows():
        if r["a"] == r["b"]:
            continue
        key = (pd.Timestamp(ts).to_period("M") + lag).strftime("%Y-%m")

        def ret(fund, key=key):
            col = f"{fund} Fund"
            return None if key not in m.index or col not in m or pd.isna(m.loc[key, col]) else float(m.loc[key, col])

        ra, rb = ret(r["a"]), ret(r["b"])
        if ra is None or rb is None:
            pending += 1
            continue
        rows.append({"decided": str(pd.Timestamp(ts).date())[:10], "applies_to": key, name_a: r["a"], name_b: r["b"],
                     f"{name_a} return %": ra, f"{name_b} return %": rb,
                     "better": name_a if ra > rb else name_b if rb > ra else "tie"})
    wins = Counter(r["better"] for r in rows)
    return {"names": [name_a, name_b], "months_compared": int(len(both)), "disagreements": len(rows) + pending, "scored": len(rows),
            "pending_or_missing": pending, "wins": {name_a: wins.get(name_a, 0), name_b: wins.get(name_b, 0), "tie": wins.get("tie", 0)},
            "small_sample": len(rows) < SMALL_N, "rows": rows,
            "note": "A diary of what happened after the models split. A few months say little about which model is better. " + EDU}


def append_diary(path: Path, diary: Mapping) -> int:
    """Append new disagreement months to a JSONL diary file; a month already logged for the same pair is skipped. Returns how many were added."""
    p = Path(path)
    seen = set()
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
                seen.add((d["pair"], d["decided"]))
            except (ValueError, KeyError):
                continue
    pair = " vs ".join(diary["names"])
    new = [json.dumps({"pair": pair, **r}, sort_keys=True) for r in diary["rows"] if (pair, r["decided"]) not in seen]
    if new:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(new) + "\n")
    return len(new)


# ================================================================ add-on programs (examples are labelled; replace with your figures)
def _half_up(x) -> int:
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


# ---- A21 High-3 pension sketch (FERS)
FERS_SURVIVOR = {"none": (Decimal("0"), Decimal("0")), "partial": (Decimal("0.25"), Decimal("0.05")), "full": (Decimal("0.50"), Decimal("0.10"))}
FERS_SOURCE = "https://www.opm.gov/retirement-center/fers-information/computation/"


def high3_from_salaries(salaries_cents: Sequence[int]) -> dict:
    """The highest average basic pay over any 3 consecutive years you list (whole cents, half-up)."""
    s = list(salaries_cents)
    if len(s) < 3:
        raise ValueError("list at least three consecutive years of basic pay")
    _need_cents(**{f"year_{i + 1}": v for i, v in enumerate(s)})
    best, at = max(((sum(s[i:i + 3]), i) for i in range(len(s) - 2)), key=lambda t: t[0])
    return {"high3_cents": _half_up(Decimal(best) / 3), "years_used": [at + 1, at + 2, at + 3], "of": len(s)}


def fers_pension_sketch(high3_cents: int, years: int, months: int, retire_age: int, survivor: str = "none") -> dict:
    """A21: FERS basic annuity = 1% x high-3 x years of service (1.1% if you retire at 62 or older with 20+ years), reduced 5% for a
    25% survivor annuity or 10% for a 50% one (OPM). Not modelled: MRA+10 early reduction, the annuity supplement, special
    groups (law enforcement, firefighters), CSRS, COLAs, unused sick leave. Check opm.gov before you rely on any figure."""
    _need_cents(high3_cents=high3_cents)
    if survivor not in FERS_SURVIVOR:
        raise ValueError("survivor must be none, partial or full")
    if not (isinstance(years, int) and isinstance(months, int) and years >= 0 and 0 <= months < 12 and (years or months)):
        raise ValueError("service must be whole years plus 0 to 11 months")
    service = Decimal(years) + Decimal(months) / 12
    bump = retire_age >= 62 and service >= 20
    rate = Decimal("0.011") if bump else Decimal("0.01")
    base = rate * Decimal(high3_cents) * service
    pct, cut = FERS_SURVIVOR[survivor]
    unreduced = _half_up(base)
    reduced = _half_up(base * (1 - cut))
    return {"high3_cents": high3_cents, "service_years": float(service), "rate_percent": float(rate * 100), "rate_bump_applied": bump,
            "unreduced_annual_cents": unreduced, "survivor_choice": survivor, "survivor_reduction_percent": float(cut * 100),
            "annual_cents": reduced, "monthly_cents": _half_up(Decimal(reduced) / 12),
            "survivor_annual_cents": _half_up(base * pct), "source": FERS_SOURCE, "source_checked": "2026-12-15",
            "note": "Illustration with your own numbers; not an OPM estimate. " + ILLUSTRATION}


# ---- A22 TSP loan impact
def loan_impact(monthly: pd.DataFrame, fund: str, start_month: str, balance_cents: int, loan_cents: int, term_months: int,
                loan_rate_pct: float) -> dict:
    """A22: a past stretch of real monthly fund returns with and without a loan. Without: the whole balance stays invested. With:
    the loan amount leaves the fund at the start, and each month the level payment (principal and interest, whole cents) from
    your pay goes back into the fund. The gap at the end is the growth the loan money missed, net of what the payments earned.
    Needs every month in the stretch (never bridges a missing one). The rate is yours: the TSP rate is set when the loan
    is issued, so none is assumed here. Taxes, fees and the loan fee are not modelled."""
    _need_cents(balance_cents=balance_cents, loan_cents=loan_cents)
    if not 0 < loan_cents <= balance_cents or not 1 <= term_months <= 600 or loan_rate_pct < 0:
        raise ValueError("loan must be between 1 cent and the balance, term 1 to 600 months, rate not negative")
    col = f"{fund} Fund" if len(fund) == 1 else fund
    if col not in monthly:
        raise ValueError(f"unknown fund {fund!r}")
    ser = pd.to_numeric(monthly.set_index(monthly["month"].astype(str).str.slice(0, 7))[col], errors="coerce")
    ser = ser[~ser.index.duplicated(keep="last")]
    start = pd.Period(start_month, "M")
    keys = [str(start + k) for k in range(term_months)]
    missing = [k for k in keys if k not in ser.index or pd.isna(ser[k])]
    if missing:
        raise ValueError(f"no monthly return for {missing[0]}: the stretch ends or breaks before {term_months} months from {start_month}")
    i = loan_rate_pct / 1200.0
    pay = loan_cents / term_months if i == 0 else loan_cents * i / (1 - (1 + i) ** -term_months)
    pay_c = _half_up(pay)
    keep, loaned = balance_cents, balance_cents - loan_cents
    owed, paid, interest = loan_cents, 0, 0
    for k in keys:
        r = float(ser[k]) / 100.0
        keep = _half_up(keep * (1 + r))
        loaned = _half_up(loaned * (1 + r))
        intr = _half_up(owed * i)
        due = min(pay_c, owed + intr) if k != keys[-1] else owed + intr
        owed = owed + intr - due
        paid += due
        interest += intr
        loaned += due
    growth_on_loan = _half_up(loan_cents * float(np.prod([1 + float(ser[k]) / 100.0 for k in keys])) - loan_cents)
    return {"fund": fund, "from": keys[0], "to": keys[-1], "months": term_months, "loan_rate_pct": loan_rate_pct,
            "monthly_payment_cents": pay_c, "total_paid_cents": paid, "interest_paid_cents": interest,
            "end_without_loan_cents": keep, "end_with_loan_cents": loaned, "gap_cents": keep - loaned,
            "growth_on_loan_money_cents": growth_on_loan, "owed_at_end_cents": owed,
            "note": "One real stretch of history, not a forecast. The payments come out of your pay, so your take-home is lower too. " + ILLUSTRATION}


# ---- A23 RMD age planner
RMD_SOURCE = "https://www.irs.gov/retirement-plans/plan-participant-employee/retirement-topics-required-minimum-distributions-rmds"


def rmd_timeline(birth_year: int, separation_year: int | None = None, roth_share_note: bool = True) -> dict:
    """A23: when required minimum distributions start. Age 73 if born 1951-1959 and age 75 if born 1960 or later (SECURE 2.0;
    born 1959 is the case the statute words ambiguously, and IRS regulations use 73, so verify). The first one is due by
    April 1 of the year after you reach that age; later ones by December 31 each year. If you are still working for the
    government when you reach the age, the TSP waits until the year after you separate (set separation_year). Born 1950 or
    earlier is outside this schedule. Designated Roth balances in employer plans have no lifetime RMDs (IRS page below)."""
    if not 1951 <= birth_year <= 2010:
        raise ValueError("birth year 1951 to 2010 (earlier birth years follow older rules this tool does not model)")
    age = 73 if birth_year <= 1959 else 75
    reach = birth_year + age
    first_year = max(reach, separation_year) if separation_year else reach
    if separation_year and separation_year < birth_year + 40:
        raise ValueError("separation year looks too early")
    first_due = date(first_year + 1, 4, 1)
    timeline = [{"year": first_year, "what": f"Reach RMD age {age}" if first_year == reach else f"Separate from service after reaching age {age}",
                 "due": None},
                {"year": first_year + 1, "what": "First RMD (for the year above)", "due": str(first_due)},
                {"year": first_year + 1, "what": "Second RMD (for this year), if you waited until April 1", "due": str(date(first_year + 1, 12, 31))}]
    timeline += [{"year": y, "what": "Annual RMD", "due": str(date(y, 12, 31))} for y in range(first_year + 2, first_year + 5)]
    return {"birth_year": birth_year, "rmd_age": age, "reach_age_in": reach, "first_rmd_year": first_year, "first_due": str(first_due),
            "timeline": timeline, "ambiguous_birth_year": birth_year == 1959,
            "roth_note": ("Designated Roth balances are not subject to lifetime RMDs while the owner is alive (IRS)." if roth_share_note else ""),
            "source": RMD_SOURCE, "source_checked": "2026-12-15",
            "note": "Dates follow the rules as read on the checked date; confirm with tsp.gov and the IRS before acting. " + ILLUSTRATION}


def rmd_estimate(balance_cents: int, divisor: float) -> dict:
    """The RMD for one year: the 12/31 prior-year balance divided by the IRS Uniform Lifetime Table divisor for your age. You supply
    the divisor from the IRS table (it is not copied here, so it cannot go stale)."""
    _need_cents(balance_cents=balance_cents)
    if not 1.0 <= divisor <= 60.0:
        raise ValueError("divisor must come from the IRS table (roughly 2 to 50)")
    return {"balance_cents": balance_cents, "divisor": divisor, "rmd_cents": _half_up(Decimal(balance_cents) / Decimal(str(divisor))),
            "note": "Supply the divisor from the IRS Uniform Lifetime Table for your age. " + ILLUSTRATION}


# ---- A25 survivor income sketch
INCOME_FIELDS = ("pension", "pension_survivor", "social_security", "tsp_withdrawal", "other")


def survivor_income(a: Mapping, b: Mapping, deceased: str) -> dict:
    """A25: monthly household income before and after one spouse dies, from figures you save (all whole cents per month).
    The survivor keeps their own pension, other income and TSP withdrawals, receives the deceased's pension survivor benefit
    ('pension_survivor': what the survivor gets, not the full pension), the LARGER of the two Social Security benefits (not both),
    and the deceased's TSP stream only if you mark 'tsp_continues' true for them (the balance passes to the survivor). Taxes, the
    age rules and reductions on survivor Social Security are not modelled."""
    if deceased not in ("a", "b"):
        raise ValueError("deceased must be 'a' or 'b'")
    people = {"a": dict(a), "b": dict(b)}
    for k, p in people.items():
        for f in INCOME_FIELDS:
            p.setdefault(f, 0)
        _need_cents(**{f"{k}_{f}": p[f] for f in INCOME_FIELDS})
        p.setdefault("name", k.upper())
        p.setdefault("tsp_continues", True)
    gone, live = people[deceased], people["b" if deceased == "a" else "a"]
    before = sum(people[k][f] for k in people for f in INCOME_FIELDS if f != "pension_survivor")
    ss = max(live["social_security"], gone["social_security"])
    lines = [("Own pension", live["pension"]), ("Pension survivor benefit", gone["pension_survivor"]),
             ("Social Security (the larger of the two)", ss), ("Own TSP withdrawals", live["tsp_withdrawal"]),
             ("Deceased's TSP stream (continues)", gone["tsp_withdrawal"] if gone["tsp_continues"] else 0), ("Other income", live["other"])]
    after = sum(v for _l, v in lines)
    return {"deceased": gone["name"], "survivor": live["name"], "before_cents": before, "after_cents": after, "drop_cents": before - after,
            "after_share_of_before": (_frac(after / before) if before else None), "lines": [{"line": name, "cents": v} for name, v in lines],
            "note": "A sketch from your own figures; the age rules and reductions on survivor benefits are not modelled. " + ILLUSTRATION}


# ---- A26 military service deposit payback (FERS)
MIL_SOURCE = "https://www.ecfr.gov/current/title-5/chapter-I/subchapter-B/part-842/subpart-C/section-842.307"


def military_deposit_payback(basic_pay_cents: int, interest_cents: int, credit_months: int, high3_cents: int, total_years: int,
                             total_months: int, retire_age: int, years_in_retirement: int = 30) -> dict:
    """A26: FERS military deposit = 3% of the basic pay for the service, plus interest (5 CFR 842.307). The interest is OPM's figure,
    so you supply it (it depends on dates). What the deposit buys: the military months count toward the annuity, adding
    rate x high-3 x (months/12) a year, where the rate is 1% (1.1% at 62+ with 20+ years of total service). Payback is the deposit
    divided by that yearly gain (no COLA, no discounting); the gain is also shown over years_in_retirement. Service not paid for
    does not raise the annuity. Not modelled: eligibility effects, taxes, survivor reduction."""
    _need_cents(basic_pay_cents=basic_pay_cents, interest_cents=interest_cents, high3_cents=high3_cents)
    if credit_months <= 0 or not 0 <= total_months < 12 or total_years < 0 or retire_age < 40:
        raise ValueError("check months, total service and retirement age")
    deposit_base = _half_up(Decimal(basic_pay_cents) * Decimal("0.03"))
    deposit = deposit_base + interest_cents
    total_service = Decimal(total_years) + Decimal(total_months) / 12
    rate = Decimal("0.011") if retire_age >= 62 and total_service >= 20 else Decimal("0.01")
    gain = _half_up(rate * Decimal(high3_cents) * Decimal(credit_months) / 12)
    return {"deposit_base_cents": deposit_base, "interest_cents": interest_cents, "deposit_cents": deposit, "rate_percent": float(rate * 100),
            "annual_gain_cents": gain, "payback_years": (_frac(deposit / gain, 1) if gain else None),
            "gain_over_retirement_cents": gain * years_in_retirement, "years_in_retirement": years_in_retirement,
            "net_over_retirement_cents": gain * years_in_retirement - deposit, "source": MIL_SOURCE, "source_checked": "2026-12-15",
            "note": "Illustration with your own numbers; OPM sets the final deposit and interest. " + ILLUSTRATION}


# ---- A27 withdrawal tax sequencer (education only)
def withdrawal_sequencer(traditional_cents: int, roth_cents: int, annual_need_cents: int, other_income_cents: int,
                         bracket_ceiling_cents: int, years: int = 10, growth_pct: float = 0.0) -> dict:
    """A27: three orders of drawing the same yearly need and the taxable income each one creates, with no tax computed. You supply the
    top of the bracket you want to stay inside (from the IRS table for your filing status). 'fill bracket' takes traditional money
    up to that ceiling and the rest from Roth; 'traditional first' and 'Roth first' are the plain alternatives. Roth withdrawals are
    shown as adding nothing to taxable income, which holds only for qualified ones. Education only; no tax or rule advice."""
    _need_cents(traditional_cents=traditional_cents, roth_cents=roth_cents, annual_need_cents=annual_need_cents,
                other_income_cents=other_income_cents, bracket_ceiling_cents=bracket_ceiling_cents)
    if not 1 <= years <= 60:
        raise ValueError("years must be 1 to 60")
    out = {}
    for name in ("fill bracket", "traditional first", "roth first"):
        t, r, rows = traditional_cents, roth_cents, []
        for y in range(1, years + 1):
            room = max(0, bracket_ceiling_cents - other_income_cents)
            if name == "fill bracket":
                want_t = min(annual_need_cents, room)
            elif name == "traditional first":
                want_t = annual_need_cents
            else:
                want_t = max(0, annual_need_cents - r)
            take_t = min(t, want_t)
            take_r = min(r, annual_need_cents - take_t)
            short = annual_need_cents - take_t - take_r
            if short > 0 and t - take_t > 0:  # the other bucket is empty: take the rest from what is left
                extra = min(t - take_t, short)
                take_t, short = take_t + extra, short - extra
            t, r = t - take_t, r - take_r
            rows.append({"year": y, "from_traditional": take_t, "from_roth": take_r, "shortfall": short,
                         "taxable_income": other_income_cents + take_t, "over_ceiling": other_income_cents + take_t > bracket_ceiling_cents,
                         "traditional_left": t, "roth_left": r})
            t, r = _half_up(t * (1 + growth_pct / 100)), _half_up(r * (1 + growth_pct / 100))
        out[name] = {"rows": rows, "years_over_ceiling": sum(x["over_ceiling"] for x in rows),
                     "peak_taxable_income": max(x["taxable_income"] for x in rows), "ran_short_in_year": next((x["year"] for x in rows if x["shortfall"] > 0), None)}
    return {"orders": out, "ceiling_cents": bracket_ceiling_cents, "growth_pct": growth_pct,
            "note": "Education only: no tax, penalty or RMD is computed, and a shortfall means the money ran out in that year. " + ILLUSTRATION}


# ---- A28 earnings statement checker
def check_statements(rows: Iterable[Mapping], elected_pct: float, tolerance_cents: int = 1, annual_limit_cents: int | None = None) -> dict:
    """A28: does each pay statement's TSP deduction match the percent you elected? Each row: pay_date, basic_pay_cents, tsp_cents
    (the traditional plus Roth employee deduction, excluding the agency match). Expected = basic pay x percent, whole cents, half-up.
    Within `tolerance_cents` it matches; otherwise it is flagged over or under with the difference. Also tracks the running
    total against the annual limit you pass (it is not guessed here)."""
    if not 0 <= elected_pct <= 100:
        raise ValueError("elected percent must be 0 to 100")
    out, running, flagged = [], 0, 0
    for r in sorted(rows, key=lambda r: str(r["pay_date"])):
        _need_cents(basic_pay_cents=r["basic_pay_cents"], tsp_cents=r["tsp_cents"])
        expected = _half_up(Decimal(r["basic_pay_cents"]) * Decimal(str(elected_pct)) / 100)
        diff = r["tsp_cents"] - expected
        status = "matches" if abs(diff) <= tolerance_cents else ("over" if diff > 0 else "under")
        flagged += status != "matches"
        running += r["tsp_cents"]
        over_limit = annual_limit_cents is not None and running > annual_limit_cents
        out.append({"pay_date": str(r["pay_date"]), "basic_pay_cents": r["basic_pay_cents"], "expected_cents": expected,
                    "tsp_cents": r["tsp_cents"], "difference_cents": diff, "status": status, "year_to_date_cents": running,
                    "over_annual_limit": over_limit})
    return {"elected_pct": elected_pct, "statements": len(out), "flagged": flagged, "rows": out,
            "note": "A check of your own numbers; payroll is the system of record, so ask your payroll office about any flagged line. " + ILLUSTRATION}


# ---- A29 fund history story mode
def fund_story(events: pd.DataFrame, prices: pd.DataFrame, categories: Sequence[str] | None = None, limit: int | None = None,
               windows: Sequence[int] = (1, 5, 21)) -> list[dict]:
    """A29: one step per dated event in the bundled events file that falls inside the share-price history. For each: what every TSP fund did
    on the first reaction session and over the next 5 and 21 sessions (close before the reaction to close), and which fund led and
    lagged. Events without a reaction session in the price file are skipped and counted, never guessed."""
    ev = events.copy()
    ev = ev[ev["first_reaction_tsp_date"].notna() & (ev["first_reaction_tsp_date"].astype(str).str.len() > 0)]
    if categories:
        ev = ev[ev["category"].isin(list(categories))]
    ev = ev.sort_values("first_reaction_tsp_date")
    idx = pd.DatetimeIndex(prices.index)
    steps = []
    for r in ev.itertuples():
        t = pd.Timestamp(r.first_reaction_tsp_date)
        if t not in idx or idx.get_loc(t) == 0:
            continue
        i = int(idx.get_loc(t))
        moves = {}
        for w in windows:
            j = min(i + w - 1, len(idx) - 1)
            if i + w - 1 > len(idx) - 1:
                continue
            moves[w] = {f: _frac(float(prices[f].iloc[j] / prices[f].iloc[i - 1] - 1.0)) for f in FUNDS if np.isfinite(prices[f].iloc[j]) and np.isfinite(prices[f].iloc[i - 1])}
        if not moves:
            continue
        last = max(moves)
        ranked = sorted(moves[last].items(), key=lambda kv: kv[1], reverse=True)
        steps.append({"event_id": r.event_id, "title": r.title, "category": r.category, "event_date": r.event_date,
                      "reaction_session": r.first_reaction_tsp_date, "moves": moves, "window_for_ranking": last,
                      "led": ranked[0][0], "lagged": ranked[-1][0], "g_was_best": ranked[0][0] == "G",
                      "source": f"{r.source_name} ({r.source_url})"})
    return steps[:limit] if limit else steps


def fund_story_page(steps: Sequence[Mapping]) -> str:
    if not steps:
        return _page("Fund history story mode", "<p>No events inside the share-price history.</p>")
    nav = "<p>" + " ".join(f"<a href='#step-{i + 1}'>{i + 1}</a>" for i in range(len(steps))) + "</p>"
    parts = []
    for i, s in enumerate(steps):
        rows = [{"window": f"{w} session{'s' if w > 1 else ''}", **{f: f"{v * 100:+.2f}%" for f, v in m.items()}} for w, m in s["moves"].items()]
        prev = f"<a href='#step-{i}'>&larr; previous</a> " if i else ""
        nxt = f" <a href='#step-{i + 2}'>next &rarr;</a>" if i + 1 < len(steps) else ""
        parts.append(f"<section id='step-{i + 1}'><h2>Step {i + 1} of {len(steps)}: {_esc(s['title'])}</h2>"
                     f"<p>{_esc(s['category'])}, event date {_esc(s['event_date'])}, first reaction session {_esc(s['reaction_session'])}.</p>"
                     f"{_table(rows)}<p>Over {s['window_for_ranking']} sessions {_esc(s['led'])} led and {_esc(s['lagged'])} lagged."
                     f"{' G was the best of the five.' if s['g_was_best'] else ''} Source: {_esc(s['source'])}</p><p>{prev}{nxt}</p></section>")
    return _page("Fund history story mode", nav + "".join(parts), "One event each; small samples, and each event is different. " + EDU)


# ================================================================ connector helpers
def run_tables(snap, dist: Path | None = None) -> dict[str, pd.DataFrame]:
    """The tables of one run for export: bundled share prices, monthly and annual returns, events, and (if a build exists) the scoreboard."""
    prices = snap.daily.copy()
    prices.index = pd.DatetimeIndex(prices.index).strftime("%Y-%m-%d")
    prices.index.name = "date"
    tables = {
        "share_prices": prices.reset_index(),
        "monthly_returns_pct": snap.monthly.copy(), "annual_returns_pct": snap.annual.copy(), "events": snap.events.copy()}
    sb = (Path(dist) / "data" / "scoreboard.json") if dist else None
    if sb is not None and sb.exists():
        rows = json.loads(sb.read_text(encoding="utf-8")).get("rows", [])
        tables["scoreboard"] = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict | list) else v) for k, v in r.items()
                                              if k not in ("sentences", "curve")} for r in rows])
    return tables


_TABLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")


def export_run_db(path: Path, tables: Mapping[str, pd.DataFrame], *, meta: Mapping | None = None, overwrite: bool = False) -> dict:
    """F39: write one run to one file you can query ad hoc: SQLite for .sqlite/.db (standard library, native everywhere) or DuckDB for
    .duckdb (needs the duckdb package; a clear error if missing). Writes to a temp file then renames, so a failed export leaves no
    half file, and refuses to overwrite unless asked. Adds a _meta table (created time, row counts, your meta)."""
    path = Path(path)
    kind = {".sqlite": "sqlite", ".db": "sqlite", ".duckdb": "duckdb"}.get(path.suffix.lower())
    if kind is None:
        raise ValueError("use a .sqlite, .db or .duckdb file name")
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite to replace it")
    for name in tables:
        if not _TABLE_NAME.match(name) or name.startswith("_"):
            raise ValueError(f"bad table name {name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.unlink(missing_ok=True)
    counts = {n: int(len(df)) for n, df in tables.items()}
    meta_rows = pd.DataFrame([{"key": "created_at", "value": datetime.now(UTC).isoformat(timespec="seconds")},
                              *[{"key": f"rows_{n}", "value": str(c)} for n, c in counts.items()],
                              *[{"key": str(k), "value": str(v)} for k, v in (meta or {}).items()]])
    try:
        if kind == "sqlite":
            con = sqlite3.connect(tmp)
            try:
                for n, df in tables.items():
                    df.to_sql(n, con, index=False)
                meta_rows.to_sql("_meta", con, index=False)
                con.commit()
            finally:
                con.close()
        else:
            try:
                import duckdb  # type: ignore
            except ImportError as exc:
                raise RuntimeError("DuckDB is not installed (pip install duckdb); use a .sqlite file instead") from exc
            con = duckdb.connect(str(tmp))
            try:
                for n, df in tables.items():
                    con.register("_src", df)
                    con.execute(f"CREATE TABLE {n} AS SELECT * FROM _src")
                    con.unregister("_src")
                con.register("_src", meta_rows)
                con.execute("CREATE TABLE _meta AS SELECT * FROM _src")
            finally:
                con.close()
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"path": str(path), "format": kind, "tables": counts, "bytes": path.stat().st_size}


def connector_board(cache: Path | None = None) -> list[dict]:
    """Latest reading and change for each Dec 15 connector from its cached pull (none is fetched here)."""
    from tsppredictor.connectors import dec15 as c

    out = []

    def add(cid, label, rows, key, date_key="date", where=None):
        rec = c._cache_file(cid, cache)
        sub = [r for r in rows if where is None or where(r)]
        ch = c.latest_change(sub, key, date_key)
        out.append({"connector": cid, "series": label, "as_of": ch["as_of"] if ch else None, "value": ch["value"] if ch else None,
                    "prior": ch["prior"] if ch else None, "change": ch["change"] if ch else None})
        return rec

    for cid in c.SPECS:
        f = c._cache_file(cid, cache)
        if not f.exists():
            out.append({"connector": cid, "series": c.SPECS[cid]["name"], "as_of": None, "value": None, "prior": None, "change": None,
                        "status": "not pulled yet"})
            continue
        rec = json.loads(f.read_text(encoding="utf-8"))
        rows = rec.get("rows", [])
        n0 = len(out)
        if cid in ("nyfed_wei", "kc_lmci"):
            for s in c.SPECS[cid]["series"]:
                add(cid, s, rows, "value", where=lambda r, s=s: r["series"] == s)
        elif cid == "richmond_mfg":
            add(cid, "composite (seasonally adjusted)", rows, "sa_mfg_composite", "month")
        elif cid == "ofr_fsi":
            add(cid, "OFR FSI", rows, "fsi")
        elif cid == "philly_ads":
            add(cid, "ADS index", rows, "ads")
        elif cid == "ecb_rates":
            for rate in sorted({r["rate"] for r in rows}):
                add(cid, rate, rows, "pct", "effective", where=lambda r, rate=rate: r["rate"] == rate)
        elif cid == "dts_cash":
            add(cid, "TGA closing balance ($ millions)", rows, "tga_close_musd")
        for o in out[n0:]:
            o["status"] = "ok" if o["as_of"] else "no readings"
            o["retrieved_at"] = rec.get("retrieved_at")
    return out


def connector_board_page(rows: Sequence[Mapping]) -> str:
    return _page("Macro context board (Dec 15 connectors)", _table([{k: ("" if v is None else v) for k, v in r.items()} for r in rows]),
                 "Context only, never a model input or a signal. Pull with 'tsp dec15-connect ID --enable'.")


# ================================================================ pages
def write_addon_pages(out: Path, *, snap, user_dir: Path, now: datetime | None = None, cache: Path | None = None) -> list[str]:
    """Write the Dec 15 pages offline. Real-data pages use the bundled snapshot; calculators use labelled example inputs you replace."""
    from tsppredictor import dec13_pack as d13
    from tsppredictor.dec14_pack import with_provenance_footer

    now = now or datetime.now(UTC)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    daily = snap.daily
    prices = daily[list(FUNDS)]
    src_d, src_m = "tsp_daily_share_prices.csv", "tsp_monthly_returns_pct.csv"
    pages: dict[str, str] = {}
    cs = cs_spread_tracker(prices)
    pages["cs-spread.html"] = with_provenance_footer(cs_spread_page(cs), [src_d])
    for fund in ("C", "S"):
        pages[f"return-calendar-{fund.lower()}.html"] = with_provenance_footer(
            _page(f"Return calendar: {fund} Fund", return_calendar_html(return_calendar(snap.monthly, fund)), EDU), [src_m])
    rib = equity_ribbons(prices["C"].pct_change().dropna().iloc[-2520:], n_boot=300, seed=0)
    pages["equity-ribbons.html"] = with_provenance_footer(_page("C Fund equity curve with resampled bands (last 10 years)", equity_ribbons_svg(rib), rib["note"]), [src_d])
    runs = inversion_runs(snap.h15)
    pages["curve-inversions.html"] = _page("Yield curve inversions (10-year minus 3-month, H.15)", inversion_chart_svg(snap.h15) + _table(runs[-12:]),
                                           "Federal Reserve H.15 data bundled with the snapshot. " + EDU)
    pages["yearly-overlay-c.html"] = with_provenance_footer(_page("C Fund year-over-year overlay", yearly_overlay_svg(yearly_overlay(prices, "C", first_year=2004)), EDU), [src_d])
    gap = h15_gap_note(snap.h15, daily.index)
    pages["h15-gaps.html"] = _page("H.15 gap note", "<ul>" + "".join(f"<li>{_esc(n)}</li>" for n in gap["notes"]) + "</ul>", gap["note"])
    pages["fund-story.html"] = with_provenance_footer(fund_story_page(fund_story(snap.events, prices, limit=15)), [src_d])
    pages["model-fact-sheets.html"] = model_fact_sheets_page(model_fact_sheets())
    try:
        picks, _reasons = d13.rule_picks(snap)
        names = list(picks)
        if len(names) >= 2:
            dd = disagreement_diary(picks[names[0]], picks[names[1]], snap.monthly, names[0], names[1])
            pages["disagreement-diary.html"] = _page(f"Disagreement diary: {names[0]} vs {names[1]}", _table(dd["rows"][-24:]),
                                                     f"{dd['scored']} scored months. {dd['note']}")
        g = g_fund_opportunity(picks[names[0]], snap.monthly, "C")
        pages["g-fund-opportunity.html"] = _page(f"G Fund opportunity meter: {names[0]} path vs C Fund",
                                                 _table([{k: v for k, v in g.items() if k not in ("rows", "note", "worst_cost_month", "best_saved_month")}]) + _table(g["rows"][-12:]), g["note"])
    except Exception as exc:  # a rule or data problem must not stop the other pages
        pages["disagreement-diary.html"] = _page("Disagreement diary", f"<p>Not written: {_esc(str(exc)[:200])}</p>")
    sched = rmd_timeline(1975)
    pages["rmd-timeline.html"] = _page("RMD age planner (example: born 1975)", _table(sched["timeline"]), f"{sched['roth_note']} Source: {sched['source']} checked {sched['source_checked']}. {sched['note']}")
    fp = fers_pension_sketch(8_000_000, 25, 6, 62, "partial")
    pages["high3-pension.html"] = _page("High-3 pension sketch (example: $80,000 high-3, 25 years 6 months, retire at 62, 25% survivor)",
                                        _table([{k: v for k, v in fp.items() if k not in ("note",)}]), f"Source: {fp['source']}. {fp['note']}")
    md = military_deposit_payback(3_000_000, 150_000, 48, 8_000_000, 25, 6, 62)
    pages["military-deposit.html"] = _page("Military deposit payback (example figures)", _table([{k: v for k, v in md.items() if k != "note"}]), md["note"])
    ws = withdrawal_sequencer(40_000_000, 10_000_000, 6_000_000, 1_000_000, 5_000_000, years=10)
    pages["withdrawal-sequencer.html"] = _page("Withdrawal sequencer (example figures, education only)", _table(
        [{"order": k, "years over ceiling": v["years_over_ceiling"], "peak taxable income": _dollars(v["peak_taxable_income"]), "ran short in year": v["ran_short_in_year"]}
         for k, v in ws["orders"].items()]), ws["note"])
    sv = survivor_income({"name": "Spouse A", "pension": 400_000, "pension_survivor": 100_000, "social_security": 250_000, "tsp_withdrawal": 150_000},
                         {"name": "Spouse B", "pension": 0, "social_security": 180_000, "tsp_withdrawal": 100_000}, "a")
    pages["survivor-income.html"] = _page("Survivor income sketch (example: Spouse A dies first)", _table(sv["lines"]) + f"<p>Before {_dollars(sv['before_cents'])} a month, after {_dollars(sv['after_cents'])}.</p>", sv["note"])
    pages["macro-context-board.html"] = connector_board_page(connector_board(cache))
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    return sorted(pages)
