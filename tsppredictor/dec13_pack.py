"""Dec 13, 2026 idea pack: TSP Predictor section (improvements, functions, add-ons).

Educational decision support, not financial advice. Offline and deterministic: nothing in this module makes
a network call, reads a TSP account, or sends anything. The paper-trade ledger records hypothetical moves only
(no money, no TSP login) and checks each one against the repo's own interfund-transfer simulator.
New network connectors for this pack live in tsppredictor/connectors/dec13.py and are off by default.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
from collections.abc import Iterable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import FUNDS, NOT_ADVICE
from tsppredictor.dec03_pack import _page, _table

SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "snapshot"
PAPER_FILE = "paper_trades.jsonl"
TRADING_DAYS = 252
EDU = "Educational, historical only. Not a forecast or advice."


def _esc(v) -> str:
    return html.escape(str(v))


# ================================================================ improvements
def rule_hit_rates(chosen: Mapping[str, Iterable], labels: Iterable, min_n: int = 10) -> list[dict]:
    """I1: hit rate and sample size per rule (pick == best fund label). Unlabelled rows are not counted."""
    lab = list(labels)
    out = []
    for name, picks in chosen.items():
        p = list(picks)
        if len(p) != len(lab):
            raise ValueError(f"{name}: picks and labels differ in length")
        pairs = [(a, b) for a, b in zip(p, lab) if b is not None and a is not None and not (isinstance(b, float) and np.isnan(b))]
        n = len(pairs)
        hits = sum(1 for a, b in pairs if a == b)
        out.append({"rule": name, "n": n, "hits": hits, "hit_rate": (hits / n) if n else None, "small_sample": n < min_n})
    return out


def rule_hit_rate_footnote(row: Mapping) -> str:
    """I1: one-line footnote, e.g. 'sma: hit rate 41% over 120 labelled periods.'"""
    if not row.get("n"):
        return f"{row['rule']}: no labelled periods yet."
    flag = " (small sample, read with care)" if row.get("small_sample") else ""
    return f"{row['rule']}: hit rate {row['hit_rate'] * 100:.0f}% over {row['n']} labelled periods{flag}."


def vintage_as_of(first_print: Mapping[str, pd.DataFrame], as_of: str) -> dict:
    """I2: pick any past date and keep only the first-print values that had been published by then."""
    when = pd.Timestamp(as_of)
    if when > pd.Timestamp(date.today()):
        raise ValueError("as_of cannot be in the future")
    out: dict[str, pd.DataFrame] = {}
    for series, frame in (first_print or {}).items():
        if frame is None or len(frame) == 0:
            out[series] = frame
            continue
        if "first_published" not in frame:
            raise ValueError(f"{series}: no first_published column, so its vintage cannot be dated")
        pub = pd.to_datetime(frame["first_published"], errors="coerce")
        out[series] = frame[pub.notna() & (pub <= when)].reset_index(drop=True)
    return {"as_of": str(when.date()), "first_print": out,
            "known_rows": {k: (0 if v is None else len(v)) for k, v in out.items()}}


OUTCOME_TAGS = ("right", "wrong", "too_early")


def outcome_tag_counts(scores: Mapping[str, Mapping]) -> dict:
    """I3: counts of right / wrong / too_early / unclear self-scores (from dec10 read_scores)."""
    counts = {k: 0 for k in (*OUTCOME_TAGS, "unclear")}
    for row in scores.values():
        r = str(row.get("result"))
        counts[r] = counts.get(r, 0) + 1
    return counts


def reliability_strip_svg(bins: Iterable[Mapping], width: int = 160, height: int = 40, label: str = "") -> str:
    """I4: a small reliability strip for one model: bar height = observed hit rate, red tick = mean confidence.

    Bin rows use the keys of backtest.honesty.reliability() (mean_confidence or confidence, hit_rate or
    accuracy, count). Empty bins are skipped, never drawn as zero."""
    rows = [b for b in bins if (b.get("count") or 0) > 0]
    if not rows:
        return f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(label)} no reliability data'><text x='2' y='{height // 2}' font-size='10'>no data</text></svg>"
    w = width / len(rows)
    parts = []
    for i, b in enumerate(rows):
        conf = float(b.get("mean_confidence", b.get("confidence", 0.0)))
        hit = float(b.get("hit_rate", b.get("accuracy", 0.0)))
        h = hit * height
        parts.append(f"<rect x='{i * w + 1:.1f}' y='{height - h:.1f}' width='{w - 2:.1f}' height='{h:.1f}' fill='#4a78b5'>"
                     f"<title>conf {conf:.2f}, hit {hit:.2f}, n {int(b['count'])}</title></rect>")
        parts.append(f"<line x1='{i * w:.1f}' x2='{(i + 1) * w:.1f}' y1='{height - conf * height:.1f}' y2='{height - conf * height:.1f}' stroke='#c33' stroke-width='2'/>")
    return (f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(label)} reliability strip'>"
            + "".join(parts) + "</svg>")


def manifest_hashes(manifest: Path | None = None) -> dict[str, str]:
    """I5: snapshot file -> sha256_16 from data/snapshot/MANIFEST.csv."""
    path = manifest or SNAPSHOT / "MANIFEST.csv"
    with Path(path).open(encoding="utf-8") as f:
        return {r["path"]: r["sha256_16"] for r in csv.DictReader(f)}


def provenance_span(value, source: str, hashes: Mapping[str, str]) -> str:
    """I5: wrap a number so hovering shows the snapshot file and its manifest hash. Unknown source is marked."""
    h = hashes.get(source)
    title = f"source {source} sha256 {h}" if h else f"source {source}: not in MANIFEST, unverified"
    return f"<span class='prov' title='{_esc(title)}'>{_esc(value)}</span>"


def verify_manifest_hash(source: str, hashes: Mapping[str, str], root: Path | None = None) -> bool | None:
    """I5: recompute a file's sha256 prefix and compare it to the manifest (the tooltip is only as good as this).
    None when the file is not present locally (optional files), so absence is never reported as verified."""
    p = (root or SNAPSHOT) / source
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[: len(hashes[source])] == hashes[source]


def window_disclosure(row: Mapping, data_start: str) -> str:
    """I6: one line naming the train/test window beside a result."""
    start, end = row.get("oos_start"), row.get("oos_end")
    if not start or not end:
        return "Window not recorded for this result; treat it as unverified."
    extra = ""
    if row.get("cadence"):
        extra = f" ({row['cadence']}, {row.get('lag', '?')}-period lag)"
    return f"Walk-forward: each fold trains only on data from {data_start} up to its test start; out-of-sample test {start} to {end}{extra}."


def drawdown_series(prices: pd.Series) -> pd.Series:
    p = prices.dropna()
    return p / p.cummax() - 1.0


def drawdown_overlay_svg(prices: pd.DataFrame, signal_fund: str, benchmark: str = "C", width: int = 900, height: int = 120) -> str:
    """I8: benchmark drawdown area to sit under the signal chart (0 at top, worst drawdown at bottom)."""
    dd = drawdown_series(prices[benchmark])
    if dd.empty:
        raise ValueError("no prices")
    worst = float(dd.min()) or -1e-9
    n = len(dd)
    pts = " ".join(f"{i * width / max(n - 1, 1):.1f},{(v / worst) * height:.1f}" for i, v in enumerate(dd.to_numpy()))
    return (f"<svg width='{width}' height='{height}' role='img' aria-label='{_esc(benchmark)} drawdown under {_esc(signal_fund)} signal'>"
            f"<polygon points='0,0 {pts} {width},0' fill='rgba(200,60,40,.35)'/>"
            f"<text x='4' y='{height - 4}' font-size='11'>{_esc(benchmark)} worst drawdown {worst * 100:.1f}% "
            f"({_esc(str(dd.idxmin())[:10])})</text></svg>")


def event_shading(events: pd.DataFrame, start, end, categories: Iterable[str] | None = None) -> list[dict]:
    """I9: Plotly shapes shading each calendar event (events.csv) that overlaps [start, end].

    One-day events get a one-day band; events with an end_date span to it."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    keep = set(categories) if categories else None
    shapes = []
    for _, r in events.iterrows():
        if keep and r.get("category") not in keep:
            continue
        a = pd.Timestamp(r["event_date"])
        end_raw = r.get("end_date")
        b = pd.Timestamp(end_raw) if isinstance(end_raw, str) and end_raw else a + pd.Timedelta(days=1)
        if b < s or a > e:
            continue
        shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": str(max(a, s).date()), "x1": str(min(b, e).date()),
                       "y0": 0, "y1": 1, "fillcolor": "rgba(120,120,120,0.15)", "line": {"width": 0}, "layer": "below",
                       "name": str(r.get("title", r.get("event_id", "")))})
    return shapes


# ================================================================ functions
def rolling_sharpe_view(prices: pd.DataFrame, window: int = 252, rf: str = "G") -> pd.DataFrame:
    """F2: rolling annualised Sharpe of each fund's daily return in excess of the G Fund. Educational only."""
    if window < 20:
        raise ValueError("window must be at least 20 sessions")
    rets = prices.pct_change()
    ex = rets.sub(rets[rf], axis=0).drop(columns=[rf])
    mean = ex.rolling(window).mean()
    sd = ex.rolling(window).std(ddof=1)
    out = (mean / sd.replace(0, np.nan)) * np.sqrt(TRADING_DAYS)
    out.attrs["note"] = f"Rolling {window}-session Sharpe versus G. {EDU}"
    return out.dropna(how="all")


def _target(t):
    if isinstance(t, str):
        return t
    return {k: float(v) for k, v in t.items()}


def read_paper_trades(user_dir: Path) -> list[dict]:
    path = Path(user_dir) / PAPER_FILE
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def paper_trade(user_dir: Path, calendar, when: datetime, target: str | Mapping, note: str = "", account: str = "civilian") -> dict:
    """F7: record a hypothetical move (no money). Replays prior paper trades through TransferBook so the
    two-unrestricted-transfers-per-month rule and the noon ET cutoff apply. Rejected moves are logged as rejected."""
    from tsppredictor.rules.ift import TransferBook

    path = Path(user_dir) / PAPER_FILE
    book = TransferBook(calendar=calendar)
    for t in read_paper_trades(user_dir):
        if t["accepted"] and t["account"] == account:
            book.request(account, datetime.fromisoformat(t["requested_at"]), _target(t["target"]))
    res = book.request(account, when, _target(target))
    row = {"requested_at": when.isoformat(), "target": target if isinstance(target, str) else dict(target), "account": account,
           "accepted": bool(res.accepted), "reason": res.reason, "posting_date": str(res.posting_date)[:10], "month": res.month,
           "unrestricted_used": int(res.unrestricted_used), "note": note.strip()[:500], "hypothetical": True,
           "recorded_at": datetime.now(UTC).isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def paper_trade_ledger(trades: Iterable[Mapping], prices: pd.DataFrame) -> list[dict]:
    """F7: each accepted single-fund paper trade with its hypothetical return from posting date to the next one
    (or the latest price). Mixed allocations are listed without a return rather than approximated."""
    acc = sorted([t for t in trades if t.get("accepted")], key=lambda t: t["posting_date"])
    out = []
    last = prices.index.max()
    for i, t in enumerate(acc):
        start = pd.Timestamp(t["posting_date"])
        end = pd.Timestamp(acc[i + 1]["posting_date"]) if i + 1 < len(acc) else last
        row = {"posting_date": t["posting_date"], "target": t["target"] if isinstance(t["target"], str) else "mix",
               "until": str(end.date()), "hypothetical_return": None}
        if isinstance(t["target"], str) and start <= last:
            px = prices[t["target"]].loc[start:end].dropna()
            if len(px) >= 2:
                row["hypothetical_return"] = round(float(px.iloc[-1] / px.iloc[0] - 1), 6)
        out.append(row)
    return out


def signal_flips(picks: pd.Series) -> pd.DataFrame:
    """Rows where the pick changed: date, from, to."""
    s = picks.dropna()
    prev = s.shift(1)
    m = prev.notna() & (s != prev)
    return pd.DataFrame({"date": [str(i)[:10] for i in s.index[m]], "from": prev[m].tolist(), "to": s[m].tolist()})


def signal_flip_counter(picks: pd.Series) -> dict[int, int]:
    """F9: how many times the signal changed each calendar year (years with no flip show 0)."""
    s = picks.dropna()
    counts = {y: 0 for y in sorted({pd.Timestamp(i).year for i in s.index})}
    for d in signal_flips(s)["date"]:
        counts[int(d[:4])] += 1
    return counts


def assumption_cards() -> list[dict]:
    """F10: every modelling assumption as a card, each read from the code that enforces it (nothing hard-coded here)."""
    from tsppredictor import build, dec10_pack
    from tsppredictor.rules import ift

    ift_doc = [ln.strip().lstrip("* ").strip() for ln in (ift.__doc__ or "").split("\n\n") if ln.strip().startswith("*")]
    bullets = []
    for block in ift_doc:
        bullets += [b.replace("\n", " ").strip() for b in block.split("\n*")]
    cards = [{"id": f"ift-{i + 1}", "topic": "Interfund transfers", "text": " ".join(t.split()), "source": "tsppredictor/rules/ift.py"}
             for i, t in enumerate(bullets) if t]
    first = pd.read_csv(SNAPSHOT / "tsp_daily_share_prices.csv", usecols=[0], nrows=1).iloc[0, 0]
    cards += [
        {"id": "static-mix", "topic": "Baseline", "text": "Static baseline mix: " + ", ".join(
            f"{f} {w * 100:.0f}%" for f, w in zip(FUNDS, build.STATIC) if w), "source": "tsppredictor/build.py STATIC"},
        {"id": "small-sample", "topic": "Verdicts", "text": f"Fewer than {dec10_pack.SMALL_SAMPLE} scored items is styled neutral, never as a win.",
         "source": "tsppredictor/dec10_pack.py SMALL_SAMPLE"},
        {"id": "daily-start", "topic": "Data", "text": f"Daily share-price history starts {first} (bundled snapshot).",
         "source": "data/snapshot/tsp_daily_share_prices.csv"},
        {"id": "not-advice", "topic": "Scope", "text": NOT_ADVICE, "source": "tsppredictor/__init__.py NOT_ADVICE"},
    ]
    return cards


def assumption_cards_export(path: Path, fmt: str = "json") -> Path:
    """F10: write the cards as JSON or Markdown to a file you name."""
    cards = assumption_cards()
    path = Path(path)
    if fmt not in ("json", "md"):
        raise ValueError("fmt must be json or md")
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        path.write_text(json.dumps(cards, indent=2), encoding="utf-8")
    else:
        path.write_text("# Model assumptions\n\n" + "\n".join(f"- **{c['topic']}**: {c['text']} _({c['source']})_" for c in cards) + "\n", encoding="utf-8")
    return path


# ================================================================ add-ons (offline HTML)
def paper_trade_notebook(trades: list[Mapping], prices: pd.DataFrame) -> str:
    """A2: the paper-trade journal with hypothetical results; rejected moves shown with the rule's reason."""
    rejected = [{"requested_at": t["requested_at"], "target": t["target"], "reason": t["reason"]} for t in trades if not t.get("accepted")]
    body = "<h2>Accepted (hypothetical)</h2>" + _table(paper_trade_ledger(trades, prices))
    body += "<h2>Rejected by the transfer rule</h2>" + _table(rejected)
    return _page("Paper Trade Notebook", body, "Hypothetical moves only: no money, no TSP account. " + EDU)


def signal_changelog(picks: Mapping[str, pd.Series], reasons: Mapping[str, str] | None = None) -> list[dict]:
    """A4: every pick change per rule, newest first, with the rule's own one-line definition as the why."""
    rows = []
    for name, s in picks.items():
        why = (reasons or {}).get(name, "")
        for r in signal_flips(s).to_dict("records"):
            rows.append({"date": r["date"], "rule": name, "from": r["from"], "to": r["to"], "why": why})
    return sorted(rows, key=lambda r: (r["date"], r["rule"]), reverse=True)


def signal_changelog_page(rows: list[Mapping], limit: int = 200) -> str:
    return _page("Signal Changelog", _table(list(rows)[:limit]), EDU)


def assumption_cards_page() -> str:
    """A5: printable assumption cards."""
    cards = "".join(f"<section style='border:1px solid #999;padding:8px;margin:6px;break-inside:avoid'><b>{_esc(c['topic'])}</b>"
                    f"<p>{_esc(c['text'])}</p><small>{_esc(c['source'])}</small></section>" for c in assumption_cards())
    return _page("Assumption Cards", cards, "Print with your browser. Each card names the code that enforces it.")


def disagreement_matrix(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    """A7: share of periods where two models picked different funds, by year (rows) and month (columns)."""
    df = pd.concat({"a": a, "b": b}, axis=1).dropna()
    if df.empty:
        raise ValueError("the two series do not overlap")
    idx = pd.DatetimeIndex(df.index)
    dis = (df["a"] != df["b"]).astype(float)
    return dis.groupby([idx.year, idx.month]).mean().unstack()


def disagreement_heatmap(a: pd.Series, b: pd.Series, name_a: str, name_b: str) -> str:
    m = disagreement_matrix(a, b)
    head = "<tr><th>year</th>" + "".join(f"<th>{c}</th>" for c in m.columns) + "</tr>"
    body = ""
    for y, row in m.iterrows():
        tds = "".join("<td style='background:#eee'></td>" if pd.isna(v) else
                      f"<td style='background:rgba(200,60,40,{v:.2f})' title='{v * 100:.0f}% disagree'>{v * 100:.0f}</td>" for v in row)
        body += f"<tr><th>{y}</th>{tds}</tr>"
    both = pd.concat({"a": a, "b": b}, axis=1).dropna()
    overall = float((both["a"] != both["b"]).mean())
    return _page(f"Disagreement Heatmap: {name_a} vs {name_b}",
                 f"<p>Overall {overall * 100:.0f}% of periods disagree.</p><table>{head}{body}</table>", EDU)


def freshness_status(last_price_date: date | str, now: datetime | None = None, warn_days: int = 4) -> dict:
    """A8: green/orange/red dot for the menu bar from the age of the latest share price (calendar days)."""
    from tsppredictor.dec08_pack import price_age_days

    age = price_age_days(last_price_date, now)
    color = "green" if age <= warn_days else "orange" if age <= 2 * warn_days else "red"
    return {"age_days": age, "color": color, "last_price": str(last_price_date)[:10]}


def swiftbar_lines(status: Mapping) -> str:
    """A8: SwiftBar/xbar plugin output (first line is the menu bar title)."""
    return (f"TSP \u25cf | color={status['color']}\n---\nLatest share price {status['last_price']} ({status['age_days']} days old)\n"
            "Educational tool, not advice\n")


def replay_reel(prices: pd.DataFrame, picks: pd.Series | None = None, fund: str = "C") -> str:
    """A9: scrubbable timeline: drag the slider to replay growth of $1 in a fund and the pick on that date."""
    p = prices[fund].dropna()
    w = (p / p.iloc[0]).round(4)
    frames = [{"d": str(i)[:10], "w": float(v)} for i, v in w.items()]
    if picks is not None:
        s = picks.dropna()
        s = s[~s.index.duplicated()].reindex(w.index, method="ffill")
        for f, v in zip(frames, s.tolist()):
            f["pick"] = None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
    data = json.dumps(frames).replace("</", "<\\/")
    body = (f"<input id='s' type='range' min='0' max='{len(frames) - 1}' value='0' style='width:100%'><p id='o'></p>"
            f"<script>const F={data};const s=document.getElementById('s'),o=document.getElementById('o');"
            "function u(){const f=F[s.value];o.textContent=f.d+'  growth of $1: '+f.w.toFixed(4)+(f.pick?'  pick: '+f.pick:'');}"
            "s.addEventListener('input',u);u();</script>")
    return _page(f"Backtest Replay Reel ({fund})", body, EDU)


def _label(w: np.ndarray) -> str | None:
    """Weights row -> fund letter (100% in one fund) or a compact mix label; all-NaN rows -> None."""
    if np.isnan(w).all():
        return None
    w = np.nan_to_num(w)
    i = int(np.argmax(w))
    if w[i] >= 0.999:
        return FUNDS[i]
    return "/".join(f"{f}{x * 100:.0f}" for f, x in zip(FUNDS, w) if x > 1e-9)


def rule_picks(snap) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Monthly picks of every bundled rule on the real snapshot, plus each rule's docstring as its reason."""
    from tsppredictor.features.monthly import build_monthly_features
    from tsppredictor.models.rules import RULES, all_rules

    feats = build_monthly_features(snap.monthly, snap.h15, snap.bls, snap.gpr_monthly)
    picks = {RULES[k][0]: pd.Series([_label(row) for row in np.asarray(v, dtype=float)], index=feats.index, dtype=object)
             for k, v in all_rules(feats).items()}
    reasons = {RULES[k][0]: " ".join((fn.__doc__ or "").split()) for k, (_n, fn) in RULES.items()}
    return picks, reasons


def write_addon_pages(out: Path, *, prices: pd.DataFrame, picks: Mapping[str, pd.Series], reasons: Mapping[str, str],
                      trades: list[Mapping], events: pd.DataFrame) -> list[str]:
    """Write the Dec 13 add-on pages to a local folder (nothing is sent)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pages = {
        "paper-trade-notebook.html": paper_trade_notebook(trades, prices),
        "assumption-cards.html": assumption_cards_page(),
        "signal-changelog.html": signal_changelog_page(signal_changelog(picks, reasons)),
        "replay-reel.html": replay_reel(prices, None, "C"),
        "drawdown-overlay.html": _page("C Fund drawdown overlay", drawdown_overlay_svg(prices, "C"), EDU),
        "event-shading.json": json.dumps(event_shading(events, prices.index.min(), prices.index.max()), indent=1),
    }
    names = list(picks)
    if len(names) >= 2:
        pages["disagreement-heatmap.html"] = disagreement_heatmap(picks[names[0]], picks[names[1]], names[0], names[1])
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    return sorted(pages)
