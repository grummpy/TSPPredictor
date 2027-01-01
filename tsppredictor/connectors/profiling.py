"""Profile each price snapshot and flag odd shifts (whylogs when installed).

A compact native profile (per-fund count/mean/std of daily returns, last price,
and a digest of older rows) is always computed.

Baseline and history (Nov 27 2026 pack):

* ``price_profile.json`` is the *acknowledged baseline*. A build compares
  against it but no longer overwrites it, so a flag keeps showing until you
  run ``tsp profile acknowledge`` (or press Acknowledge on the Data Drift card).
  Builds of the same snapshot therefore produce the same flags.
* Every build also saves its profile into ``profiles/`` (last ``KEEP`` kept) for
  the Profile Timeline.
* All writes go through a temp file and ``os.replace``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor.paths import cache_dir

FUNDS = ("G", "F", "C", "S", "I")
KEEP = 24
# A flag when a fund's daily-return volatility is this many times higher or lower
# than in the baseline. 1.414 (the square root of 2) is the threshold the old
# ``log(z)/4`` with z=4 actually applied.
VOLATILITY_RATIO = 1.414
DIGEST_KEEP_LAST = 5


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        # A failed write must not leave a stray temp file next to the profile.
        tmp.unlink(missing_ok=True)


def history_digest(prices: pd.DataFrame, keep_last: int = DIGEST_KEEP_LAST, rows: int | None = None) -> dict:
    """SHA-256 of every row except the newest ``keep_last`` (or of the first ``rows`` rows).

    Values are rounded to 6 decimals and NaN is written as an empty field, so the
    digest only changes when a stored price actually changes.
    """
    if keep_last < 0:
        raise ValueError("keep_last must be >= 0")
    frame = prices.sort_index()
    n = len(frame) - keep_last if rows is None else min(int(rows), len(frame))
    n = max(n, 0)
    head = frame.iloc[:n]
    h = hashlib.sha256()
    for ts, row in zip(head.index, head.itertuples(index=False)):
        vals = ["" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{float(v):.6f}" for v in row]
        h.update((pd.Timestamp(ts).strftime("%Y-%m-%d") + "," + ",".join(vals) + "\n").encode())
    return {"rows": int(n), "columns": [str(c) for c in head.columns], "sha256": h.hexdigest()}


def _fund_profile(series: pd.Series) -> dict:
    raw = pd.to_numeric(series, errors="coerce")
    # Nov 29: gaps inside the history (not leading rows before the fund existed) and non-positive prices.
    present = raw.notna()
    inner = raw[present.idxmax():] if present.any() else raw.iloc[0:0]
    nan_gaps = int(inner.isna().sum())
    series = raw.dropna()
    nonpositive = int((series <= 0).sum())
    rets = series.pct_change().dropna()
    return {"count": int(series.size), "last": float(series.iloc[-1]) if series.size else None,
            "ret_mean": float(rets.mean()) if rets.size else None,
            "ret_std": float(rets.std(ddof=1)) if rets.size > 1 else None,
            "nan_gaps": nan_gaps, "nonpositive": nonpositive}


def profile(prices: pd.DataFrame) -> dict:
    out = {}
    for fund in FUNDS:
        if fund not in prices.columns:
            continue
        out[fund] = _fund_profile(prices[fund])
    return out


def l_fund_profile(l_frame: pd.DataFrame | None) -> dict:
    """Native profile for every L Fund column (L2050, L Income, ...)."""
    if l_frame is None:
        return {}
    return {str(col): _fund_profile(l_frame[col]) for col in l_frame.columns
            if str(col).startswith("L") and pd.to_numeric(l_frame[col], errors="coerce").notna().any()}


def compare(previous: dict, current: dict, *, volatility_ratio: float | dict = VOLATILITY_RATIO) -> list[dict]:
    """Flags: fewer rows than before, a return std at least ``volatility_ratio`` times higher or lower,
    and (Nov 29) new NaN gaps or non-positive prices. ``volatility_ratio`` may be a dict per fund.

    The default ``volatility_ratio`` of 1.414 is the old ``z**(1/4)`` threshold
    (z=4), so the same moves are flagged as before.
    """
    per_fund = volatility_ratio if isinstance(volatility_ratio, dict) else {}
    default = VOLATILITY_RATIO if isinstance(volatility_ratio, dict) else volatility_ratio
    for value in [default, *per_fund.values()]:
        if value <= 1:
            raise ValueError("volatility_ratio must be greater than 1")
    flags = []
    for fund, now in current.items():
        before = previous.get(fund)
        if not before or not isinstance(now, dict) or "count" not in now:
            continue
        flags += _gap_flags_for(fund, before, now)
        volatility_ratio = float(per_fund.get(fund, default))
        if now["count"] < before["count"]:
            flags.append({"fund": fund, "flag": "rows_decreased", "before": before["count"], "now": now["count"]})
        if before.get("ret_std") and now.get("ret_std"):
            ratio = now["ret_std"] / before["ret_std"]
            if abs(np.log(ratio)) > np.log(volatility_ratio):
                flags.append({"fund": fund, "flag": "volatility_shift", "before": before["ret_std"],
                              "now": now["ret_std"], "ratio": round(float(ratio), 4),
                              "threshold": volatility_ratio})
    return flags


def _gap_flags_for(fund: str, before: dict, now: dict) -> list[dict]:
    out = []
    for key, flag in (("nan_gaps", "new_nan_gaps"), ("nonpositive", "nonpositive_prices")):
        if key not in before:
            continue  # baselines written before Nov 29 have no gap counts; don't flag old gaps as new
        was, is_now = int(before.get(key) or 0), int(now.get(key) or 0)
        if is_now > was:
            out.append({"fund": fund, "flag": flag, "before": was, "now": is_now})
    return out


def gap_flags(previous: dict, prices: pd.DataFrame) -> list[dict]:
    """New NaN gaps and non-positive prices since the baseline ``previous``."""
    flags = []
    for fund in FUNDS:
        if fund in prices.columns and isinstance((previous or {}).get(fund), dict):
            flags += _gap_flags_for(fund, previous[fund], _fund_profile(prices[fund]))
    return flags


def fund_thresholds(prices: pd.DataFrame, *, window: int = 252, quantile: float = 0.95,
                    floor: float = VOLATILITY_RATIO, cap: float = 4.0) -> dict:
    """Suggested volatility-shift thresholds per fund from its own history.

    For each fund, the ratio between rolling one-year return std and the full-history std is computed
    in both directions; the threshold is that ratio's ``quantile``, kept between ``floor`` and ``cap``.
    A jumpy fund (G) gets a wider threshold; nothing is lowered below the shared default.
    """
    out = {}
    for fund in FUNDS:
        if fund not in prices.columns:
            continue
        rets = pd.to_numeric(prices[fund], errors="coerce").dropna().pct_change().dropna()
        if len(rets) < window * 2:
            out[fund] = {"threshold": floor, "basis": "too little history; using the shared default"}
            continue
        full = float(rets.std(ddof=1))
        rolling = rets.rolling(window).std(ddof=1).dropna()
        rolling = rolling[rolling > 0]
        if not full or rolling.empty:
            out[fund] = {"threshold": floor, "basis": "flat history; using the shared default"}
            continue
        ratio = np.exp(np.abs(np.log(rolling.to_numpy() / full)))
        value = float(min(cap, max(floor, np.quantile(ratio, quantile))))
        out[fund] = {"threshold": round(value, 3), "basis": f"p{int(quantile * 100)} of rolling {window}-session std ratio"}
    return out


def load_thresholds(store: Path) -> dict:
    """Optional ``profile_thresholds.json`` next to the baseline: {"G": 2.5, ...}. Missing means shared default."""
    path = store.parent / "profile_thresholds.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {str(k): float(v) for k, v in data.items() if isinstance(v, int | float) and float(v) > 1}


def save_thresholds(store: Path, thresholds: dict) -> Path:
    clean = {str(k): round(float(v), 3) for k, v in thresholds.items() if float(v) > 1}
    path = store.parent / "profile_thresholds.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, json.dumps(clean, indent=2, sort_keys=True))
    return path


def restatement_flags(baseline: dict, prices: pd.DataFrame) -> list[dict]:
    """Compare the baseline's stored digest with the same rows of today's prices."""
    old = (baseline or {}).get("_digest")
    if not old:
        return []
    cols = [c for c in old.get("columns", []) if c in prices.columns]
    if len(cols) != len(old.get("columns", [])):
        return [{"fund": "*", "flag": "history_restated", "detail": "price columns changed"}]
    now = history_digest(prices[cols], rows=old["rows"])
    if now["rows"] < old["rows"]:
        return [{"fund": "*", "flag": "history_restated", "detail": f"only {now['rows']} of {old['rows']} rows remain"}]
    if now["sha256"] != old["sha256"]:
        return [{"fund": "*", "flag": "history_restated", "detail": f"one or more of the first {old['rows']} rows changed"}]
    return []


def explain_flag(flag: dict) -> str:
    """One plain sentence for the dashboard."""
    kind = flag.get("flag")
    fund = flag.get("fund")
    if kind == "rows_decreased":
        return f"The {fund} price history has {flag['now']} rows, fewer than the {flag['before']} in the acknowledged profile. Rows went missing."
    if kind == "volatility_shift":
        ratio = flag.get("ratio") or (flag["now"] / flag["before"])
        direction = "higher" if ratio > 1 else "lower"
        times = ratio if ratio > 1 else 1 / ratio
        return f"{fund} daily-return volatility is {times:.2f} times {direction} than in the acknowledged profile."
    if kind == "new_nan_gaps":
        return f"The {fund} price history now has {flag['now']} missing day(s) inside it, up from {flag['before']}."
    if kind == "nonpositive_prices":
        return f"The {fund} price history has {flag['now']} zero or negative price(s); prices should always be positive."
    if kind == "history_restated":
        return f"Older prices changed in place since the acknowledged profile ({flag.get('detail', 'digest differs')})."
    return f"{fund}: {kind}."


def _profiles_dir(store: Path) -> Path:
    return store.parent / "profiles"


def _save_history(store: Path, record: dict) -> Path:
    folder = _profiles_dir(store)
    folder.mkdir(parents=True, exist_ok=True)
    body = json.dumps(record, indent=2, sort_keys=True)
    digest = hashlib.sha256(body.encode()).hexdigest()[:12]
    path = folder / f"profile-{record.get('data_as_of') or 'unknown'}-{digest}.json"
    if not path.exists():
        _atomic_write(path, body)
    files = sorted(folder.glob("profile-*.json"), key=lambda p: (p.stat().st_mtime, p.name))
    for old in files[:-KEEP]:
        old.unlink()
    return path


def profile_history(n: int = KEEP, store: Path | None = None) -> list[dict]:
    """The last ``n`` saved price profiles, oldest first."""
    store = store or (cache_dir() / "price_profile.json")
    folder = _profiles_dir(store)
    if not folder.exists():
        return []
    files = sorted(folder.glob("profile-*.json"), key=lambda p: (p.stat().st_mtime, p.name))[-n:] if n > 0 else []
    out = []
    for path in files:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        record["_file"] = path.name
        out.append(record)
    return out


def _now_iso() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()


def _ack_log_path(store: Path) -> Path:
    return store.parent / "profile_acks.jsonl"


def _log_ack(store: Path, entry: dict) -> None:
    path = _ack_log_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": _now_iso(), **entry}, sort_keys=True) + "\n")


def acknowledge_log(store: Path | None = None) -> list[dict]:
    """Every acknowledgment, oldest first: time, scope, flags cleared and reason."""
    store = store or (cache_dir() / "price_profile.json")
    path = _ack_log_path(store)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def acknowledge_flags(store: Path | None = None, reason: str = "") -> dict:
    """Make the latest saved profile the new baseline so current flags clear."""
    store = store or (cache_dir() / "price_profile.json")
    history = profile_history(1, store)
    if not history:
        return {"acknowledged": False, "reason": "no saved profile yet; run tsp build"}
    latest = {k: v for k, v in history[-1].items() if k != "_file"}
    baseline = {**latest.get("funds", {}), **latest.get("l_funds", {}), "_digest": latest.get("digest"),
                "_data_as_of": latest.get("data_as_of"), "_set_at": _now_iso()}
    _atomic_write(store, json.dumps(baseline, indent=2, sort_keys=True))
    flags = latest.get("flags", [])
    _log_ack(store, {"scope": "all", "cleared": [f"{f.get('fund')}:{f.get('flag')}" for f in flags],
                     "reason": str(reason)[:500], "baseline_data_as_of": latest.get("data_as_of")})
    return {"acknowledged": True, "baseline_data_as_of": latest.get("data_as_of"), "cleared": len(flags)}


def accept_one_flag(store: Path | None, fund: str, flag: str, reason: str = "") -> dict:
    """Accept one fund's flag: only that fund's baseline entry (or the digest, for a restatement) moves.

    Other flags stay. Every acceptance is written to the acknowledgment log with its reason.
    """
    store = store or (cache_dir() / "price_profile.json")
    if not store.exists():
        return {"accepted": False, "reason": "no baseline yet; run tsp build"}
    history = profile_history(1, store)
    if not history:
        return {"accepted": False, "reason": "no saved profile yet; run tsp build"}
    latest = history[-1]
    flags = latest.get("flags", [])
    match = [f for f in flags if f.get("fund") == fund and f.get("flag") == flag]
    if not match:
        return {"accepted": False, "reason": f"no current {flag} flag for {fund}"}
    baseline = json.loads(store.read_text(encoding="utf-8"))
    if flag == "history_restated":
        baseline["_digest"] = latest.get("digest")
    else:
        entry = latest.get("funds", {}).get(fund) or latest.get("l_funds", {}).get(fund)
        if entry is None:
            return {"accepted": False, "reason": f"{fund} is not in the latest profile"}
        fields = {
            "rows_decreased": "count",
            "volatility_shift": "ret_std",
            "new_nan_gaps": "nan_gaps",
            "nonpositive_prices": "nonpositive",
        }
        if flag not in fields:
            return {"accepted": False, "reason": f"cannot accept {flag} individually"}
        updated = dict(baseline.get(fund) or {})
        field = fields[flag]
        updated[field] = entry[field]
        baseline[fund] = updated
    baseline["_set_at"] = _now_iso()
    _atomic_write(store, json.dumps(baseline, indent=2, sort_keys=True))
    _log_ack(store, {"scope": "one", "cleared": [f"{fund}:{flag}"], "reason": str(reason)[:500],
                     "baseline_data_as_of": baseline.get("_data_as_of")})
    remaining = [f for f in flags if f not in match]
    return {"accepted": True, "fund": fund, "flag": flag, "remaining": len(remaining)}


def keep_flag(store: Path | None, fund: str, flag: str, note: str = "") -> dict:
    """Keep a flag in place and save a note about it. The baseline does not move."""
    store = store or (cache_dir() / "price_profile.json")
    _log_ack(store, {"scope": "keep", "cleared": [], "kept": f"{fund}:{flag}", "reason": str(note)[:500]})
    return {"kept": True, "fund": fund, "flag": flag}


def baseline_age(store: Path | None = None, *, data_as_of: str | None = None, stale_days: int = 90) -> dict:
    """Days (and data days) since the price-profile baseline was set, with a refresh hint when stale."""
    import datetime as _dt

    store = store or (cache_dir() / "price_profile.json")
    if not store.exists():
        return {"exists": False}
    try:
        baseline = json.loads(store.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"exists": True, "readable": False}
    set_at = baseline.get("_set_at")
    if set_at:
        when = _dt.datetime.fromisoformat(set_at)
    else:
        when = _dt.datetime.fromtimestamp(store.stat().st_mtime, _dt.UTC)
    now = _dt.datetime.now(_dt.UTC)
    days = max(0, (now - when).days)
    base_data = baseline.get("_data_as_of")
    data_days = None
    if base_data and data_as_of:
        data_days = int((pd.Timestamp(data_as_of) - pd.Timestamp(base_data)).days)
    stale = days >= stale_days or (data_days is not None and data_days >= stale_days)
    out = {"exists": True, "readable": True, "set_at": when.replace(microsecond=0).isoformat(),
           "set_at_source": "recorded" if set_at else "file time", "days": days,
           "baseline_data_as_of": base_data, "data_days": data_days, "stale": stale, "stale_days": stale_days}
    if stale:
        out["hint"] = (f"The baseline is {max(days, data_days or 0)} days old. If the recent flags are understood, "
                       "refresh it with `tsp profile acknowledge --reason ...`.")
    return out


def profile_diff(a: dict, b: dict) -> list[dict]:
    """Fund-by-fund differences between two saved price profiles (records from profile_history)."""
    fa = {**(a.get("funds") or {}), **(a.get("l_funds") or {})}
    fb = {**(b.get("funds") or {}), **(b.get("l_funds") or {})}
    rows = []
    for fund in sorted(set(fa) | set(fb)):
        x, y = fa.get(fund), fb.get(fund)
        if x is None or y is None:
            rows.append({"fund": fund, "change": "added" if x is None else "removed"})
            continue
        row = {"fund": fund}
        for key in ("count", "last", "ret_mean", "ret_std", "nan_gaps", "nonpositive"):
            if x.get(key) is None and y.get(key) is None:
                continue
            row[key] = {"a": x.get(key), "b": y.get(key)}
            if isinstance(x.get(key), int | float) and isinstance(y.get(key), int | float):
                row[key]["delta"] = round(float(y[key]) - float(x[key]), 10)
        if x.get("ret_std") and y.get("ret_std"):
            row["std_ratio"] = round(float(y["ret_std"]) / float(x["ret_std"]), 4)
        rows.append(row)
    return rows


def baseline_sha256(store: Path) -> str | None:
    return hashlib.sha256(store.read_bytes()).hexdigest() if store.exists() else None


def profile_snapshot(prices: pd.DataFrame, store: Path | None = None, *, l_frame: pd.DataFrame | None = None,
                     data_as_of: str | None = None) -> dict:
    store = store or (cache_dir() / "price_profile.json")
    current = profile(prices)
    l_current = l_fund_profile(l_frame)
    digest = history_digest(prices)
    previous = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    first = not previous
    thresholds = load_thresholds(store)
    ratio = {**{f: VOLATILITY_RATIO for f in thresholds}, **thresholds} if thresholds else VOLATILITY_RATIO
    flags = [] if first else compare(previous, {**current, **l_current}, volatility_ratio=ratio) + restatement_flags(previous, prices)
    if first:
        # First build: the profile becomes the baseline. Later builds compare against it.
        _atomic_write(store, json.dumps({**current, **l_current, "_digest": digest, "_data_as_of": data_as_of,
                                         "_set_at": _now_iso()}, indent=2, sort_keys=True))
    record = {"data_as_of": data_as_of, "funds": current, "l_funds": l_current, "digest": digest, "flags": flags}
    _save_history(store, record)
    result = {"kind": "price_profile", "funds": current, "l_funds": l_current, "flags": flags,
              "explanations": [explain_flag(f) for f in flags], "baseline_sha256": baseline_sha256(store),
              "baseline_data_as_of": (previous or {}).get("_data_as_of", data_as_of), "whylogs": False,
              "baseline_age": baseline_age(store, data_as_of=data_as_of), "thresholds": thresholds or None}
    try:
        import whylogs as why
    except ImportError:
        result["whylogs_reason"] = "whylogs not installed"
        return result
    try:
        view = why.log(pandas=prices.reset_index(drop=True)).view()
        view.write(str(store.with_suffix(".whylogs.bin")))
        result["whylogs"] = True
    except Exception as exc:  # noqa: BLE001 - optional add-on must never end the build
        result["whylogs_reason"] = f"whylogs failed: {type(exc).__name__}: {exc}"[:300]
    return result
