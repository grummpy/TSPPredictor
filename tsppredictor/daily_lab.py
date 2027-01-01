"""Nov. 29 isolated educational research tools. No network, account, or execution APIs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import random
import re
import statistics
import tempfile
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

DISCLAIMER = "Fictional/public research only; not a forecast, trading recommendation, or account tool."
VERSION = "2026-11-29"
MAX_BYTES = 2_000_000
MAX_ARCHIVE_BYTES = 32_000_000
MAX_ROWS = 5_000
UNITS = {"ratio", "percent", "bps"}
DOMAIN = {
    "BLS": ("bls.gov",),
    "ALFRED": ("stlouisfed.org",),
    "Census": ("census.gov",),
    "OECD": ("oecd.org",),
    "BEA": ("bea.gov",),
    "ECB": ("europa.eu",),
}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def strict_json(source):
    def pairs(values):
        out = {}
        for k, v in values:
            if k in out:
                raise ValueError("duplicate JSON member")
            out[k] = v
        return out

    def invalid(value):
        raise ValueError(f"nonfinite JSON constant: {value}")

    return json.loads(source, object_pairs_hook=pairs, parse_constant=invalid)


def load(path):
    with Path(path).open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("fixture exceeds size limit")
    return strict_json(raw), digest(raw)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def isoday(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("expected ISO YYYY-MM-DD")
    return date.fromisoformat(value)


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


def identifier(value):
    if (
        not isinstance(value, str)
        or len(value) > 100
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9./:_-]*", value)
    ):
        raise ValueError("invalid ID")
    return value


def sha256(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected lowercase SHA-256")
    return value


def safe_member(name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or name != path.as_posix()
        or "\\" in name
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError("invalid archive member")
    return name


def input_audit(declared, actual):
    for table in (declared, actual):
        for name in table:
            safe_member(name)
    checked = []
    for name in sorted(set(declared) | set(actual)):
        if name not in declared:
            checked.append({"path": name, "state": "undeclared", "sha256": sha256(actual[name])})
            continue
        if name not in actual:
            note = declared[name]
            if isinstance(note, dict) and isinstance(note.get("omission"), str) and note["omission"].strip():
                checked.append({"path": name, "state": "omitted", "reason": note["omission"]})
            else:
                checked.append({"path": name, "state": "missing", "expected_sha256": sha256(note)})
            continue
        measured = sha256(actual[name])
        note = declared[name]
        if isinstance(note, dict):
            state = "unexpectedly_present"
        else:
            state = "matched" if measured == sha256(note) else "hash_mismatch"
        checked.append({"path": name, "state": state, "sha256": measured})
    return {
        "ok": bool(checked) and all(r["state"] in {"matched", "omitted"} for r in checked),
        "inputs": checked,
    }


def zip_input_audit(path, declared, manifest_path="MANIFEST.csv"):
    """Inspect a bounded archive without extraction or following on-disk paths."""
    manifest_path = safe_member(manifest_path)
    with zipfile.ZipFile(path) as archive:
        info = archive.infolist()
        if len(info) > MAX_ROWS or sum(m.file_size for m in info) > MAX_ARCHIVE_BYTES:
            raise ValueError("archive exceeds inspection allowance")
        seen = set()
        actual = {}
        for m in info:
            if m.is_dir():
                continue
            name = safe_member(m.filename)
            if name in seen or (m.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("duplicate member or symbolic link")
            seen.add(name)
            actual[name] = archive.read(m)
        if manifest_path not in actual:
            raise ValueError("manifest absent")
        manifest_raw = actual.pop(manifest_path)
    measured = {n: digest(content) for n, content in actual.items()}
    manifest = {}
    for line in csv.DictReader(io.StringIO(manifest_raw.decode("utf-8"))):
        name = safe_member(line["path"])
        if name in manifest:
            raise ValueError("duplicate manifest row")
        checksum = line.get("sha256")
        if checksum:
            manifest[name] = sha256(checksum)
        else:
            prefix = line.get("sha256_16")
            if not isinstance(prefix, str) or not re.fullmatch(r"[0-9a-f]{16}", prefix):
                raise ValueError("invalid snapshot checksum prefix")
            manifest[name] = prefix
    requested = input_audit(declared, measured)
    by_name = {row["path"]: row for row in requested["inputs"]}
    rows = []
    for name in sorted(manifest.keys() | measured.keys()):
        expected, got = manifest.get(name), measured.get(name)
        declared_state = by_name.get(name, {}).get("state")
        if expected is None:
            state = "supplemental_full_sha256" if declared_state == "matched" else "undeclared"
        elif got is None:
            state = "explicitly_omitted" if declared_state == "omitted" else "missing"
        else:
            state = "matched" if got.startswith(expected) else "hash_mismatch"
        rows.append({"path": name, "state": state, "recorded_checksum": expected, "actual_sha256": got})
    good = {"matched", "explicitly_omitted", "supplemental_full_sha256"}
    verification = {
        "ok": bool(manifest) and all(r["state"] in good for r in rows),
        "inputs": rows,
        "source_digests": "includes_sha256_prefixes"
        if any(len(v) == 16 for v in manifest.values())
        else "full_sha256",
    }
    return {
        "ok": verification["ok"] and requested["ok"],
        "manifest": verification,
        "declared": requested,
        "manifest_sha256": digest(manifest_raw),
    }


def public_source(provider, value):
    p = urlparse(value)
    if (
        p.scheme != "https"
        or p.username
        or p.password
        or p.port is not None
        or not any(p.hostname == d or (p.hostname or "").endswith("." + d) for d in DOMAIN[provider])
    ):
        raise ValueError(f"expected official {provider} HTTPS source")
    return value


def normalize_vintages(rows):
    if not isinstance(rows, list) or len(rows) > MAX_ROWS:
        raise ValueError("expected bounded vintage rows")
    out = {}
    for row in rows:
        k = (identifier(row["series"]), isoday(row["period"]), isoday(row["known_on"]))
        if k in out or k[1] > k[2]:
            raise ValueError("duplicate release or release preceding observation date")
        v = row["value"]
        out[k] = {
            "series": k[0],
            "period": k[1].isoformat(),
            "known_on": k[2].isoformat(),
            "value": None if v is None else number(v),
            "unit": identifier(row["unit"]),
            "revision": identifier(row["revision"]),
            "source": row.get("source"),
            "reason": str(row.get("reason") or "source reason not given")[:300],
        }
    return out


def select_normalized(rows, cutoff):
    picked = {}
    for (series, period, known), row in rows:
        if known <= cutoff:
            key = (series, period)
            if key in picked and picked[key]["unit"] != row["unit"]:
                raise ValueError("unit changed between revisions")
            picked[key] = row
    return list(picked.values())


def as_of(rows, cutoff):
    return select_normalized(sorted(normalize_vintages(rows).items()), isoday(cutoff))


def historical_join(rows, dates):
    if len(dates) > 366:
        raise ValueError("research date count exceeds teaching bounds")
    normalized = sorted(normalize_vintages(rows).items())
    if len(dates) * len(normalized) > 20_000:
        raise ValueError("date/vintage product exceeds teaching bounds")
    return [
        {"research_date": cutoff.isoformat(), "observations": select_normalized(normalized, cutoff)}
        for cutoff in map(isoday, dates)
    ]


def cohort(score, observations, minimum=30):
    if type(observations) is not int or not 0 <= observations or type(minimum) is not int or minimum < 2:
        raise ValueError("invalid cohort size")
    score = number(score)
    return {
        "observations": observations,
        "shown_score": None if observations < minimum else round(score, 4),
        "warning": "Too few observations; no statistical confidence implied."
        if observations < minimum
        else None,
    }


def benchmark(view, proposed, previous=None):
    current = {
        "view": identifier(view),
        "benchmark_id": identifier(proposed["id"]),
        "label": str(proposed["label"])[:120],
        "revision": identifier(proposed["revision"]),
    }
    if previous and previous["view"] == current["view"] and previous != current:
        raise ValueError("benchmark change requires a different, explicitly labeled view")
    return current


def observation_status(sessions, observed, dates):
    expected = {isoday(day) for day in sessions}
    observed = {isoday(day) for day in observed}
    if not expected:
        raise ValueError("supply an explicit session calendar")
    first, last = min(expected), max(expected)
    result = []
    for ds in dates:
        day = isoday(ds)
        state = (
            "unknown_outside_calendar_coverage"
            if not first <= day <= last
            else "unexpected_observation"
            if day not in expected and day in observed
            else "scheduled_non_session"
            if day not in expected
            else "present"
            if day in observed
            else "missing_expected_observation"
        )
        result.append({"date": day.isoformat(), "status": state})
    return result


def pin_snapshot(root, bundle=None):
    """Read or publish an immutable, content-addressed local research generation."""
    root = Path(root)
    marker = root / "current"
    if bundle is not None:
        isoday(bundle["snapshot_date"])
        if not isinstance(bundle.get("plots"), list):
            raise ValueError("invalid snapshot plots")
        payload = encoded(bundle)
        if len(payload) > MAX_BYTES:
            raise ValueError("bundle too large")
        key = digest(payload)
        root.mkdir(parents=True, exist_ok=True)
        for destination, value in ((root / (key + ".json"), payload), (marker, key.encode("ascii"))):
            with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
                scratch = Path(f.name)
                try:
                    f.write(value)
                    f.flush()
                    os.fsync(f.fileno())
                    os.replace(scratch, destination)
                finally:
                    scratch.unlink(missing_ok=True)
        return key
    key = sha256(marker.read_text(encoding="ascii"))
    found, measured = load(root / (key + ".json"))
    if measured != key:
        raise ValueError("snapshot content differs from selected generation")
    return {"generation": key, "bundle": found}


def phases(center, pre, post, excluded):
    center = isoday(center)
    if type(pre) is not int or type(post) is not int or not 1 <= pre <= 365 or not 1 <= post <= 365:
        raise ValueError("window outside teaching bounds")
    return {
        "event": center.isoformat(),
        "pre": [(center - timedelta(days=pre)).isoformat(), (center - timedelta(days=1)).isoformat()],
        "post": [(center + timedelta(days=1)).isoformat(), (center + timedelta(days=post)).isoformat()],
        "excluded": [{"date": isoday(x["date"]).isoformat(), "reason": str(x["reason"])} for x in excluded],
        "offset_unit": "calendar_days",
    }


def temporal_label(training, evaluation, snapshot):
    t1, t2, e1, e2 = map(isoday, [*training, *evaluation])
    s = isoday(snapshot)
    if not t1 <= t2 < e1 <= e2 <= s:
        raise ValueError("overlapping or future-dated windows")
    return {
        "training": [t1.isoformat(), t2.isoformat()],
        "evaluation": [e1.isoformat(), e2.isoformat()],
        "snapshot_date": s.isoformat(),
    }


def machine_dates(values, locale):
    days = sorted(isoday(d) for d in values)
    fmt = {"US": "%m/%d/%Y", "UK": "%d/%m/%Y"}[locale]
    return {"comparison": [d.isoformat() for d in days], "display": [d.strftime(fmt) for d in days]}


def label_only(scenario, new_label):
    if set(scenario) != {"id", "label", "series_sha256"}:
        raise ValueError("scenario must contain only label and identity metadata")
    identifier(scenario["id"])
    sha256(scenario["series_sha256"])
    if not isinstance(new_label, str) or not 1 <= len(new_label.strip()) <= 120:
        raise ValueError("invalid label length")
    return {**scenario, "label": new_label.strip()}


def method_diff(left, right):
    for candidate in (left, right):
        if set(candidate) != {"sha256", "settings"} or sha256(candidate["sha256"]) != digest(
            encoded(candidate["settings"])
        ):
            raise ValueError("settings digest mismatch")
        if any(
            not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", k) or type(v) not in (str, int, bool, float)
            for k, v in candidate["settings"].items()
        ):
            raise ValueError("settings must be bounded scalars")
    a, b = left["settings"], right["settings"]
    return {
        "change_set": [
            {"name": key, "old": a.get(key), "new": b.get(key)}
            for key in sorted(a.keys() | b.keys())
            if a.get(key) != b.get(key)
        ],
        "left_sha256": left["sha256"],
        "right_sha256": right["sha256"],
    }


def glossary():
    return {
        "probability": "A model’s estimated chance of a defined event; 60% is not a 60% return.",
        "return": "A proportional gain or loss. Moving from 100 toy points to 103 is a 3% return.",
        "evaluation": "Compare estimated probabilities to observed outcomes over a held-out period.",
        "example": "A 60% chance of a positive move says nothing about its size.",
    }


def lineage(points, series):
    return [
        {
            "point": identifier(key),
            "provenance": series.get(key),
            "status": "linked" if series.get(key) else "unknown",
        }
        for key in points
    ]


def gaps(sessions, observed, dependencies):
    rows = observation_status(sessions, observed, sessions)
    return [
        {"date": r["date"], "value": None, "affected": list(dependencies.get(r["date"], []))}
        for r in rows
        if r["status"] == "missing_expected_observation"
    ]


def guard_units(rows, expected):
    if expected not in UNITS or not isinstance(rows, list) or not rows or len(rows) > MAX_ROWS:
        raise ValueError("missing rows or unsupported return unit")
    for row in rows:
        if row["unit"] != expected:
            raise ValueError("mixed units are not comparable")
        isoday(row["date"])
        number(row["value"])
    if len({r["date"] for r in rows}) != len(rows):
        raise ValueError("duplicate dates")
    return expected


def vintage_diff(rows, earlier, later):
    if isoday(earlier) >= isoday(later):
        raise ValueError("comparison dates out of order")
    a = {(r["series"], r["period"]): r for r in as_of(rows, earlier)}
    b = {(r["series"], r["period"]): r for r in as_of(rows, later)}
    return [
        {
            "series": s,
            "period": d,
            "before": a.get((s, d)),
            "after": b.get((s, d)),
            "change": "source_revision" if (s, d) in a else "first_publication",
        }
        for s, d in sorted(b)
        if a.get((s, d)) != b[(s, d)]
    ]


def bootstrap(values, seed, block, reps):
    values = [number(v) for v in values]
    if not 2 <= len(values) <= 120 or type(block) is not int or not 1 <= block <= len(values):
        raise ValueError("invalid teaching series/block")
    if type(reps) is not int or not 20 <= reps <= 5000 or type(seed) is not int:
        raise ValueError("invalid teaching repetitions/seed")
    rnd = random.Random(seed)
    distribution = []
    for _ in range(reps):
        trial = []
        for _ in range(math.ceil(len(values) / block)):
            i = rnd.randrange(len(values))
            trial += [values[(i + j) % len(values)] for j in range(block)]
        distribution.append(statistics.fmean(trial[: len(values)]))
    distribution.sort()
    return {
        "seed": seed,
        "block": block,
        "interval": [distribution[int((reps - 1) * p)] for p in (0.025, 0.975)],
        "method": "Circular block resampling of a fictional sample mean. Dependence and regime changes limit inference.",
    }


def private_folder(folder):
    folder = Path(folder).expanduser()
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("choose a real local folder")
    return {
        "selected": True,
        "included_in_export": False,
        "note": "Folder and contents not copied, enumerated, or serialized.",
    }


def quarter_edge(sessions, year, quarter):
    if type(year) is not int or not 1900 <= year <= 9998 or type(quarter) is not int or not 1 <= quarter <= 4:
        raise ValueError("invalid year/quarter")
    end = date(year + (quarter == 4), quarter * 3 % 12 + 1, 1)
    days = sorted({isoday(x) for x in sessions})
    if not days or days[-1] < end:
        raise ValueError("calendar does not cover the edge")
    start = date(year, quarter * 3 - 2, 1)
    earlier = [d for d in days if start <= d < end]
    if not earlier:
        raise ValueError("no sessions in requested quarter")
    return {
        "last_session": max(earlier).isoformat(),
        "next_session": min(d for d in days if d >= end).isoformat(),
        "calendar_only": True,
    }


def fact_cards(claims, manifest):
    result = []
    for claim in claims:
        row = manifest[identifier(claim["manifest_id"])]
        sha256(row["sha256"])
        key = identifier(claim["field"])
        result.append(
            {
                "field": key,
                "value": number(row["values"][key]),
                "manifest_id": claim["manifest_id"],
                "title": str(claim["title"])[:120],
                "sha256": row["sha256"],
            }
        )
    return result


def local_close(timestamp, zone):
    t = datetime.fromisoformat(timestamp)
    if t.utcoffset() is None:
        raise ValueError("explicit source offset required")
    d = t.astimezone(ZoneInfo(zone))
    return {
        "utc": t.astimezone(ZoneInfo("UTC")).isoformat(),
        "market_date": d.date().isoformat(),
        "zone": zone,
    }


def toy_weights(weights):
    result = {identifier(k): number(v) for k, v in weights.items()}
    if (
        not result
        or any(not 0 <= v <= 1 for v in result.values())
        or not math.isclose(sum(result.values()), 1)
    ):
        raise ValueError("toy weights must total 1")
    return {"weights": result, "total": 1, "kind": "fictional exercise"}


def return_basis(value, observed_periods, target_periods):
    value = number(value)
    if value <= -1 or type(observed_periods) is not int or type(target_periods) is not int:
        raise ValueError("return not compoundable or periods not integral")
    if not 1 <= observed_periods <= 3660 or not 1 <= target_periods <= 3660:
        raise ValueError("period count outside teaching bounds")
    try:
        result = math.expm1(math.log1p(value) * target_periods / observed_periods)
    except OverflowError as exc:
        raise ValueError("conversion overflow") from exc
    return {
        "value": number(result),
        "unit": "ratio",
        "from_periods": observed_periods,
        "to_periods": target_periods,
    }


def launch_inventory(manifest):
    host = manifest["configured_host"]
    port = manifest["configured_port"]
    if host not in {"127.0.0.1", "::1", "localhost"} or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("fixture must declare a valid loopback endpoint")
    return {
        "configured_host": host,
        "configured_port": port,
        "relative_app_path": safe_member(manifest["relative_app_path"]),
        "checked_live": False,
    }


def lint_label(text):
    flagged = list(
        re.finditer(
            r"\b(risk[- ]free|guarantee(?:d|s)?|always outperforms|no downside|certain profit)\b", text, re.I
        )
    )
    return [{"term": m.group(), "offset": m.start()} for m in flagged]


def readable_table(headers, rows):
    if not headers or any(len(row) != len(headers) for row in rows):
        raise ValueError("table shape mismatch")

    def elems(arr, tag):
        return "".join(f"<{tag}>{html.escape(str(cell))}</{tag}>" for cell in arr)

    return (
        "<div class='table-scroll'><table><caption>Fictional layout proof</caption><thead><tr>"
        + elems(headers, "th")
        + "</tr></thead><tbody>"
        + "".join("<tr>" + elems(row, "td") + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def manifest_diff(old, new):
    out = []
    for src in sorted(old.keys() | new.keys()):
        identifier(src)
        a, b = old.get(src), new.get(src)
        for row in (a, b):
            if row is not None:
                sha256(row["sha256"])
                if type(row["rows"]) is not int or row["rows"] < 0:
                    raise ValueError("invalid row count")
        out.append(
            {
                "source": src,
                "old": a,
                "new": b,
                "change": "missing"
                if b is None
                else "added"
                if a is None
                else "same"
                if a == b
                else "changed",
            }
        )
    return out


def bls_preview(payload, source, wanted, start, end):
    public_source("BLS", source)
    if payload.get("status") != "REQUEST_SUCCEEDED" or not start <= end:
        raise ValueError("BLS request did not succeed or invalid requested years")
    matches = [r for r in payload["Results"]["series"] if r["seriesID"] == identifier(wanted)]
    if len(matches) != 1:
        raise ValueError("expected exactly one matching BLS series")
    data = sorted(
        [
            {"year": int(r["year"]), "period": identifier(r["period"]), "value": number(float(r["value"]))}
            for r in matches[0]["data"]
            if start <= int(r["year"]) <= end
        ],
        key=lambda r: (r["year"], r["period"]),
    )
    return {"series_id": wanted, "requested_years": [start, end], "source": source, "rows": data}


def provider_vintage(rows, cutoff, provider):
    for row in rows:
        public_source(provider, row["source"])
    return {
        "provider": provider,
        "as_of": isoday(cutoff).isoformat(),
        "rows": as_of(rows, cutoff),
        "note": "Local normalized release fixture only. Revisions preserve their own known-on dates.",
    }


def census_dates(dataset, supported, source):
    public_source("Census", source)
    rows = supported.get(identifier(dataset))
    return {
        "dataset": dataset,
        "state": "unknown" if rows is None else "published_in_fixture",
        "release_dates": None if rows is None else sorted(isoday(d).isoformat() for d in rows),
        "source": source,
    }


def sdmx(rows, units, source, provider, asof):
    public_source(provider, source)
    cutoff = isoday(asof)
    result = []
    for row in rows:
        if isoday(row["available_on"]) > cutoff:
            continue
        observed = isoday(row["date"])
        if observed > isoday(row["available_on"]):
            raise ValueError("date cannot follow its publication")
        code = identifier(row["unit_code"])
        if code not in units:
            raise ValueError("unmapped unit code")
        result.append(
            {
                "series": identifier(row["series"]),
                "date": observed.isoformat(),
                "value": number(row["value"]),
                "unit": units[code],
                "unit_code": code,
                "age_days": (cutoff - observed).days,
            }
        )
    return {"provider": provider, "source": source, "as_of": asof, "rows": result}


def arrow_exchange(rows, expected):
    guard_units(rows, expected)
    import pyarrow as pa
    import pyarrow.ipc as ipc

    schema = pa.schema([("date", pa.date32()), ("value", pa.float64()), ("unit", pa.string())])
    table = pa.Table.from_pylist(
        [{"date": isoday(r["date"]), "value": number(r["value"]), "unit": expected} for r in rows],
        schema=schema,
    )
    stream = pa.BufferOutputStream()
    with ipc.new_file(stream, schema) as writer:
        writer.write_table(table)
    result = ipc.open_file(stream.getvalue()).read_all()
    if not result.equals(table):
        raise ValueError("Arrow IPC round-trip differs")
    return {
        "types": {f.name: str(f.type) for f in result.schema},
        "rows": result.num_rows,
        "ipc_sha256": digest(stream.getvalue().to_pybytes()),
    }


def chartspec(rows, expected, temporal):
    guard_units(rows, expected)
    labels = temporal_label(**temporal)
    return {
        "title": {
            "text": "Fictional return",
            "subtitle": [
                f"Training {labels['training'][0]} to {labels['training'][1]}",
                f"Evaluation {labels['evaluation'][0]} to {labels['evaluation'][1]}",
                f"Snapshot {labels['snapshot_date']}",
            ],
        },
        "data": {"values": rows},
        "mark": "line",
        "encoding": {
            "x": {"field": "date", "type": "temporal"},
            "y": {"field": "value", "type": "quantitative", "title": expected},
        },
    }


def quarto_note(title, rows, expected, temporal):
    guard_units(rows, expected)
    labels = temporal_label(**temporal)
    plain = re.sub(r"[^ A-Za-z0-9_.-]", "_", title)[:100]
    return (
        "---\ntitle: "
        + json.dumps(plain)
        + "\nformat: html\nexecute: false\n---\n\n"
        + f"{DISCLAIMER}\n\nTraining: {labels['training'][0]} to {labels['training'][1]}\n\n"
        + f"Evaluation: {labels['evaluation'][0]} to {labels['evaluation'][1]}\n\n"
        + f"Snapshot: {labels['snapshot_date']}\n\n| Date | Value ({expected}) |\n| --- | ---: |\n"
        + "".join(f"| {isoday(r['date']).isoformat()} | {number(r['value'])} |\n" for r in rows)
    )


def pandera_guard(rows, expected):
    # Core unit gate runs even if the optional adapter is unavailable.
    guard_units(rows, expected)
    import pandas as pd
    import pandera.pandas as pa

    schema = pa.DataFrameSchema(
        {
            "date": pa.Column(str, unique=True),
            "value": pa.Column(float),
            "unit": pa.Column(str, checks=pa.Check.isin([expected])),
        },
        strict=True,
    )
    data = pd.DataFrame([{"date": r["date"], "value": number(r["value"]), "unit": r["unit"]} for r in rows])
    schema.validate(data)
    return {"validated_rows": len(data), "unit": expected}


TOOLS = {
    161: input_audit,
    162: historical_join,
    163: cohort,
    164: benchmark,
    165: observation_status,
    167: phases,
    168: chartspec,
    169: machine_dates,
    170: label_only,
    171: method_diff,
    172: glossary,
    173: lineage,
    174: gaps,
    175: as_of,
    176: guard_units,
    177: vintage_diff,
    178: bootstrap,
    179: private_folder,
    180: quarter_edge,
    181: vintage_diff,
    182: fact_cards,
    183: local_close,
    184: bootstrap,
    185: toy_weights,
    186: return_basis,
    187: launch_inventory,
    188: lint_label,
    189: readable_table,
    190: manifest_diff,
    191: bls_preview,
    192: provider_vintage,
    193: census_dates,
    194: sdmx,
    195: provider_vintage,
    196: arrow_exchange,
    197: chartspec,
    198: sdmx,
    199: quarto_note,
    200: pandera_guard,
}
PROVIDERS = {192: "ALFRED", 194: "OECD", 195: "BEA", 198: "ECB"}
# The general fixture/HTML runner does not publish snapshots, select folders, or inspect archives.
# These are opt-in local path operations with purpose-specific entry points.
LOCAL_ONLY = {179}


def run(item, data):
    if item in LOCAL_ONLY or item not in TOOLS:
        raise ValueError("use a purpose-specific local command")
    fields = {**data}
    if item in PROVIDERS:
        fields["provider"] = PROVIDERS[item]
    return TOOLS[item](**fields)


def visual_preview(item, result):
    if item in {168, 197}:
        rows = sorted(result["data"]["values"], key=lambda row: row["date"])
        days = [isoday(r["date"]).toordinal() for r in rows]
        values = [number(r["value"]) for r in rows]
        lo, hi = min(values), max(values)

        # Normalize first to keep even unusually large finite values renderable.
        scale = max(abs(lo), abs(hi), 1)
        norm_range = hi / scale - lo / scale
        pts = []
        for day, value in zip(days, values):
            x = 25 + (day - days[0]) / max(days[-1] - days[0], 1) * 490
            y = 125 - ((value / scale - lo / scale) / norm_range * 95 if norm_range else 47.5)
            pts.append((x, y))
        coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        dots = "".join(f"<circle cx='{x:.2f}' cy='{y:.2f}' r='3' fill='#155300'/>" for x, y in pts)
        return (
            "<figure><figcaption>"
            + html.escape("; ".join(result["title"]["subtitle"]))
            + "</figcaption><svg viewBox='0 0 540 150' role='img' aria-label='Fictional research series. Values in table below.'>"
            + f"<polyline points='{coordinates}' fill='none' stroke='#155300' stroke-width='3'/>"
            + dots
            + "</svg>"
            + readable_table(
                ["Evaluation date", result["encoding"]["y"]["title"]], [(r["date"], r["value"]) for r in rows]
            )
            + "</figure>"
        )
    if item in {178, 184}:
        lo, hi = result["interval"]
        return (
            f"<figure><figcaption>Illustrative interval: {lo:.5g} to {hi:.5g}. "
            "Equal-width graphic denotes its endpoints only.</figcaption>"
            "<svg viewBox='0 0 540 42' role='img' aria-label='Illustrative lower-to-upper interval'>"
            "<path d='M45 8v26 M45 21h450 M495 8v26' stroke='#155300' stroke-width='4'/></svg></figure>"
        )
    return ""


def preview(jobs):
    cards = []
    style = "body{font:1rem system-ui;max-width:78ch;margin:2rem auto;padding:0 1rem}.table-scroll{overflow:auto}th,td{overflow-wrap:anywhere;vertical-align:top;padding:.3rem}svg{display:block;width:100%;max-width:38rem}pre{overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}"
    for raw_id, data in sorted(jobs.items(), key=lambda x: int(x[0])):
        item = int(raw_id)
        if item in LOCAL_ONLY or item not in TOOLS:
            continue
        try:
            result = run(item, data)
        except ImportError:
            content = "<p>Optional dependency unavailable. No adapter result claimed.</p>"
        else:
            content = (
                result
                if item == 189
                else visual_preview(item, result)
                + "<pre>"
                + html.escape(json.dumps(result, indent=2))
                + "</pre>"
            )
        cards.append(f"<section><h2>Item {item}</h2>{content}</section>")
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        "<title>TSP Research Lab</title><style>"
        + style
        + "</style><h1>TSP Research Lab</h1><p>"
        + DISCLAIMER
        + "</p>"
        + "".join(cards)
        + "</html>"
    )


def ensemble_disagreement_banner(momentum_fund: str, macro_fund: str, vol_fund: str) -> dict:
    """Surface model-dispersion when momentum, macro, and volatility sleeves disagree on C/S/I vs G/F."""
    from tsppredictor.dec26_pack import ensemble_disagreement

    return ensemble_disagreement(momentum_fund, macro_fund, vol_fund)


def entry(argv=None):
    try:
        from tsppredictor.provenance import require_snapshot_manifest

        require_snapshot_manifest()
    except FileNotFoundError:
        pass
    except ValueError as exc:
        raise SystemExit(f"Snapshot hash check failed: {exc}") from exc
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("run")
    p.add_argument("item", type=int)
    p.add_argument("fixture", type=Path)
    p = sub.add_parser("preview")
    p.add_argument("fixture", type=Path)
    p = sub.add_parser("audit-zip")
    p.add_argument("archive", type=Path)
    p.add_argument("declarations", type=Path)
    p = sub.add_parser("snapshot")
    p.add_argument("root", type=Path)
    p.add_argument("--publish-fixture", type=Path)
    p = sub.add_parser("confirm-notes-location")
    p.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "run":
            fields, sha = load(args.fixture)
            if str(args.item) in fields:
                fields = fields[str(args.item)]
            out = {
                "item": args.item,
                "fixture_sha256": sha,
                "disclosure": DISCLAIMER,
                "result": run(args.item, fields),
            }
        elif args.action == "preview":
            print(preview(load(args.fixture)[0]))
            return 0
        elif args.action == "audit-zip":
            out = zip_input_audit(args.archive, load(args.declarations)[0])
        elif args.action == "snapshot":
            out = pin_snapshot(args.root, load(args.publish_fixture)[0] if args.publish_fixture else None)
        else:
            out = private_folder(args.folder)
        print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
        return 1 if isinstance(out, dict) and out.get("ok") is False else 0
    except (ImportError, ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as exc:
        if isinstance(exc, ImportError):
            parser.exit(2, "Optional adapter dependency missing; not executed.\n")
        parser.exit(2, f"Research lab input rejected: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(entry())

def cutoff_countdown_banner(now: datetime | None = None) -> dict:
    """Surface the exact ET business-hour countdown to the noon TSP IFT cutoff in daily_lab."""
    from tsppredictor.dec28_pack import ift_cutoff_countdown_banner

    return ift_cutoff_countdown_banner(now=now)
