"""Offline Dec 1 qualification lab. No accounts, network, or trade execution."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from datetime import UTC, date, datetime
from pathlib import Path


def day(value):
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("expected canonical YYYY-MM-DD")
    return parsed


def instant(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("publication and cutoff timestamps require a timezone")
    return parsed.astimezone(UTC)


def temporal_snapshot(observations, cutoff):
    """Resolve revisions using both original publication and revision availability."""
    when = instant(cutoff)
    selected, first_by_key, seen = {}, {}, set()
    for row in observations:
        period = day(row["period"])
        initial = instant(row["published_at"])
        effective = instant(row["available_at"])
        if effective < initial or initial.date() < period:
            raise ValueError("availability precedes publication or observation")
        if type(row["value"]) not in (int, float) or not math.isfinite(row["value"]):
            raise ValueError("observation value must be finite")
        key = (row["series"], row["period"])
        if first_by_key.setdefault(key, initial) != initial:
            raise ValueError("a revision changed the original publication timestamp")
        if (key, effective) in seen:
            raise ValueError("ambiguous revisions at the same timestamp")
        seen.add((key, effective))
        if effective <= when and (key not in selected or effective > selected[key][0]):
            selected[key] = (effective, dict(row))
    return [selected[key][1] for key in sorted(selected)]


def revisions(observations, before, after):
    if instant(before) >= instant(after):
        raise ValueError("cutoffs must be increasing")
    old = {(r["series"], r["period"]): r for r in temporal_snapshot(observations, before)}
    new = {(r["series"], r["period"]): r for r in temporal_snapshot(observations, after)}
    return {"cutoff_before": before, "cutoff_after": after, "changes": [
        {"series": key[0], "period": key[1], "before": old[key]["value"] if key in old else None,
         "after": row["value"], "available_at": row["available_at"], "published_at": row["published_at"]}
        for key, row in new.items() if key not in old or old[key]["value"] != row["value"]
    ]}


def gap_timeline(start, end, sessions, observed):
    """Compare observations to a caller-supplied session calendar, not guessed business days."""
    first, last = day(start), day(end)
    if last < first or (last - first).days > 3660:
        raise ValueError("invalid date range or range exceeds ten years")
    expected, actual = {day(s) for s in sessions}, {day(s) for s in observed}
    output = []
    for ordinal in range(first.toordinal(), last.toordinal() + 1):
        current = date.fromordinal(ordinal)
        status = ("observed" if current in actual else "missing-source") if current in expected else (
            "unexpected-observation" if current in actual else "weekend" if current.weekday() >= 5 else "calendar-closed")
        output.append({"session": current.isoformat(), "status": status})
    return output


def evidence_status(path, expected):
    if not path:
        return {"status": "link-only", "verified": False}
    target = Path(path)
    if not target.is_file():
        return {"status": "missing", "verified": False}
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    verified = digest == expected
    return {"status": "verified" if verified else "digest-mismatch", "verified": verified, "sha256": digest}


def lint_import(rows):
    """Locate schema, unit, missing-value and date-order errors without imputing anything."""
    errors, previous = [], {}
    def flag(line, column, rule):
        errors.append({"line": line, "column": column, "rule": rule})
    for line, row in enumerate(rows, 2):
        try:
            when = day(row.get("period", ""))
        except (TypeError, ValueError):
            flag(line, "period", "canonical-date-required")
        else:
            series = row.get("series")
            if series in previous and when <= previous[series]:
                flag(line, "period", "strictly-increasing-within-series")
            previous[series] = when
        if row.get("unit") not in ("price", "percent", "basis-points", "index"):
            flag(line, "unit", "explicit-supported-unit-required")
        try:
            valid = math.isfinite(float(row.get("value", "")))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            flag(line, "value", "finite-explicit-value-required")
    return errors


def _csv_cells(source):
    reader = csv.reader(io.StringIO(source), strict=True)
    headers = next(reader, None)
    if not headers or len(headers) != len(set(headers)) or not {"series", "period"} <= set(headers):
        raise ValueError("CSV must have unique headers, including series and period")
    result = {}
    while True:
        line = reader.line_num + 1
        fields = next(reader, None)
        if fields is None:
            break
        if not fields:
            continue
        if len(fields) != len(headers):
            raise ValueError(f"malformed CSV row at line {line}")
        row = dict(zip(headers, fields, strict=True))
        if not row["series"]:
            raise ValueError(f"empty series at line {line}")
        day(row["period"])
        key = (row["series"], row["period"])
        if key in result:
            raise ValueError(f"duplicate observation at line {line}")
        result[key] = (line, row)
    return result


def revision_docket(before_csv, after_csv):
    before, after = _csv_cells(before_csv), _csv_cells(after_csv)
    out = []
    for series, period in sorted(before.keys() | after.keys()):
        old_line, old = before.get((series, period), (None, {}))
        new_line, new = after.get((series, period), (None, {}))
        for column in sorted((old.keys() | new.keys()) - {"series", "period"}):
            if old.get(column) != new.get(column):
                out.append({"series": series, "period": period, "column": column,
                            "before": old.get(column), "after": new.get(column),
                            "before_line": old_line, "after_line": new_line})
    return out


def compare_replays(left, right):
    """Do not compare scores with different evaluated samples or metric recipes."""
    fields = ("metric", "unit", "sample_sha256", "comparator_recipe")
    missing = [field for field in fields if not left.get(field) or not right.get(field)]
    differing = [field for field in fields if field not in missing and left[field] != right[field]]
    if missing or differing:
        return {"compatible": False, "missing": missing, "different": differing, "delta": None}
    digest = left["sample_sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid evaluation sample digest")
    a, b = left["score"], right["score"]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (a, b)):
        raise ValueError("replay scores must be finite")
    return {"compatible": True, "missing": [], "different": [], "delta": b - a}


def transfer_ledger(sessions, attempts):
    from tsppredictor.calendar import TSPCalendar
    from tsppredictor.rules.ift import TransferBook

    book = TransferBook(TSPCalendar([day(s) for s in sessions], project_years=0))
    prior = None
    for attempt in attempts:
        when = instant(attempt["requested_at"])
        if prior and when <= prior:
            raise ValueError("attempt times must be increasing")
        prior = when
        result = book.request(attempt.get("account", "civilian"), when, attempt["target"])
        book.log[-1]["reason_code"] = (
            "posted-g-only" if result.g_only_after_limit else "posted-unrestricted" if result.accepted
            else "unchanged" if result.reason == "no allocation change" else "monthly-limit")
    return {"mode": "educational-hypothetical", "attempts": book.log}


def timing_trace(sessions, assumed_signals):
    dates = [day(s) for s in sessions]
    if dates != sorted(set(dates)):
        raise ValueError("sessions must be unique and increasing")
    result = []
    for entry in assumed_signals:
        observed = day(entry["observed"])
        lag = entry["processing_sessions"]
        if type(lag) is not int or lag < 1 or observed not in dates:
            raise ValueError("positive session lag and observed session required")
        decision = dates.index(observed) + lag
        if decision + 1 >= len(dates):
            raise ValueError("calendar does not cover decision and earliest trade assumption")
        result.append({"observed": entry["observed"], "processing_sessions": lag,
                       "decision": dates[decision].isoformat(), "assumed_trade": dates[decision + 1].isoformat()})
    return result


def proxy_lineage(points, include_proxies=False):
    if type(include_proxies) is not bool:
        raise ValueError("proxy policy must be explicit boolean")
    result = []
    seen = set()
    for row in points:
        day(row["date"])
        if row["kind"] not in ("fund", "proxy") or not row["source"]:
            raise ValueError("source and explicit fund/proxy classification required")
        key = (row["date"], row["series"])
        if key in seen:
            raise ValueError("duplicate point")
        seen.add(key)
        result.append({**row, "included": include_proxies or row["kind"] == "fund"})
    return result


def drift_windows(training, evaluation, snapshot):
    from tsppredictor.daily_lab import temporal_label

    return temporal_label(training, evaluation, snapshot)


def drawdown_rows(sessions, values, threshold):
    import pandas as pd

    from tsppredictor.dec01_pack import drawdown_recovery_sessions

    dates = [day(s) for s in sessions]
    if len(values) != len(dates) or dates != sorted(set(dates)) or not dates:
        raise ValueError("prices require unique ordered sessions")
    if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("prices must be positive and finite")
    if type(threshold) not in (int, float) or not 0 < threshold < 1:
        raise ValueError("drawdown threshold must be between zero and one")
    return drawdown_recovery_sessions(pd.DataFrame({"fictional": values}, index=pd.to_datetime(dates)),
                                      "fictional", min_depth=threshold)


def compound_reference(intervals):
    from tsppredictor.daily_lab import return_basis

    return [dict(return_basis(row["return_ratio"], row["elapsed_periods"], row["periods_in_year"]),
                 label=row["label"]) for row in intervals]


def proxy_sensitivity(series):
    if len(series) < 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in series.values()):
        raise ValueError("at least two finite fictional inputs required")
    baseline = math.fsum(series.values()) / len(series)
    return {"label": "Equal-weight fictional arithmetic; not a forecast", "reference": baseline, "scenarios": [
        {"excluded": k, "estimate": math.fsum(v for j, v in series.items() if j != k) / (len(series) - 1)}
        for k in sorted(series)]}


def scoped_fixture_path(root, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("expected a relative file beneath the fixture folder")
    root = root.resolve()
    target = (root / value).resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError("evidence path leaves the fixture folder")
    return target


def environment_manifest(root, files):
    allowed = {".lock", ".csv", ".json", ".toml"}
    if not isinstance(files, list) or not 1 <= len(files) <= 100:
        raise ValueError("expected 1–100 declared files")
    rows = []
    for value in sorted(set(files)):
        target = scoped_fixture_path(root, value)
        if target.suffix not in allowed or not target.is_file():
            raise ValueError("manifest input is absent or unsupported")
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append({"path": value, "size_bytes": target.stat().st_size, "sha256": digest})
    return {"files": rows, "mode": "descriptors-only; file contents excluded"}


def tax_story(gross_cents, rates_bp):
    if type(gross_cents) is not int or gross_cents < 0:
        raise ValueError("nonnegative gross whole cents required")
    if len(rates_bp) != 2 or any(type(x) is not int or not 0 <= x <= 10_000 for x in rates_bp):
        raise ValueError("two illustrative rate inputs in basis points required")
    return {"label": "Fictional flat-rate arithmetic, not tax advice", "gross_cents": gross_cents, "examples": [
        {"assumed_basis_points": bp, "tax_cents": (gross_cents * bp + 5_000) // 10_000,
         "arithmetic_remainder_cents": gross_cents - (gross_cents * bp + 5_000) // 10_000}
        for bp in rates_bp]}


def run_item(item, fixture, *, root, output=None):
    operations = {162: transfer_ledger, 163: timing_trace, 164: proxy_lineage, 165: revisions,
                  166: unit_tile, 167: missing_import, 168: comparator_record,
                  169: drift_windows, 171: revisions, 172: drawdown_rows, 173: regime_definitions,
                  176: comparator_record, 177: gap_timeline, 180: crossover_quantiles, 183: archived_rules,
                  181: temporal_snapshot, 182: lint_import, 184: compound_reference,
                  185: revision_docket, 187: proxy_sensitivity, 189: tax_story, 190: compare_replays}
    if item in (199, 200):
        suffix, render = (".svg", chart_svg) if item == 199 else (".arrow", arrow_ipc)
        if output is None or output.suffix != suffix:
            raise ValueError(f"expected --output to a new {suffix} file")
        data, result = render(**fixture)
        with output.open("xb") as stream:
            stream.write(data)
        return {**result, "sha256": hashlib.sha256(data).hexdigest()}
    if output is not None:
        raise ValueError("--output is only supported for chart and Arrow items")
    if item == 198:
        return duckdb_snapshot(root, **fixture)
    if item == 170:
        if set(fixture) != {"path", "expected"}:
            raise ValueError("evidence status expects path and expected digest")
        path = None if fixture["path"] is None else scoped_fixture_path(root, fixture["path"])
        return evidence_status(path, fixture["expected"])
    if item == 188:
        if set(fixture) != {"files"}:
            raise ValueError("manifest expects a files list")
        return environment_manifest(root, fixture["files"])
    if item not in operations:
        raise ValueError("item is not implemented in the offline temporal lab")
    return operations[item](**fixture)


def unit_tile(value, source_unit, display_unit):
    from tsppredictor.daily_lab import number

    scale = {"ratio": 1, "percent": 100, "basis-points": 10_000}
    if source_unit not in scale or display_unit not in scale:
        raise ValueError("unknown units")
    amount = number(value) * scale[display_unit] / scale[source_unit]
    return {"axis_unit": display_unit, "table_unit": display_unit, "value": amount,
            "tooltip": f"{amount:.8g} {display_unit} (input: {value} {source_unit})"}


def missing_import(sessions, values):
    dates = [day(s) for s in sessions]
    if dates != sorted(set(dates)):
        raise ValueError("expected unique ordered sessions")
    if set(values) - set(sessions):
        raise ValueError("data contains a session outside the calendar")
    for value in values.values():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("only positive finite observed prices can be present")
    out = []
    for i, session in enumerate(sessions):
        value = values.get(session)
        previous = values.get(sessions[i - 1]) if i else None
        out.append({"session": session, "price": value, "status": "missing-source" if value is None else "observed",
                    "return_ratio": value / previous - 1 if value is not None and previous is not None else None})
    return out


def comparator_record(comparator_id, label, weights, rebalance, evaluated):
    from tsppredictor.daily_lab import identifier, toy_weights

    if not isinstance(label, str) or not label.strip():
        raise ValueError("comparator name required")
    if rebalance not in ("daily", "monthly", "none"):
        raise ValueError("unknown rebalancing rule")
    dates = [day(s) for s in evaluated]
    if not dates or dates != sorted(set(dates)):
        raise ValueError("evaluated dates must be unique and increasing")
    return {"comparator_recipe": {"id": identifier(comparator_id), "name": label,
                                  "weights": toy_weights(weights)["weights"], "rebalance": rebalance},
            "evaluation_range": [evaluated[0], evaluated[-1]], "sessions": len(evaluated)}


def regime_definitions(points, definitions):
    if len(definitions) != 2 or len({r["name"] for r in definitions}) != 2:
        raise ValueError("exactly two separate definitions required")
    result = []
    for date_text, value in sorted(points.items()):
        day(date_text)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("regime inputs must be finite")
        states = {}
        for definition in definitions:
            level = definition["threshold"]
            if type(level) not in (int, float) or not math.isfinite(level):
                raise ValueError("threshold must be finite")
            states[definition["name"]] = "at-or-above" if value >= level else "below"
        result.append({"session": date_text, "statuses": states})
    return {"definitions": definitions, "observations": result, "mode": "frozen educational hypotheses"}


def crossover_quantiles(windows):
    from statistics import median, quantiles

    out = []
    for label, data in sorted(windows.items()):
        if len(data) < 4 or any(type(d) is not int or d < 0 for d in data):
            raise ValueError("at least four nonnegative integer session lags required per reference window")
        low, _, high = quantiles(data, n=4, method="inclusive")
        out.append({"reference_window": label, "sample_count": len(data), "median": median(data),
                    "q25": low, "q75": high, "unit": "sessions"})
    return {"windows": out, "label": "Historical simulation, not a future-return probability"}


def archived_rules(as_of, rules):
    from urllib.parse import urlsplit

    cutoff = day(as_of)
    seen = set()
    for item in rules:
        source = urlsplit(item["citation"])
        if (source.scheme != "https" or source.hostname not in ("www.tsp.gov", "www.ecfr.gov")
                or source.username or source.password or source.port):
            raise ValueError("expected official public citation URL")
        if day(item["source_date"]) > cutoff or day(item["effective_date"]) > cutoff:
            raise ValueError("future citation or effective date")
        key = (item["rule"], item["effective_date"])
        if key in seen or not str(item["assumption"]).strip():
            raise ValueError("duplicate or empty rule")
        seen.add(key)
    return {"as_of": as_of, "rules": sorted(rules, key=lambda r: (r["rule"], r["effective_date"])),
            "label": "Supplied historical assumptions; current rules not verified"}


def duckdb_snapshot(root, path, alias):
    import duckdb
    import pandas as pd

    if not isinstance(alias, str) or not alias.isascii() or not alias.replace("_", "a").isalnum():
        raise ValueError("expected a simple local alias")
    target = scoped_fixture_path(root, path)
    if target.suffix != ".csv" or not target.is_file() or target.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("expected a bounded local CSV")
    cells = _csv_cells(target.read_text(encoding="utf-8"))
    observations = [{"series": key[0], "period": key[1], "value": float(row["value"])}
                    for key, (_, row) in cells.items()]
    if not observations or not all(math.isfinite(row["value"]) for row in observations):
        raise ValueError("expected finite observations")
    with duckdb.connect(":memory:", config={"enable_external_access": "false",
                                          "allow_unsigned_extensions": "false",
                                          "autoinstall_known_extensions": "false",
                                          "autoload_known_extensions": "false"}) as db:
        db.register("fixture_data", pd.DataFrame(observations))
        rows = db.execute("SELECT series, period, value FROM fixture_data ORDER BY series, period").fetchall()
    return {"alias": alias, "rows": [{"series": s, "period": p, "value": v} for s, p, v in rows]}


def chart_svg(sessions, prices):
    import matplotlib as mpl
    from matplotlib.figure import Figure

    if len(sessions) != len(prices) or not 2 <= len(sessions) <= 12:
        raise ValueError("expected 2–12 illustrative prices")
    dates = [day(d) for d in sessions]
    if dates != sorted(set(dates)) or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in prices):
        raise ValueError("expected ordered sessions and positive finite prices")
    values = [(p / prices[0] - 1) * 100 for p in prices]
    buffer = io.BytesIO()
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "tsppredictor.temporal-lab"}):
        fig = Figure(figsize=(9, 4))
        ax = fig.subplots()
        ax.plot(range(len(dates)), values)
        ax.set_xticks(range(len(dates)), labels=sessions, rotation=45, ha="right")
        ax.set_ylabel("Change from first sample (%)")
        ax.set_title("Illustrative frozen prices")
        fig.tight_layout()
        fig.savefig(buffer, format="svg", metadata={"Date": None})
    return buffer.getvalue(), {"unit": "percent", "denominator": prices[0], "sessions": sessions, "values": values}


def arrow_ipc(rows):
    import re
    from decimal import Decimal

    import pyarrow as pa
    import pyarrow.ipc as ipc

    schema = pa.schema([("date", pa.date32()), ("value", pa.decimal128(18, 8)), ("unit", pa.string())])
    values = []
    for row in rows:
        if not re.fullmatch(r"-?\d{1,10}(?:\.\d{1,8})?", row["value"]):
            raise ValueError("amount must be decimal text with at most eight fractional digits")
        if row["unit"] not in ("price", "percent", "basis-points", "index"):
            raise ValueError("unit required")
        values.append({"date": day(row["date"]), "value": Decimal(row["value"]), "unit": row["unit"]})
    table = pa.Table.from_pylist(values, schema=schema)
    stream = pa.BufferOutputStream()
    with ipc.new_file(stream, schema) as writer:
        writer.write_table(table)
    data = stream.getvalue()
    read = ipc.open_file(data).read_all()
    if not read.schema.equals(schema) or not read.equals(table):
        raise ValueError("Arrow IPC round-trip differs")
    return data.to_pybytes(), {"rows": read.num_rows, "types": {f.name: str(f.type) for f in read.schema}}
