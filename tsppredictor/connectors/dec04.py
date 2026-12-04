"""Dec 4 connectors: ten context sources and local tools. Every one is off unless called with enabled=True, keys come
from the environment only, and outside data is labelled. validate_csv() is the local Frictionless-style check and
changed_lines_untested() is the diff-cover-style gate; both run offline."""
from __future__ import annotations

import csv
import re
from collections.abc import Callable, Mapping
from pathlib import Path

SPECS: dict[str, dict] = {
    "fed_h15": {"name": "Federal Reserve H.15 Data Download", "url": "https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H15", "mode": "read", "label": "G Fund context"},
    "umich_sentiment": {"name": "University of Michigan Surveys of Consumers", "url": "https://www.sca.isr.umich.edu/tables.html", "mode": "read", "label": "outside evidence"},
    "aaii_sentiment": {"name": "AAII Sentiment Survey", "url": "https://www.aaii.com/sentimentsurvey", "mode": "read", "label": "outside evidence"},
    "msci_factsheets": {"name": "MSCI index factsheets", "url": "https://www.msci.com/indexes", "mode": "read", "label": "I Fund benchmark context"},
    "pandas_datareader_ff": {"name": "pandas-datareader Fama-French", "mode": "local", "package": "pandas_datareader", "label": "local only (license)"},
    "ecb_data_portal": {"name": "ECB Data Portal API", "url": "https://data-api.ecb.europa.eu/service/data/", "mode": "read", "label": "I Fund context"},
    "imf_sdmx": {"name": "IMF SDMX API", "url": "https://api.imf.org/external/sdmx/3.0/", "mode": "read", "label": "outside evidence"},
    "bis_data": {"name": "BIS Data Portal", "url": "https://stats.bis.org/api/v2/", "mode": "read", "label": "outside evidence"},
    "frictionless": {"name": "Frictionless-style CSV validator", "mode": "local", "label": "local check"},
    "diff_cover": {"name": "diff-cover style changed-line test gate", "mode": "local", "label": "local check"},
}


def call(cid: str, *, enabled: bool = False, fetch: Callable | None = None, params: Mapping | None = None) -> dict:
    spec = SPECS.get(cid)
    if spec is None:
        raise ValueError(f"unknown connector {cid}")
    if not enabled:
        return {"connector": cid, "ran": False, "reason": "off unless enabled"}
    params = dict(params or {})
    if any(k.lower() in ("api_key", "apikey", "key", "token") for k in params):
        raise ValueError("keys come from the environment only")
    if spec["mode"] == "local":
        if cid == "frictionless":
            return {"connector": cid, "ran": True, "label": spec["label"], "data": validate_csv(Path(params["path"]), params.get("schema"))}
        if cid == "diff_cover":
            return {"connector": cid, "ran": True, "label": spec["label"], "data": changed_lines_untested(params["changed"], params["covered"])}
        if cid == "pandas_datareader_ff":
            if fetch is None:
                raise ValueError("pass a fetch that calls pandas_datareader locally; nothing is committed")
    if fetch is None:
        raise ValueError(f"{cid} needs a fetch function (none is built in)")
    return {"connector": cid, "ran": True, "label": spec.get("label", "context only"), "data": fetch({"url": spec.get("url"), "params": params})}


def infer_schema(path: Path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        first = next(r, [])
    def kind(v: str) -> str:
        if re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", v):
            return "date"
        try:
            float(v)
            return "number"
        except ValueError:
            return "string"
    return {"fields": [{"name": h, "type": kind(v) if v else "any"} for h, v in zip(head, first + [""] * len(head))]}


def validate_csv(path: Path, schema: Mapping | None = None, max_errors: int = 20) -> dict:
    """Header must match the schema; numbers parse (blank or '.' allowed as missing); dates are ISO; keys ascending."""
    schema = schema or infer_schema(path)
    names = [f["name"] for f in schema["fields"]]
    types = {f["name"]: f["type"] for f in schema["fields"]}
    errors, rows, last_key = [], 0, None
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if r.fieldnames != names:
            return {"valid": False, "rows": 0, "errors": [f"header {r.fieldnames} != {names}"]}
        for i, row in enumerate(r, start=2):
            rows += 1
            for n in names:
                v = (row.get(n) or "").strip()
                if v in ("", ".", "NA", "N/A"):
                    continue
                if types[n] == "number":
                    try:
                        float(v)
                    except ValueError:
                        errors.append(f"line {i} {n}: {v!r} is not a number")
                elif types[n] == "date" and not re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", v):
                    errors.append(f"line {i} {n}: {v!r} is not an ISO date")
            k = row[names[0]]
            if types[names[0]] == "date" and last_key is not None and k <= last_key:
                errors.append(f"line {i}: key {k} is not after {last_key}")
            last_key = k
            if len(errors) >= max_errors:
                break
    return {"valid": not errors, "rows": rows, "errors": errors}


def changed_lines_untested(changed: Mapping[str, list[int]], covered: Mapping[str, list[int]]) -> dict:
    """Changed lines with no coverage, per file (feed it `git diff -U0` lines and coverage.py executed lines)."""
    miss = {f: sorted(set(ls) - set(covered.get(f, []))) for f, ls in changed.items()}
    miss = {f: ls for f, ls in miss.items() if ls}
    total = sum(len(v) for v in changed.values())
    return {"changed": total, "untested": sum(len(v) for v in miss.values()), "files": miss, "pass": not miss}
