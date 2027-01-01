"""Obsidian vault and Evidence.dev exports.

* Obsidian: one Markdown note per journal entry, with YAML front matter.
* Evidence.dev: a minimal project (sources + pages) over the backtest tables
  written as CSV, so report pages can be written as SQL plus Markdown.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from tsppredictor import NOT_ADVICE


def export_obsidian(entries: list[dict], vault: Path, folder: str = "TSP Journal") -> dict:
    target = Path(vault) / folder
    target.mkdir(parents=True, exist_ok=True)
    written = 0
    for entry in entries:
        # Journal IDs remain stable when a reason, date, or fund is edited.
        # Hash the full ID so file names do not expose imported IDs or contain paths.
        identity = hashlib.sha256(str(entry["id"]).encode("utf-8")).hexdigest()
        name = f"TSP entry {identity}"
        tags = ["tsp-journal", *[str(t) for t in entry.get("tags", [])]]
        body = [
            "---",
            f"id: {entry['id']}",
            f"date: {entry['date']}",
            f"fund: {entry['fund']}",
            f"confidence: {entry['confidence']}",
            "tags: [" + ", ".join(tags) + "]",
            "---",
            "",
            f"# {entry['date']} - {entry['fund']} Fund",
            "",
            entry.get("reason", "") or "_No reason recorded._",
            "",
        ]
        outcome = entry.get("outcome") or {}
        if outcome:
            body += ["## Outcome", ""] + [f"- {k}: {v}" for k, v in outcome.items()] + [""]
        body += [f"> {NOT_ADVICE}", ""]
        (target / f"{name}.md").write_text("\n".join(body), encoding="utf-8")
        written += 1
    return {"vault": str(vault), "folder": folder, "notes": written}


def export_evidence_project(scoreboard_rows: list[dict], output: Path) -> dict:
    """Write an Evidence.dev project skeleton over the scoreboard table."""
    output = Path(output)
    source_dir = output / "sources" / "tsp"
    pages = output / "pages"
    source_dir.mkdir(parents=True, exist_ok=True)
    pages.mkdir(parents=True, exist_ok=True)
    fields = ["id", "name", "cadence", "horizon", "lag", "cagr", "max_drawdown", "sharpe", "excess_cagr_vs_bh_c"]
    with (source_dir / "scoreboard.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in scoreboard_rows:
            metrics = row.get("metrics") or {}
            writer.writerow({
                "id": row.get("id"), "name": row.get("name"), "cadence": row.get("cadence"),
                "horizon": row.get("horizon"), "lag": row.get("lag"), "cagr": metrics.get("cagr"),
                "max_drawdown": metrics.get("max_drawdown"), "sharpe": metrics.get("sharpe"),
                "excess_cagr_vs_bh_c": ((row.get("versus") or {}).get("bh_c") or {}).get("excess_cagr"),
            })
    (source_dir / "connection.yaml").write_text("name: tsp\ntype: csv\noptions: {}\n", encoding="utf-8")
    (pages / "index.md").write_text(
        "---\ntitle: TSP Predictor backtests\n---\n\n"
        f"> {NOT_ADVICE}\n\n"
        "```sql scoreboard\nselect * from tsp.scoreboard order by cadence, horizon, lag, cagr desc\n```\n\n"
        "<DataTable data={scoreboard}/>\n\n"
        "```sql lag_cost\nselect a.name, a.cadence, a.horizon, a.cagr - b.cagr as cagr_lost_lag2\n"
        "from tsp.scoreboard a join tsp.scoreboard b on a.id = b.id and a.cadence = b.cadence\n"
        " and a.horizon = b.horizon and a.lag = 1 and b.lag = 2\n```\n\n"
        "<BarChart data={lag_cost} x=name y=cagr_lost_lag2/>\n",
        encoding="utf-8",
    )
    (output / "package.json").write_text(json.dumps({
        "name": "tsp-predictor-evidence", "private": True,
        "scripts": {"dev": "evidence dev", "build": "evidence build", "sources": "evidence sources"},
        "dependencies": {"@evidence-dev/evidence": "latest", "@evidence-dev/csv": "latest"},
    }, indent=2), encoding="utf-8")
    return {"project": str(output), "rows": len(scoreboard_rows)}

def export_parquet_archive(
    frames: dict[str, object],
    out_dir: Path,
    version: str | None = None,
) -> dict:
    """Write versioned Parquet snapshots (with CSV+manifest fallback if pyarrow/fastparquet is absent)."""
    from datetime import UTC, datetime

    import pandas as pd

    ver = version or datetime.now(UTC).strftime("v%Y%m%dT%H%M%SZ")

    def archive_name(name: object) -> str:
        return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(name))

    # Validate before creating or writing anything. macOS volumes are usually
    # case-insensitive and treat canonically equivalent Unicode names as equal.
    import unicodedata

    seen: dict[str, object] = {}
    for name in frames:
        safe = archive_name(name)
        key = unicodedata.normalize("NFC", safe).casefold()
        if key in seen:
            raise ValueError(
                f"Frames {seen[key]!r} and {name!r} map to the same archive filename {safe!r}; rename one of them."
            )
        seen[key] = name

    target = Path(out_dir) / ver
    target.mkdir(parents=True, exist_ok=True)
    engine = None
    for candidate in ("pyarrow", "fastparquet"):
        try:
            __import__(candidate)
            engine = candidate
            break
        except ImportError:
            continue
    artifacts = []
    for name, df in frames.items():
        safe = archive_name(name)
        frame = df if isinstance(df, pd.DataFrame) else pd.DataFrame(df)
        if engine:
            path = target / f"{safe}.parquet"
            frame.to_parquet(path, engine=engine, index=True)
            fmt = "parquet"
        else:
            path = target / f"{safe}.csv"
            frame.to_csv(path, index=True)
            fmt = "csv_fallback"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        artifacts.append({
            "name": safe,
            "format": fmt,
            "rows": int(len(frame)),
            "columns": list(frame.columns),
            "path": str(path),
            "sha256": sha,
        })
    manifest = {
        "version": ver,
        "parquet_engine": engine,
        "duckdb_ready": engine is not None,
        "artifacts": artifacts,
        "not_advice": NOT_ADVICE,
    }
    manifest_path = target / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path), "directory": str(target)}
