"""Command line: update, build, serve, check, journal."""

from __future__ import annotations

import functools
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import typer

from tsppredictor import NOT_ADVICE, __version__
from tsppredictor.journal import (
    JournalError,
    append_entry,
    export_journal,
    import_interchange,
    new_entry,
    preview_import,
    read_journal,
)
from tsppredictor.paths import dist_dir, user_dir

app = typer.Typer(add_completion=False, no_args_is_help=True)
journal_app = typer.Typer(add_completion=False, no_args_is_help=True)
app.add_typer(journal_app, name="journal")
ift_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Personal IFT diary (never submits anything).")
app.add_typer(ift_app, name="ift")
export_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Local exports (Obsidian, Evidence.dev, LocalSend).")
app.add_typer(export_app, name="export")
profile_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Price-profile baseline, history and alarms.")
app.add_typer(profile_app, name="profile")
lab_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Lab add-ons (local files only).")
app.add_typer(lab_app, name="lab")

BIND_HOST = "127.0.0.1"


class DashboardHandler(SimpleHTTPRequestHandler):
    """Static dist/ plus one local action: acknowledge the price-profile flags.

    The POST needs the ``X-TSP-Local: 1`` header. A page on another site cannot
    send a custom header to this server without a CORS preflight, which this
    handler never approves, so only the dashboard itself can press the button.
    """

    ROUTES = ("/api/profile/acknowledge", "/api/profile/accept-one", "/api/profile/keep")
    MAX_BODY = 8192

    def _json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > self.MAX_BODY:
            return {}
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def do_POST(self):  # noqa: N802 - http.server naming
        route = self.path.split("?")[0]
        if route not in self.ROUTES:
            self.send_error(404)
            return
        if self.headers.get("X-TSP-Local") != "1":
            self.send_error(403, "missing X-TSP-Local header")
            return
        from tsppredictor.connectors import profiling

        payload = self._json_body()
        reason = str(payload.get("reason") or "")[:500]
        if route == "/api/profile/acknowledge":
            result = profiling.acknowledge_flags(reason=reason) if reason else profiling.acknowledge_flags()
        else:
            fund, flag = str(payload.get("fund") or ""), str(payload.get("flag") or "")
            if not fund or not flag or not reason:
                self.send_error(400, "fund, flag and reason are required")
                return
            if route == "/api/profile/accept-one":
                result = profiling.accept_one_flag(None, fund, flag, reason)
            else:
                result = profiling.keep_flag(None, fund, flag, reason)
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def make_server(port: int) -> ThreadingHTTPServer:
    """HTTP server bound to the loopback interface only."""
    handler = functools.partial(DashboardHandler, directory=str(dist_dir()))
    return ThreadingHTTPServer((BIND_HOST, port), handler)


@app.callback()
def main() -> None:
    """Educational TSP decision support. Not financial advice."""
    from tsppredictor.provenance import require_snapshot_manifest

    try:
        require_snapshot_manifest()
    except FileNotFoundError:
        return


@app.command("research-lab")
def research_lab(
    fixture: Path = typer.Argument(..., exists=True, readable=True, dir_okay=False),
    item: int = typer.Option(0, "--item", help="Run a specific offline item. Omit to render lab HTML."),
) -> None:
    """Open a reviewed offline research fixture. Never loads accounts or writes live data."""
    from tsppredictor.daily_lab import entry

    args = ["run", str(item), str(fixture)] if item else ["preview", str(fixture)]
    try:
        code = entry(args)
    except SystemExit as exc:
        raise typer.Exit(code=exc.code) from exc
    if code:
        raise typer.Exit(code=code)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def update(
    force: bool = typer.Option(False, "--force", help="Refresh even if a refresh already succeeded today."),
    extras: bool = typer.Option(False, "--extras", help="Also fetch Tier B/C files into data/cache/."),
    news: bool = typer.Option(False, "--news", help="With --extras, also fetch the optional GDELT tone file."),
    release_calendar: bool = typer.Option(
        False, "--release-calendar", help="Refresh display-only CPI/jobs dates from the official BLS schedule ICS."
    ),
    ics_file: Path = typer.Option(None, "--ics-file", help="Import a downloaded BLS schedule ICS offline (calendar only)."),
    h15: bool = typer.Option(False, "--h15", help="Pull Treasury yields from the Fed H.15 Data Download Program."),
    alfred: bool = typer.Option(False, "--alfred", help="Pull ALFRED first-print CPI/unemployment (needs FRED_API_KEY)."),
    skip_tsp: bool = typer.Option(False, "--skip-tsp", help="Only run the connector pulls requested above."),
    dry_run: bool = typer.Option(False, "--dry-run", help="List what would be fetched, then stop without fetching."),
) -> None:
    """Refresh TSP.gov files. Optional extras stay in the gitignored cache."""
    if dry_run:
        from tsppredictor.dec08_pack import update_plan

        plan = update_plan(extras=extras, news=news, h15=h15, alfred=alfred, release_calendar=release_calendar or bool(ics_file),
                           skip_tsp=skip_tsp or bool(ics_file), force=force)
        typer.echo(json.dumps({"dry_run": True, "fetched": 0, "plan": plan}, indent=2))
        return
    from tsppredictor.data.ingest_macro import fetch_optional
    from tsppredictor.data.ingest_tsp import update_tsp

    if ics_file and (extras or news or h15 or alfred or force):
        raise typer.BadParameter("--ics-file is offline and cannot be combined with other refresh options")
    if not skip_tsp and not ics_file:
        result = update_tsp(force=force)
        typer.echo(json.dumps(result, indent=2))
    if extras:
        fetched = fetch_optional(include_news=news)
        typer.echo(json.dumps(fetched, indent=2))
    if release_calendar or ics_file:
        from tsppredictor.data import release_calendar as rc

        try:
            if ics_file:
                with ics_file.open("rb") as handle:
                    payload = handle.read(rc.MAX_ICS_BYTES + 1)
                if len(payload) > rc.MAX_ICS_BYTES:
                    raise ValueError("Calendar exceeds the supported size")
                text = payload.decode("utf-8")
            else:
                text = rc.fetch_ics()
            typer.echo(json.dumps(rc.cache_schedule(text, source="local-ics" if ics_file else rc.ICS_URL), indent=2))
        except Exception as exc:
            typer.echo(f"Release schedule not updated ({exc}); previous schedule retained; the schedule refresh does not write the model snapshot.", err=True)
            raise typer.Exit(code=1) from exc
    if h15:
        from tsppredictor.connectors import h15 as h15_connector

        try:
            typer.echo(json.dumps(h15_connector.fetch(), indent=2))
        except Exception as exc:
            typer.echo(f"H.15 pull failed ({exc}); the bundled H.15 snapshot stays in use.")
    if alfred:
        from tsppredictor.connectors import alfred as alfred_connector

        if not alfred_connector.enabled():
            typer.echo("ALFRED connector is off: set FRED_API_KEY to enable it.")
        else:
            for series in alfred_connector.SERIES:
                try:
                    frame = alfred_connector.fetch_first_print(series)
                    typer.echo(f"{series}: {len(frame)} first-print rows cached")
                except Exception as exc:
                    typer.echo(f"{series}: ALFRED pull failed ({exc})")


@app.command("reflection-news")
def refresh_reflection_news() -> None:
    """Refresh only official Federal Reserve and BLS headlines, without sending user data."""
    from tsppredictor.data.reflection_news import refresh_news

    outcome = refresh_news()
    typer.echo(json.dumps(outcome, indent=2))
    typer.echo("Rebuild the offline dashboard with tsp build. No forecasts or account data were changed.")
    if not any(row["status"] == "updated" for row in outcome.values()):
        raise typer.Exit(code=1)


@app.command()
def build(
    diff: bool = typer.Option(False, "--diff", help="Dry-run diff preview vs previous saved report before exporting."),
) -> None:
    """Run the walk-forward models and write dist/ (or preview diff with --diff)."""
    import os
    import tempfile

    from tsppredictor.build import run_build
    from tsppredictor.dec28_pack import dry_run_allocation_diff, ift_cutoff_countdown_banner

    prev_path = dist_dir() / "data" / "today.json"
    previous = json.loads(prev_path.read_text(encoding='utf-8')) if prev_path.exists() else None
    if diff:
        with tempfile.TemporaryDirectory(prefix='tsp-diff-') as tmp:
            prev_env = os.environ.get("TSP_DIST_DIR")
            os.environ["TSP_DIST_DIR"] = tmp
            try:
                result = run_build()
            finally:
                if prev_env is None:
                    os.environ.pop("TSP_DIST_DIR", None)
                else:
                    os.environ["TSP_DIST_DIR"] = prev_env
        preview = dry_run_allocation_diff(result["today"], previous)
        typer.echo(preview["preview_text"])
        typer.echo(ift_cutoff_countdown_banner()["banner"])
        typer.echo(NOT_ADVICE)
        return
    result = run_build()
    today = result["today"]
    typer.echo(f"data_as_of {result['meta']['data_as_of']} signal {today['fund']} stance {today['stance']}")
    typer.echo(ift_cutoff_countdown_banner()["banner"])
    typer.echo(NOT_ADVICE)


@app.command()
def serve(port: int = typer.Option(8765, help="Loopback port.")) -> None:
    """Serve dist/ on 127.0.0.1 only."""
    from tsppredictor.paths import snapshot_dir
    from tsppredictor.provenance import write_provenance_badge

    if (dist_dir() / "data" / "build-manifest.json").exists():
        badge = write_provenance_badge(dist_dir(), snapshot_dir())
        typer.echo("Build verified." if badge["verified"] else f"Build NOT verified: {badge['problems'][:3]}")
    httpd = make_server(port)
    typer.echo(f"Serving dist on {BIND_HOST} port {port}. Local only. Ctrl-C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


@app.command()
def check(
    max_age_days: int = typer.Option(7, "--max-age-days", help="Refuse to report a signal when prices are older than this (Eastern days)."),
) -> None:
    """Compare today's signal with the last check and write dist/data/alert.json. Stale data gives no signal."""
    today_path = dist_dir() / "data" / "today.json"
    if not today_path.exists():
        typer.echo("No dist/data/today.json. Run tsp build first.")
        raise typer.Exit(code=1)
    today = json.loads(today_path.read_text())
    from tsppredictor.dec09_pack import StaleSnapshotError, snapshot_age_gate

    try:
        snapshot_age_gate(today.get("data_as_of") or "1900-01-01", max_days=max_age_days)
    except StaleSnapshotError as exc:
        alert_path = dist_dir() / "data" / "alert.json"
        alert_path.parent.mkdir(parents=True, exist_ok=True)
        alert_path.write_text(json.dumps({"schema_version": 1, "data_as_of": today.get("data_as_of"), "flipped": False,
                                          "stale": True, "message": str(exc), "fund": None}, indent=2))
        typer.echo(str(exc))
        return
    last_path = user_dir() / "last_signal.json"
    previous = json.loads(last_path.read_text()) if last_path.exists() else None
    flipped = previous is not None and previous.get("fund") != today.get("fund")
    if previous is None:
        message = f"First check. Signal is {today.get('fund')} ({today.get('stance')}) as of {today.get('signal_date')}."
    elif flipped:
        message = (
            f"Signal changed from {previous.get('fund')} to {today.get('fund')} "
            f"({today.get('stance')}) as of {today.get('signal_date')}."
        )
    else:
        message = f"Signal is still {today.get('fund')} ({today.get('stance')}) as of {today.get('signal_date')}."
    alert = {
        "schema_version": 1,
        "data_as_of": today.get("data_as_of"),
        "flipped": flipped,
        "message": message,
        "fund": today.get("fund"),
        "previous_fund": None if previous is None else previous.get("fund"),
    }
    alert_path = dist_dir() / "data" / "alert.json"
    alert_path.parent.mkdir(parents=True, exist_ok=True)
    alert_path.write_text(json.dumps(alert, indent=2))
    last_path.write_text(json.dumps({"fund": today.get("fund"), "signal_date": today.get("signal_date")}, indent=2))
    typer.echo(message)
    from tsppredictor.data.release_calendar import upcoming_display

    rows, _schedule = upcoming_display(days=7)
    for item in rows:
        label = "CPI" if item.series == "bls_cpi" else "Jobs report"
        typer.echo(f"Release day: {label} for {item.reference_month} on {item.release_date.isoformat()} (display only; {item.source}).")


@app.command()
def verify(
    dist: Path = typer.Option(None, "--dist", help="Built folder to verify (default dist/)."),
) -> None:
    """Recheck every SHA-256 in dist/data/build-manifest.json."""
    from tsppredictor.paths import snapshot_dir
    from tsppredictor.provenance import verify_build_manifest

    result = verify_build_manifest(dist or dist_dir(), snapshot_dir())
    typer.echo(json.dumps(result, indent=2))
    if not result["ok"]:
        raise typer.Exit(code=1)


@app.command()
def reproduce(
    reference: Path = typer.Option(None, "--reference", help="Old dist/ to reproduce (default dist/)."),
    work_dir: Path = typer.Option(Path("data/cache/reproduce"), "--work-dir", help="Where the rebuild goes."),
) -> None:
    """Rebuild from the current snapshot and confirm the outputs match a reference build."""
    from tsppredictor.provenance import reproduce as run_reproduce

    reference = Path(reference or dist_dir()).resolve()
    work_dir = work_dir.resolve()
    if work_dir == reference:
        typer.echo("The work dir must differ from the reference build.")
        raise typer.Exit(code=2)
    try:
        result = run_reproduce(reference, work_dir)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Cannot reproduce build from {reference}: {exc}")
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2))
    if not result["reproduced"]:
        raise typer.Exit(code=1)


@app.command("vintage-replay")
def vintage_replay(
    delay: int = typer.Option(0, "--delay", help="0 for on-time execution, 1 for a missed-noon / +1 session stress."),
) -> None:
    """Vintage Replay Lab: compare monthly rules on revised vs first-print macro data."""
    from tsppredictor.vintage_replay import replay

    typer.echo(json.dumps(replay(delay_sessions=delay), indent=2))


@app.command("releases")
def releases(days: int = typer.Option(30, help="Days ahead to list.")) -> None:
    """Upcoming CPI/jobs releases, with an optional display-only schedule."""
    from tsppredictor.data.release_calendar import coverage, upcoming_display

    releases, schedule = upcoming_display(days=days)
    rows = [{"series": r.series, "month": r.reference_month, "date": r.release_date.isoformat(), "source": r.source}
            for r in releases]
    typer.echo(json.dumps({"upcoming": rows, "coverage": coverage(), "schedule": schedule}, indent=2))


@journal_app.command("add")
def journal_add(
    date: str = typer.Option(..., help="Decision date YYYY-MM-DD."),
    fund: str = typer.Option(..., help="Fund the user chose: G, F, C, S, or I."),
    reason: str = typer.Option("", help="Why the user made the choice."),
    confidence: float = typer.Option(0.0, help="User's own confidence from 0 to 1."),
    tags: str = typer.Option("", help="Comma-separated free tags, e.g. ift-limit,news."),
) -> None:
    """Append a decision to data/user/journal.jsonl. That directory is gitignored."""
    try:
        row = new_entry(decision_date=date, fund=fund, reason=reason, confidence=confidence,
                        tags=[t for t in tags.split(",") if t.strip()])
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    path = user_dir() / "journal.jsonl"
    append_entry(path, row)
    typer.echo(f"Appended to {path}")


@journal_app.command("export")
def journal_export(
    path: Path = typer.Option(..., "--path", help="Destination JSON interchange file."),
) -> None:
    """Export disk notes to the portable browser/CLI interchange format."""
    try:
        result = export_journal(user_dir() / "journal.jsonl", path)
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(result, indent=2))


@journal_app.command("preview")
def journal_preview(
    path: Path = typer.Option(..., "--path", help="Source JSON interchange file."),
) -> None:
    """Preview additions, duplicates, and conflicts without changing the disk journal."""
    try:
        result = preview_import(user_dir() / "journal.jsonl", path)
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(result, indent=2))


@journal_app.command("import")
def journal_import(
    path: Path = typer.Option(..., "--path", help="Source JSON interchange file."),
    on_conflict: str = typer.Option(
        "keep-local",
        "--on-conflict",
        help="keep-local imports only new notes; prefer-incoming replaces conflicting local notes "
        "(after a backup); error leaves the journal unchanged if conflicts exist.",
    ),
) -> None:
    """Append previewed notes and retain a timestamped local backup before changes."""
    try:
        result = import_interchange(user_dir() / "journal.jsonl", path, on_conflict=on_conflict)
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(result, indent=2))


def _prices():
    from tsppredictor.data.snapshot import core_prices, load_snapshot

    return core_prices(load_snapshot())


def _entries():
    from tsppredictor.journal import read_journal

    try:
        return read_journal(user_dir() / "journal.jsonl")
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@journal_app.command("diff")
def journal_diff_cmd(
    other: Path = typer.Option(..., "--path", help="Interchange file to compare with the disk journal."),
) -> None:
    """Entries only on disk, only in the file, and same-id conflicts."""
    from tsppredictor.journal import journal_diff, read_interchange

    try:
        typer.echo(json.dumps(journal_diff(_entries(), read_interchange(other)), indent=2))
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@journal_app.command("stats")
def journal_stats(path: Path = typer.Option(..., "--path", help="Interchange file.")) -> None:
    """Count, date range and funds in an interchange file."""
    from tsppredictor.journal import interchange_stats

    try:
        typer.echo(json.dumps(interchange_stats(path), indent=2))
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@journal_app.command("list")
def journal_list(tag: str = typer.Option("", help="Only entries with this tag.")) -> None:
    """List disk entries with their 21/63-session outcomes."""
    from tsppredictor.journal import filter_by_tag
    from tsppredictor.journal_insights import with_outcomes

    entries = _entries()
    if tag.strip():
        try:
            entries = filter_by_tag(entries, tag)
        except JournalError as exc:
            typer.echo(str(exc))
            raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(with_outcomes(entries, _prices()), indent=2))
    typer.echo(NOT_ADVICE)


@journal_app.command("review")
def journal_review(month: str = typer.Option(..., help="Month YYYY-MM.")) -> None:
    """Decision Journal Reviewer: a month's entries and how they turned out."""
    from tsppredictor.journal_insights import monthly_review

    typer.echo(monthly_review(_entries(), _prices(), month)["markdown"])


@journal_app.command("calibration")
def journal_calibration(
    html: Path = typer.Option(None, "--html", help="Also write the one-page Calibration Card here."),
) -> None:
    """Hit rate grouped by the confidence you gave."""
    from tsppredictor.journal_insights import calibration_card_html, confidence_calibration

    result = confidence_calibration(_entries(), _prices())
    typer.echo(json.dumps(result, indent=2))
    if html:
        html.parent.mkdir(parents=True, exist_ok=True)
        html.write_text(calibration_card_html(result), encoding="utf-8")
        typer.echo(f"Wrote {html}")


@journal_app.command("sync")
def journal_sync(
    folder: Path = typer.Option(..., "--folder", help="A folder you picked (USB, NAS, synced folder)."),
    on_conflict: str = typer.Option("keep-local", "--on-conflict"),
) -> None:
    """Journal File Sync: import the shared file from the folder, then export back to it."""
    from tsppredictor.journal import sync_folder

    try:
        typer.echo(json.dumps(sync_folder(user_dir() / "journal.jsonl", folder, on_conflict=on_conflict), indent=2))
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@ift_app.command("log")
def ift_log(
    date: str = typer.Option(..., help="Actual posting date YYYY-MM-DD (not request date)."),
    from_mix: str = typer.Option(..., "--from", help="Mix before, e.g. '100 C'."),
    to_mix: str = typer.Option(..., "--to", help="Mix after, e.g. '100 G'."),
    reason: str = typer.Option("", help="Why."),
    g_only: bool = typer.Option(False, "--g-only", help="User-confirmed move only into G. Still counts if one of the first two that month."),
) -> None:
    """Log one interfund transfer with your reason (diary only)."""
    from datetime import date as _date

    from tsppredictor.journal_insights import record_ift

    try:
        row = record_ift(user_dir(), when=_date.fromisoformat(date), from_mix=from_mix, to_mix=to_mix,
                         reason=reason, g_only=g_only)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(row, indent=2))


@ift_app.command("summary")
def ift_summary(month: str = typer.Option(..., help="Month YYYY-MM.")) -> None:
    """Transfers logged for a month and how many unrestricted ones remain."""
    from tsppredictor.journal_insights import ift_month_summary

    typer.echo(json.dumps(ift_month_summary(user_dir(), month), indent=2))


@export_app.command("obsidian")
def export_obsidian_cmd(vault: Path = typer.Option(..., "--vault", help="Your Obsidian vault folder.")) -> None:
    """Write journal entries as Markdown notes into a vault you choose."""
    from tsppredictor.connectors.exports import export_obsidian
    from tsppredictor.journal_insights import with_outcomes

    typer.echo(json.dumps(export_obsidian(with_outcomes(_entries(), _prices()), vault), indent=2))


@export_app.command("evidence")
def export_evidence_cmd(output: Path = typer.Option(..., "--output", help="Folder for the Evidence.dev project.")) -> None:
    """Write an Evidence.dev project over the built scoreboard."""
    from tsppredictor.connectors.exports import export_evidence_project

    path = dist_dir() / "data" / "scoreboard.json"
    if not path.exists():
        typer.echo("No dist/data/scoreboard.json. Run tsp build first.")
        raise typer.Exit(code=1)
    rows = json.loads(path.read_text())["rows"]
    typer.echo(json.dumps(export_evidence_project(rows, output), indent=2))


@export_app.command("localsend")
def export_localsend(
    host: str = typer.Option(..., "--host", help="Your other device's LAN address (private ranges only) or a saved device name."),
    port: int = typer.Option(None, "--port", help="Defaults to the saved device's port, else 53317."),
    https: bool = typer.Option(False, "--https", help="Use HTTPS (LocalSend's default encrypted mode)."),
) -> None:
    """Send the journal interchange file to your own device running LocalSend."""
    import tempfile

    from tsppredictor.connectors.localsend import send_file
    from tsppredictor.dec07_pack import resolve_localsend_device

    device = resolve_localsend_device(user_dir(), host)
    host, port = device["host"], port or device["port"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tsp-journal.json"
        try:
            from tsppredictor.dec15_pack import send_with_receipt

            export_journal(user_dir() / "journal.jsonl", path)
            sent = send_with_receipt(send_file, path, host, user_dir(), device=device.get("name"), port=port, https=https)
            typer.echo(json.dumps(sent, indent=2))
        except (JournalError, ValueError) as exc:
            typer.echo(str(exc))
            raise typer.Exit(code=1)


# --- Nov 27 2026 idea pack ------------------------------------------------

def _core_prices():
    from tsppredictor.data.snapshot import core_prices, load_snapshot

    return core_prices(load_snapshot())


@profile_app.command("acknowledge")
def profile_acknowledge(reason: str = typer.Option("", "--reason", help="Why the flags are understood (logged).")) -> None:
    """Make the latest saved profile the baseline so current flags clear on the next build."""
    from tsppredictor.connectors.profiling import acknowledge_flags

    typer.echo(json.dumps(acknowledge_flags(reason=reason), indent=2))


# --- Nov 29 2026 idea pack ------------------------------------------------

@profile_app.command("accept")
def profile_accept(fund: str = typer.Argument(...), flag: str = typer.Argument(...),
                   reason: str = typer.Option(..., "--reason")) -> None:
    """Accept one fund's flag; the other flags stay."""
    from tsppredictor.connectors.profiling import accept_one_flag

    result = accept_one_flag(None, fund, flag, reason)
    typer.echo(json.dumps(result, indent=2))
    if not result.get("accepted"):
        raise typer.Exit(code=1)


@profile_app.command("age")
def profile_age(stale_days: int = typer.Option(90)) -> None:
    """How old the price-profile baseline is, with a refresh hint when stale."""
    from tsppredictor.connectors.profiling import baseline_age

    typer.echo(json.dumps(baseline_age(data_as_of=_core_prices().index.max().strftime("%Y-%m-%d"), stale_days=stale_days), indent=2))


@profile_app.command("log")
def profile_log() -> None:
    """Every acknowledgment with time, scope, flags cleared and reason."""
    from tsppredictor.connectors.profiling import acknowledge_log

    for row in acknowledge_log():
        typer.echo(f"{row.get('at')}  {row.get('scope')}  {','.join(row.get('cleared', [])) or '-'}  {row.get('reason') or ''}")


@profile_app.command("thresholds")
def profile_thresholds(save: bool = typer.Option(False, "--save", help="Write profile_thresholds.json next to the baseline.")) -> None:
    """Suggested per-fund volatility-shift thresholds from each fund's own history."""
    from tsppredictor.connectors.profiling import fund_thresholds, save_thresholds
    from tsppredictor.paths import cache_dir

    suggested = fund_thresholds(_core_prices())
    typer.echo(json.dumps(suggested, indent=2))
    if save:
        typer.echo(str(save_thresholds(cache_dir() / "price_profile.json", {k: v["threshold"] for k, v in suggested.items()})))


@profile_app.command("diff")
def profile_diff_cmd() -> None:
    """Fund-by-fund differences between the last two saved profiles."""
    from tsppredictor.connectors.profiling import profile_diff, profile_history

    history = profile_history(2)
    if len(history) < 2:
        typer.echo("Need two saved profiles; run tsp build twice.")
        raise typer.Exit(code=1)
    typer.echo(json.dumps(profile_diff(history[0], history[1]), indent=2))


@lab_app.command("connectors")
def lab_connectors() -> None:
    """Which Nov 29 optional libraries are installed."""
    from tsppredictor.connectors.nov29 import status

    for name, ok in status().items():
        typer.echo(f"{name:14s} {'installed' if ok else 'not installed'}")


@lab_app.command("bootstrap-check")
def lab_bootstrap_check(fund: str = typer.Option("C"), n_boot: int = typer.Option(1000, "--n-boot")) -> None:
    """Compare fan_chart()'s moving-block bootstrap with a stationary bootstrap (arch when installed)."""
    from tsppredictor.connectors.nov29 import arch_check

    typer.echo(json.dumps(arch_check(_core_prices()[fund].pct_change().to_numpy(dtype=float), n_boot=n_boot), indent=2))


@lab_app.command("season-tests")
def lab_season_tests() -> None:
    """Nov–Apr versus May–Oct tests per fund (pingouin when installed, else scipy)."""
    from tsppredictor.connectors.nov29 import seasonality_tests

    for row in seasonality_tests(_core_prices())["rows"]:
        typer.echo(row["plain"])


@lab_app.command("book")
def lab_book(out: Path = typer.Option(Path("tsp-study-book"), "--out")) -> None:
    """Write a Jupyter Book source folder from the built studies (build it with jupyter-book)."""
    from tsppredictor.connectors.nov29 import jupyter_book

    typer.echo(json.dumps(jupyter_book(dist_dir(), out), indent=2))


@lab_app.command("strip")
def lab_strip(folder: Path = typer.Argument(Path("."))) -> None:
    """Strip outputs from every notebook under a folder (native nbstripout)."""
    from tsppredictor.connectors.nov29 import strip_folder

    for path in strip_folder(folder):
        typer.echo(f"stripped {path}")


@lab_app.command("fan")
def lab_fan(fund: str = typer.Option("C"), n_boot: int = typer.Option(2000, "--n-boot"), block: int = typer.Option(21),
            seed: int = typer.Option(0), stability: bool = typer.Option(False, help="Also show p10/p50/p90 range across 5 seeds."),
            blocks: bool = typer.Option(False, help="Also compare block lengths 5, 21 and 63.")) -> None:
    """Reproduce This Chart: rebuild a fan chart from seed, draws and block length."""
    from tsppredictor.studies import block_sensitivity, fan_chart, fan_chart_stability

    prices = _core_prices()
    rets = prices[fund].pct_change().to_numpy(dtype=float)
    out = {"fan": fan_chart(rets, prices.index, n_boot=n_boot, seed=seed, block=block)}
    if stability:
        out["stability"] = fan_chart_stability(rets, n_boot=n_boot, block=block)
    if blocks:
        out["blocks"] = block_sensitivity(rets, n_boot=n_boot, seed=seed)
    typer.echo(json.dumps(out, indent=2))


@profile_app.command("history")
def profile_history_cmd(n: int = typer.Option(12, help="How many saved profiles.")) -> None:
    """List saved price profiles with their flag counts."""
    from tsppredictor.connectors.profiling import profile_history

    for record in profile_history(n):
        typer.echo(f"{record.get('data_as_of')}  flags={len(record.get('flags', []))}  {record['_file']}")


@profile_app.command("restatement-check")
def restatement_check() -> None:
    """Restatement Alarm: exit 1 if older prices changed since the acknowledged baseline."""
    from tsppredictor.addons import restatement_alarm

    result = restatement_alarm(_core_prices())
    typer.echo(json.dumps(result, indent=2))
    if result.get("restated"):
        raise typer.Exit(code=1)


@profile_app.command("export")
def profile_export(out: Path = typer.Option(Path("tsp-profile-bundle.zip"), "--out")) -> None:
    """Profile Export Bundle: zip the baseline, saved profiles, whylogs file and flags."""
    from tsppredictor.addons import profile_export_bundle

    meta_path = dist_dir() / "data" / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    typer.echo(json.dumps(profile_export_bundle(out, meta=meta), indent=2))


@profile_app.command("hdf5")
def profile_hdf5(out: Path = typer.Option(Path("tsp-profiles.h5"), "--out")) -> None:
    """Write every saved profile into one HDF5 file (needs h5py)."""
    from tsppredictor.connectors.hdf5_profiles import write_profiles
    from tsppredictor.connectors.profiling import profile_history

    try:
        typer.echo(json.dumps(write_profiles(profile_history(), out), indent=2))
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@lab_app.command("snapshot-age")
def snapshot_age_cmd() -> None:
    """Snapshot Age Badge: projected TSP sessions since the last bundled price."""
    from tsppredictor.addons import snapshot_age

    prices = _core_prices()
    typer.echo(snapshot_age(prices.index.max().strftime("%Y-%m-%d"))["label"])


@lab_app.command("bench")
def bench_cmd(repeats: int = typer.Option(5)) -> None:
    """Polars Fast Path Bench: time the profile step on pandas and through Polars."""
    from tsppredictor.addons import polars_bench

    typer.echo(json.dumps(polars_bench(_core_prices(), repeats=repeats), indent=2))


@lab_app.command("note")
def note_cmd(month: str = typer.Option(..., help="Month YYYY-MM."),
             out: Path = typer.Option(None, "--out", help="PDF path (default dist/notes/<month>.pdf).")) -> None:
    """Monthly Learning Note: a one-page PDF of what the rules did that month."""
    from tsppredictor.addons import monthly_learning_note

    out = out or (dist_dir() / "notes" / f"learning-note-{month}.pdf")
    try:
        typer.echo(str(monthly_learning_note(month, dist_dir(), out)))
    except FileNotFoundError:
        typer.echo("Run tsp build first.")
        raise typer.Exit(code=1)


@lab_app.command("caveats")
def caveats_cmd() -> None:
    """Study Caveat Panel: every study note and sample count."""
    from tsppredictor.addons import study_caveats

    for row in study_caveats(dist_dir())["caveats"]:
        typer.echo(f"{row['where']}  n={row['n']}  {row['note']}")


@lab_app.command("scarcity")
def scarcity_cmd(q: float = typer.Option(0.05, help="Quantile, e.g. 0.05 or 0.10.")) -> None:
    """Recompute the transfer-limit upper bound at another quantile (reads dist/data/today.json)."""
    today = json.loads((dist_dir() / "data" / "today.json").read_text())
    typer.echo(json.dumps(today.get("scarcity"), indent=2))
    typer.echo(f"Re-running at q={q} needs a build: the raw targets are not saved in dist/. Use studies.scarcity_at() in code.")


@lab_app.command("flight")
def flight_cmd(host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8815),
               allow_lan: bool = typer.Option(False, "--allow-lan")) -> None:
    """Arrow Flight: serve the price frames read-only (needs pyarrow)."""
    from tsppredictor.connectors.flight import make_server as flight_server

    try:
        server, location = flight_server({"prices": _core_prices()}, host, port, allow_lan=allow_lan)
    except (RuntimeError, ValueError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(f"Arrow Flight serving 'prices' at {location}. Ctrl-C to stop.")
    server.serve()


@export_app.command("numbers")
def export_numbers_cmd(start: str = typer.Option(..., help="First month YYYY-MM."),
                       end: str = typer.Option(..., help="Last month YYYY-MM."),
                       out: Path = typer.Option(Path("tsp-history.csv"), "--out")) -> None:
    """Apple Numbers CSV of the History lab month range."""
    from tsppredictor.connectors.numbers_csv import export_numbers

    try:
        typer.echo(json.dumps(export_numbers(dist_dir(), out, start, end), indent=2))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@export_app.command("notebook")
def export_notebook_cmd(study: str = typer.Option(..., help="gpr_spikes, seasonality, stress or g_versus_f."),
                        out: Path = typer.Option(None, "--out")) -> None:
    """Jupyter notebook that reproduces one study from dist/ data."""
    from tsppredictor.connectors.notebook import write_notebook

    try:
        typer.echo(str(write_notebook(study, dist_dir(), out or Path(f"tsp-{study}.ipynb"))))
    except (KeyError, FileNotFoundError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@export_app.command("redash")
def export_redash_cmd(out: Path = typer.Option(Path("tsp-redash.sqlite"), "--out")) -> None:
    """SQLite copy of the journal and run log for a self-hosted Redash SQLite data source."""
    from tsppredictor.connectors.redash import export_sqlite
    from tsppredictor.paths import cache_dir

    typer.echo(json.dumps(export_sqlite(out, journal=user_dir() / "journal.jsonl", runs=cache_dir() / "runs.jsonl"), indent=2))


@export_app.command("vega")
def export_vega_cmd(out_dir: Path = typer.Option(Path("tsp-vega"), "--out-dir")) -> None:
    """Vega-Lite specs for the Profile Timeline and the GPR Spike Explorer."""
    from tsppredictor.connectors.vegalite import profile_timeline_spec, spike_explorer_spec

    data = dist_dir() / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, builder, source in (("profile-timeline", profile_timeline_spec, "profile-timeline.json"),
                                  ("gpr-spikes", spike_explorer_spec, "gpr-spike-explorer.json")):
        path = data / source
        if not path.exists():
            typer.echo(f"{path} missing; run tsp build first.")
            raise typer.Exit(code=1)
        (out_dir / f"{name}.vl.json").write_text(json.dumps(builder(json.loads(path.read_text())), indent=2))
    typer.echo(str(out_dir))

@app.command("dec01-addons")
def dec01_addons(
    out: Path = typer.Option(Path("dec01-addons"), "--out", help="Local folder for the add-on pages."),
    ytd: int = typer.Option(0, "--ytd-cents", help="Your contributions so far this year, in cents (payday planner)."),
    paydays: int = typer.Option(2, "--paydays-left", help="Paydays left this year."),
) -> None:
    """Write the Dec 1 add-on pages (quarter notebook, digest draft, stability view, payday planner, glide sim) offline."""
    from tsppredictor import dec01_pack as d
    from tsppredictor.data.snapshot import load_snapshot

    snap = load_snapshot()
    prices = d._clean(snap.daily[["G", "F", "C", "S", "I"]])
    lcols = [c for c in snap.daily.columns if str(c).startswith("L ")]
    out.mkdir(parents=True, exist_ok=True)
    if (w := d.synced_folder_warning(out)):
        typer.echo(w, err=True)
    pages = {
        "quarter-close-notebook.html": d.quarter_close_notebook(prices),
        "stability-vs-growth.html": d.stability_vs_growth(prices),
        "payday-planner.html": d.payday_planner(ytd, paydays),
    }
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    (out / "reflection-digest-DRAFT.txt").write_text(d.reflection_digest_draft(prices), encoding="utf-8")
    if lcols:
        sim = d.retirement_year_simulator(d._clean(snap.daily[lcols]), 15, 50_000)
        (out / "retirement-year-simulator.json").write_text(json.dumps(sim, indent=2), encoding="utf-8")
    typer.echo(f"Wrote {len(list(out.iterdir()))} files to {out} (nothing sent anywhere).")


@app.command("journal-resolve")
def journal_resolve(
    path: Path = typer.Argument(..., help="Interchange file with the conflicting entries."),
    take: str = typer.Option("", "--take", help="Comma-separated conflict ids that take the incoming version; all others keep local."),
    html_out: Path = typer.Option(None, "--html", help="Write the side-by-side conflict page here and change nothing."),
) -> None:
    """Resolve journal import conflicts one by one (a backup is written before any change)."""
    from tsppredictor.dec07_pack import conflict_side_by_side, journal_conflicts, resolve_conflicts
    from tsppredictor.journal import JournalError

    journal = user_dir() / "journal.jsonl"
    try:
        if html_out:
            html_out.write_text(conflict_side_by_side(journal_conflicts(journal, path)), encoding="utf-8")
            typer.echo(f"Wrote {html_out}; nothing changed.")
            return
        typer.echo(json.dumps(resolve_conflicts(journal, path, [t for t in take.split(",") if t.strip()]), indent=2))
    except JournalError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@app.command("lesson")
def lesson_cmd(month: str = typer.Argument(..., help="YYYY-MM"), text: str = typer.Argument(..., help="One lesson.")) -> None:
    """Monthly Decision Review Ritual: record one lesson for a month (data/user, append only)."""
    from tsppredictor.dec07_pack import record_lesson

    try:
        typer.echo(json.dumps(record_lesson(user_dir(), month, text), indent=2))
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@app.command("localsend-device")
def localsend_device(
    name: str = typer.Argument(None, help="Device name to save, e.g. MacBook. Omit to list saved devices."),
    host: str = typer.Option(None, "--host", help="Private LAN address of the device."),
    port: int = typer.Option(53317, "--port"),
) -> None:
    """Save a named LocalSend device, or list saved ones."""
    from tsppredictor.dec07_pack import localsend_targets, save_localsend_device

    if name is None:
        typer.echo(json.dumps(localsend_targets(user_dir()), indent=2))
        return
    try:
        typer.echo(json.dumps(save_localsend_device(user_dir(), name, host or "", port), indent=2))
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@app.command("dec07-09-addons")
def dec07_09_addons(
    out: Path = typer.Option(Path("dec07-09-addons"), "--out", help="Local folder for the add-on pages."),
    month: str = typer.Option(None, "--month", help="Month for the review ritual (default: last month)."),
    quarter: str = typer.Option(None, "--quarter", help="Quarter for the review PDF, e.g. 2026Q3 (default: last full quarter of the data)."),
    start: str = typer.Option("2020-01-02", "--since", help="Start date for the do-nothing explorer."),
) -> None:
    """Write the Dec 7-9 add-on pages offline (nothing is sent anywhere)."""
    from datetime import UTC, datetime

    import pandas as pd

    from tsppredictor import FUNDS
    from tsppredictor import dec07_pack as d7
    from tsppredictor import dec08_pack as d8
    from tsppredictor import dec09_pack as d9
    from tsppredictor.connectors.alfred import load_cached_first_print
    from tsppredictor.data.reflection_news import load_cached_news
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.journal import read_journal
    from tsppredictor.reflection import build_reflection

    snap = load_snapshot()
    prices = snap.daily[list(FUNDS)]
    entries = read_journal(user_dir() / "journal.jsonl")
    now = datetime.now(UTC)
    last = prices.index.max()
    month = month or (last.to_period("M") - 1).strftime("%Y-%m")
    quarter = quarter or str(last.to_period("Q") - 1)
    dist = dist_dir() if (dist_dir() / "data" / "build-manifest.json").exists() else None
    reflection = build_reflection(prices, load_cached_news(), now=now, monthly=snap.monthly)
    scoreboard = []
    if dist and (dist / "data" / "scoreboard.json").exists():
        scoreboard = json.loads((dist / "data" / "scoreboard.json").read_text())["rows"]
    written = d7.write_addon_pages(out / "dec07", prices=prices, entries=entries, user_dir=user_dir(), month=month, bls=snap.bls,
                                   first_print=load_cached_first_print(), now=now, news_cache=load_cached_news(), dist=dist)
    written += d8.write_addon_pages(out / "dec08", reflection=reflection, scoreboard=scoreboard)
    written += d9.write_addon_pages(out / "dec09", prices=prices, events=snap.events, entries=entries, quarter=quarter, start=start)
    typer.echo(f"Wrote {len(written)} files under {out} (nothing sent anywhere). Data as of {pd.Timestamp(last).date()}.")


@app.command("journal-score")
def journal_score_cmd(
    entry_id: str = typer.Argument(None, help="Journal entry id to score. Omit to list calls waiting for a score."),
    result: str = typer.Option(None, "--result", help="right, wrong, unclear or too_early."),
    note: str = typer.Option("", "--note", help="Optional short note."),
    days: int = typer.Option(30, "--days", help="Remind about calls at least this many days old."),
) -> None:
    """Journal Entry Outcome Reminder: list calls 30+ days old that you have not scored, or record a score (append only)."""
    from datetime import date

    from tsppredictor import FUNDS
    from tsppredictor import dec10_pack as d10
    from tsppredictor.data.snapshot import load_snapshot

    if entry_id is None:
        entries = read_journal(user_dir() / "journal.jsonl")
        prices = load_snapshot().daily[list(FUNDS)]
        rows = d10.outcome_reminders(entries, date.today(), d10.read_scores(user_dir()), prices, days)
        typer.echo(json.dumps(rows, indent=2) if rows else "No journal calls are waiting for a score.")
        return
    known = {e.get("id") for e in read_journal(user_dir() / "journal.jsonl")}
    if entry_id not in known:
        typer.echo(f"No journal entry with id {entry_id!r}.")
        raise typer.Exit(code=1)
    try:
        typer.echo(json.dumps(d10.mark_scored(user_dir(), entry_id, result or "", note), indent=2))
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@app.command("cutoff")
def cutoff_cmd() -> None:
    """Noon ET cutoff countdown and the day a transfer request made now would post (nothing is submitted)."""
    from datetime import datetime

    from tsppredictor.calendar import TSPCalendar
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.dec10_pack import ET, noon_cutoff_countdown

    cal = TSPCalendar(load_snapshot().daily.index)
    typer.echo(noon_cutoff_countdown(cal, datetime.now(ET))["text"])


@app.command("ci-report")
def ci_report_cmd() -> None:
    """Print the 90% bootstrap interval behind the latest verdict (from dist/data/today.json)."""
    from tsppredictor.dec10_pack import bootstrap_ci_report

    path = dist_dir() / "data" / "today.json"
    if not path.exists():
        typer.echo("No dist/data/today.json. Run tsp build first.")
        raise typer.Exit(code=1)
    typer.echo("\n".join(bootstrap_ci_report(json.loads(path.read_text()))))


@app.command("rule-text")
def rule_text_cmd(rule_id: str = typer.Argument(..., help="Model rule id (e.g. sma_10m) or saved TSP rule file name.")) -> None:
    """Show a rule's definition: model rule docstring or the saved official text."""
    from tsppredictor.dec10_pack import rule_text_lookup

    try:
        r = rule_text_lookup(rule_id)
    except KeyError as exc:
        typer.echo(str(exc.args[0]))
        raise typer.Exit(code=1)
    typer.echo(f"{r['name']} ({r['kind']}, {r['source']})\n\n{r['text']}")


@app.command("dec10-addons")
def dec10_addons(out: Path = typer.Option(Path("dec10-addons"), "--out", help="Local folder for the add-on pages.")) -> None:
    """Write the Dec 10 add-ons offline: sibling tool links, calibration chart, rule gallery, Nova script (nothing is sent)."""
    from datetime import date

    from tsppredictor import FUNDS
    from tsppredictor import dec10_pack as d10
    from tsppredictor.data.snapshot import load_snapshot

    prices = load_snapshot().daily[list(FUNDS)]
    entries = read_journal(user_dir() / "journal.jsonl")
    data = dist_dir() / "data"
    scoreboard = json.loads((data / "scoreboard.json").read_text())["rows"] if (data / "scoreboard.json").exists() else []
    today = json.loads((data / "today.json").read_text()) if (data / "today.json").exists() else None
    written = d10.write_addon_pages(out, today_date=date.today(), entries=entries, prices=prices, scoreboard=scoreboard, today=today)
    typer.echo(f"Wrote {len(written)} files under {out} (nothing sent anywhere).")


# ---------------------------------------------------------------- Dec 13 idea pack
@app.command("paper-trade")
def paper_trade_cmd(
    target: str = typer.Argument(None, help="Fund letter (G, F, C, S, I). Omit to list the paper ledger."),
    note: str = typer.Option("", "--note"),
) -> None:
    """Record a hypothetical move (no money, no TSP login), checked against the two-transfers-per-month rule."""
    from datetime import datetime

    from tsppredictor import FUNDS
    from tsppredictor import dec13_pack as d13
    from tsppredictor.calendar import ET, TSPCalendar
    from tsppredictor.data.snapshot import load_snapshot

    snap = load_snapshot()
    if target is None:
        rows = d13.paper_trade_ledger(d13.read_paper_trades(user_dir()), snap.daily[list(FUNDS)])
        typer.echo(json.dumps(rows, indent=2) if rows else "No paper trades yet.")
        return
    if target not in FUNDS:
        typer.echo(f"target must be one of {', '.join(FUNDS)}")
        raise typer.Exit(code=1)
    row = d13.paper_trade(user_dir(), TSPCalendar(snap.daily.index), datetime.now(ET), target, note)
    typer.echo(json.dumps(row, indent=2))


@app.command("signal-flips")
def signal_flips_cmd() -> None:
    """Signal changes per year for each bundled rule on the real snapshot."""
    from tsppredictor import dec13_pack as d13
    from tsppredictor.data.snapshot import load_snapshot

    picks, _ = d13.rule_picks(load_snapshot())
    typer.echo(json.dumps({k: d13.signal_flip_counter(v) for k, v in picks.items()}, indent=2))


@app.command("assumptions")
def assumptions_cmd(out: Path = typer.Option(None, "--out", help="Write to this .json or .md file instead of printing.")) -> None:
    """Every model assumption as a card, each naming the code that enforces it."""
    from tsppredictor import dec13_pack as d13

    if out is None:
        typer.echo(json.dumps(d13.assumption_cards(), indent=2))
        return
    d13.assumption_cards_export(out, "md" if out.suffix == ".md" else "json")
    typer.echo(f"Wrote {out}")


@app.command("vintage-at")
def vintage_at_cmd(as_of: str = typer.Argument(..., help="YYYY-MM-DD: show only first prints published by then.")) -> None:
    """Vintage date picker: how many cached ALFRED first-print rows were already published on a past date."""
    from tsppredictor.connectors.alfred import load_cached_first_print
    from tsppredictor.dec13_pack import vintage_as_of

    fp = load_cached_first_print()
    if not fp:
        typer.echo("No cached ALFRED first prints. Set FRED_API_KEY and run scripts/fetch_alfred.py.")
        raise typer.Exit(code=1)
    try:
        r = vintage_as_of(fp, as_of)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps({"as_of": r["as_of"], "known_rows": r["known_rows"]}, indent=2))


@app.command("localsend-inbox")
def localsend_inbox_cmd(
    inbox: Path = typer.Argument(..., help="Folder LocalSend saves received files into."),
    quarantine: Path = typer.Option(None, "--to", help="Where good CSVs are copied (default data/user/localsend-inbox)."),
) -> None:
    """Check CSVs dropped from your phone and copy good ones aside (originals are never moved or deleted)."""
    from tsppredictor.connectors.dec13 import localsend_inbox

    typer.echo(json.dumps(localsend_inbox(inbox, quarantine or user_dir() / "localsend-inbox"), indent=2))


@app.command("dec13-addons")
def dec13_addons(out: Path = typer.Option(Path("dec13-addons"), "--out", help="Local folder for the add-on pages.")) -> None:
    """Write the Dec 13 add-ons offline: paper notebook, assumption cards, signal changelog, disagreement heatmap,
    replay reel, drawdown overlay and event shading (nothing is sent)."""
    import pandas as pd

    from tsppredictor import FUNDS
    from tsppredictor import dec13_pack as d13
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.paths import snapshot_dir

    snap = load_snapshot()
    picks, reasons = d13.rule_picks(snap)
    written = d13.write_addon_pages(out, prices=snap.daily[list(FUNDS)], picks=picks, reasons=reasons,
                                    trades=d13.read_paper_trades(user_dir()), events=pd.read_csv(snapshot_dir() / "events.csv"))
    typer.echo(f"Wrote {len(written)} files under {out} (nothing sent anywhere).")


# ---------------------------------------------------------------- Dec 14 idea pack
def _parse_weights(text: str) -> dict[str, float]:
    """'C=60,G=40' or 'C=0.6,G=0.4' -> weights that add up to 1 (percent form is divided by 100)."""
    out: dict[str, float] = {}
    for part in [p for p in text.split(",") if p.strip()]:
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    if out and sum(out.values()) > 1.5:
        out = {k: v / 100 for k, v in out.items()}
    return out


def _dollars_to_cents(text: str) -> int:
    from decimal import ROUND_HALF_UP, Decimal

    return int((Decimal(text.replace(",", "").replace("$", "")) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


@app.command("calendar-effects")
def calendar_effects_cmd(
    sort: str = typer.Option("mean_excess", "--sort", help="month, fund, mean_excess, t_stat or n."),
    ascending: bool = typer.Option(False, "--asc", help="Low to high."),
) -> None:
    """Month-of-year excess over G, sorted any way you like (thin cells flagged; many cells were tested)."""
    from tsppredictor import FUNDS
    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.snapshot import load_snapshot

    try:
        rows = d14.calendar_effects_rows(load_snapshot().daily[list(FUNDS)], sort, not ascending)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(rows, indent=1))


@app.command("baseline")
def baseline_cmd(
    choices: list[str] = typer.Argument(None, help="C, L2050, G, 60/40 or custom (default: the first four)."),
    weights: str = typer.Option("", "--weights", help="For custom: e.g. C=50,S=25,G=25."),
    rebalance: str = typer.Option("monthly", "--rebalance", help="never, monthly, quarterly or annual."),
) -> None:
    """Compare baselines on the same real dates (historical, not a forecast)."""
    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.snapshot import load_snapshot

    try:
        res = d14.baseline_selector(load_snapshot().daily, choices or ("C", "L2050", "G", "60/40"),
                                    _parse_weights(weights) or None, rebalance)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("rebalance-what-if")
def rebalance_what_if_cmd(
    weights: str = typer.Option(..., "--weights", help="Hypothetical mix, e.g. C=60,G=40."),
    start: str = typer.Option(..., "--start", help="YYYY-MM-DD"),
    end: str = typer.Option("", "--end"),
) -> None:
    """What a hypothetical mix would have done drifting versus reset monthly, quarterly or yearly (not advice)."""
    from tsppredictor import FUNDS
    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.snapshot import load_snapshot

    try:
        res = d14.rebalance_what_if(load_snapshot().daily[list(FUNDS)], _parse_weights(weights), start, end or None)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("withdrawal-sandbox")
def withdrawal_sandbox_cmd(
    fund: str = typer.Argument("C", help="G, F, C, S or I."),
    balance: str = typer.Option(..., "--balance", help="Starting balance in dollars (your own example number)."),
    monthly: str = typer.Option(..., "--monthly", help="Withdrawal per month in dollars."),
    start: str = typer.Option("", "--start", help="YYYY-MM to replay one path from."),
    years: int = typer.Option(20, "--years", help="Horizon for the sweep over every start month."),
) -> None:
    """Replay real history with a monthly withdrawal: one path (--start) or every start month (default)."""
    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.snapshot import load_snapshot

    snap = load_snapshot()
    try:
        if start:
            res = d14.withdrawal_sandbox(snap.monthly, fund, start, _dollars_to_cents(balance), _dollars_to_cents(monthly), years * 12)
            res["path"] = res["path"][-12:]
        else:
            res = d14.withdrawal_sweep(snap.monthly, fund, _dollars_to_cents(balance), _dollars_to_cents(monthly), years)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("match-check")
def match_check_cmd(
    pay: str = typer.Option(..., "--pay", help="Annual basic pay in dollars (example: 80000)."),
    pct: float = typer.Option(..., "--pct", help="Your contribution as a percent of basic pay."),
    system: str = typer.Option("FERS", "--system", help="FERS, BRS or CSRS."),
    days: int = typer.Option(None, "--days", help="BRS only: days of service so far."),
) -> None:
    """What the agency adds for your contribution under 5 CFR 1600.19 (1% automatic plus the match)."""
    from tsppredictor import dec14_pack as d14

    try:
        res = d14.match_check(_dollars_to_cents(pay), pct, system, days)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("deep-links")
def deep_links_cmd(port: int = typer.Option(8765, "--port")) -> None:
    """Links straight to each section of the local dashboard (loopback only)."""
    from tsppredictor import dec14_pack as d14

    typer.echo(json.dumps(d14.deep_links(port), indent=1))


@app.command("news-countdown")
def news_countdown_cmd() -> None:
    """How long each cached headline feed stays usable (48 hours) and when headlines age out (21 days)."""
    from datetime import UTC, datetime

    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.reflection_news import load_cached_news

    for row in d14.news_expiry_countdown(load_cached_news(), datetime.now(UTC)):
        typer.echo(row["text"])


@app.command("journal-streaks")
def journal_streaks_cmd() -> None:
    """Habit streaks from your journal and self-scores (a habit, not skill)."""
    from tsppredictor import dec14_pack as d14
    from tsppredictor.dec10_pack import read_scores

    entries = read_journal(user_dir() / "journal.jsonl")
    typer.echo(json.dumps(d14.journal_streaks(entries, read_scores(user_dir())), indent=2))


@app.command("fold-visualizer")
def fold_visualizer_cmd(
    out: Path = typer.Option(Path("fold-visualizer.svg"), "--out"),
    h: int = typer.Option(21, "--h"),
    lag: int = typer.Option(1, "--lag"),
) -> None:
    """Draw the daily walk-forward fold layout the build uses (no model is fitted)."""
    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.models.ml import retrain_start_points

    idx = load_snapshot().daily.index
    out.write_text(d14.fold_visualizer_svg(idx, retrain_start_points(idx, h, lag, "daily"), h, lag), encoding="utf-8")
    typer.echo(f"Wrote {out}")


@app.command("ha-tile")
def ha_tile_cmd(
    out: Path = typer.Option(Path("ha-tile"), "--out", help="Folder for tsp-tile.json and ha-tsp-sensor.yaml."),
    ha_path: str = typer.Option("/config/www/tsp-tile.json", "--ha-path", help="Where you will copy the JSON on the Home Assistant host."),
) -> None:
    """Write a Home Assistant tile file and sensor YAML locally. Nothing is sent; copy them yourself."""
    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.snapshot import load_snapshot

    written = d14.write_ha_tile(out, user_dir(), str(load_snapshot().daily.index[-1].date()), ha_path)
    typer.echo(f"Wrote {', '.join(written)} under {out} (nothing sent anywhere).")


@app.command("dec14-addons")
def dec14_addons(out: Path = typer.Option(Path("dec14-addons"), "--out", help="Local folder for the add-on pages.")) -> None:
    """Write the Dec 14 pages offline: calendar effects, freshness, fold visualizer, baselines, rebalance what-if, rolling
    Sharpe, withdrawal sandbox, match checker, deep links, news countdown and the Home Assistant tile."""
    from tsppredictor import dec14_pack as d14
    from tsppredictor.data.snapshot import load_snapshot

    written = d14.write_addon_pages(out, snap=load_snapshot(), user_dir=user_dir())
    typer.echo(f"Wrote {len(written)} files under {out} (nothing sent anywhere).")


# ================================================================ Dec 15, 2026 idea pack (TSP Predictor)
def _d15():
    from tsppredictor import dec15_pack as d15

    return d15


def _snap():
    from tsppredictor.data.snapshot import load_snapshot

    return load_snapshot()


def _show(obj, out: Path | None = None, page: str | None = None) -> None:
    """Print JSON, or write the HTML page when --out is given (nothing is sent anywhere)."""
    if out is not None and page is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
        typer.echo(f"Wrote {out}")
    else:
        typer.echo(json.dumps(obj, indent=2, default=str))


@app.command("ensemble-ablation")
def ensemble_ablation_cmd(h: int = typer.Option(1, "--h"), lag: int = typer.Option(1, "--lag"),
                          out: Path = typer.Option(None, "--out", help="Write an HTML page here instead of printing JSON.")) -> None:
    """Re-score the monthly ensemble with each member removed (about a minute; same refit schedule and transfer limit as the build)."""
    from tsppredictor.features.monthly import build_monthly_features, monthly_price_index

    d15, snap = _d15(), _snap()
    px = monthly_price_index(snap.monthly)
    feats = build_monthly_features(snap.monthly, snap.h15, snap.bls, snap.gpr_monthly)
    res = d15.ensemble_ablation(feats, px, h=h, lag=lag, cadence="monthly")
    _show(res, out, d15.ensemble_ablation_page(res))


@app.command("regime-transitions")
def regime_transitions_cmd(out: Path = typer.Option(None, "--out")) -> None:
    """How often the rule regime moves from one label to another, on the bundled share prices."""
    d15, snap = _d15(), _snap()
    res = d15.regime_transition_matrix(d15.regime_labels_from_snapshot(snap))
    _show(res, out, d15.regime_transition_page(res))


@app.command("h15-gaps")
def h15_gaps_cmd() -> None:
    """Label the days the Federal Reserve H.15 series has no rate, and the sessions that carry an older rate forward."""
    snap = _snap()
    res = _d15().h15_gap_note(snap.h15, snap.daily.index)
    typer.echo("\n".join(res["notes"]) + "\n" + res["note"])


@app.command("localsend-receipts")
def localsend_receipts_cmd() -> None:
    """List what was sent over LocalSend, to which device, with the file hash (kept in data/user)."""
    rows = _d15().read_receipts(user_dir())
    typer.echo(json.dumps(rows, indent=2) if rows else "No LocalSend receipts yet.")


@app.command("fact-sheets")
def fact_sheets_cmd(out: Path = typer.Option(None, "--out")) -> None:
    """One card per model: data, features, period and known weaknesses, read from the code and the feature dictionary."""
    d15, snap = _d15(), _snap()
    from tsppredictor.dec13_pack import rule_picks

    picks, _ = rule_picks(snap)
    cards = d15.model_fact_sheets(None, picks)
    _show(cards, out, d15.model_fact_sheets_page(cards))


@app.command("studies-search")
def studies_search_cmd(query: str = typer.Argument(..., help="Words to find in the built report's cards."),
                       limit: int = typer.Option(10, "--limit")) -> None:
    """Search every card of the built report (run tsp build first)."""
    d15 = _d15()
    page = dist_dir() / "index.html"
    if not page.exists():
        typer.echo("No built report found; run tsp build first.")
        raise typer.Exit(code=1)
    try:
        hits = d15.search_cards(d15.report_cards(page.read_text(encoding="utf-8")), query, limit)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(hits, indent=2) if hits else "No card matches.")


@app.command("cs-spread")
def cs_spread_cmd(window: int = typer.Option(63, "--window"), out: Path = typer.Option(None, "--out")) -> None:
    """C Fund relative to S Fund over time."""
    from tsppredictor import FUNDS

    d15 = _d15()
    res = d15.cs_spread_tracker(_snap().daily[list(FUNDS)], window)
    _show(res["summary"], out, d15.cs_spread_page(res))


@app.command("return-calendar")
def return_calendar_cmd(fund: str = typer.Argument("C"), out: Path = typer.Option(None, "--out")) -> None:
    """Official monthly returns for one fund as a year-by-month colour grid."""
    d15 = _d15()
    try:
        cal = d15.return_calendar(_snap().monthly, fund)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    _show({k: v for k, v in cal.items() if k != "grid"}, out, d15._page(f"Return calendar: {fund} Fund", d15.return_calendar_html(cal), cal["note"]))


@app.command("adverse-moves")
def adverse_moves_cmd(days: int = typer.Option(21, "--days")) -> None:
    """Largest drop after each journal decision, from your journal and the bundled share prices."""
    from tsppredictor import FUNDS

    entries = read_journal(user_dir() / "journal.jsonl")
    if not entries:
        typer.echo("No journal entries yet.")
        return
    typer.echo(json.dumps(_d15().post_ift_adverse_moves(entries, _snap().daily[list(FUNDS)], days), indent=2))


@app.command("equity-ribbons")
def equity_ribbons_cmd(fund: str = typer.Argument("C"), years: int = typer.Option(10, "--years"), boot: int = typer.Option(300, "--boot"),
                       seed: int = typer.Option(0, "--seed"), out: Path = typer.Option(None, "--out")) -> None:
    """A fund's equity curve with bands from resampled blocks of its own history (not a forecast)."""
    from tsppredictor import FUNDS

    d15 = _d15()
    px = _snap().daily[list(FUNDS)]
    if fund not in px:
        typer.echo(f"unknown fund {fund!r}")
        raise typer.Exit(code=1)
    res = d15.equity_ribbons(px[fund].pct_change().dropna().iloc[-252 * years:], n_boot=boot, seed=seed)
    _show({k: v for k, v in res.items() if k not in ("dates", "actual", "bands")}, out, d15._page(f"{fund} Fund equity curve with resampled bands", d15.equity_ribbons_svg(res), res["note"]))


@app.command("ift-slippage")
def ift_slippage_cmd(requests: Path = typer.Argument(..., help="JSON list of {requested_at, fund}; requested_at is an ISO time (ET if no zone).")) -> None:
    """Share-price change between the last close you could see and the close each request posted at."""
    from tsppredictor import FUNDS
    from tsppredictor.calendar import TSPCalendar

    snap = _snap()
    try:
        rows = json.loads(Path(requests).read_text(encoding="utf-8"))
        res = _d15().ift_timing_slippage(rows, snap.daily[list(FUNDS)], TSPCalendar(snap.daily.index))
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"Could not read the requests: {exc}")
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("curve-inversions")
def curve_inversions_cmd(column: str = typer.Option("spread_10y_3m", "--column"), out: Path = typer.Option(None, "--out")) -> None:
    """Stretches where the Treasury yield curve was inverted in the bundled H.15 data, drawn on a chart."""
    d15, snap = _d15(), _snap()
    runs = d15.inversion_runs(snap.h15, column)
    _show(runs, out, d15._page(f"Yield curve inversions ({column})", d15.inversion_chart_svg(snap.h15, column) + d15._table(runs), d15.EDU))


@app.command("yearly-overlay")
def yearly_overlay_cmd(fund: str = typer.Argument("C"), out: Path = typer.Option(None, "--out")) -> None:
    """Each calendar year's path for one fund on one chart."""
    from tsppredictor import FUNDS

    d15 = _d15()
    try:
        res = d15.yearly_overlay(_snap().daily[list(FUNDS)], fund, first_year=2004)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    _show({y: {"return_pct": v["return_pct"], "sessions": v["sessions"]} for y, v in res["years"].items()}, out, d15._page(f"{fund} Fund by calendar year", d15.yearly_overlay_svg(res), res["note"]))


@app.command("g-opportunity")
def g_opportunity_cmd(rule: int = typer.Option(0, "--rule", help="Which bundled rule (0 = first)."), baseline: str = typer.Option("C", "--baseline")) -> None:
    """Months a bundled rule sat in G and what the baseline fund did in those months (history only)."""
    from tsppredictor import dec13_pack as d13

    snap = _snap()
    picks, _ = d13.rule_picks(snap)
    names = list(picks)
    if not 0 <= rule < len(names):
        typer.echo(f"rule must be 0 to {len(names) - 1}: " + ", ".join(names))
        raise typer.Exit(code=1)
    res = _d15().g_fund_opportunity(picks[names[rule]], snap.monthly, baseline)
    typer.echo(json.dumps({"rule": names[rule], **{k: v for k, v in res.items() if k != "rows"}}, indent=2))


@app.command("disagreement-diary")
def disagreement_diary_cmd(a: int = typer.Option(0, "--a"), b: int = typer.Option(1, "--b"),
                           log: bool = typer.Option(False, "--log", help="Append new months to data/user/disagreement_diary.jsonl.")) -> None:
    """Months two bundled rules chose different funds, and what each returned the next month."""
    from tsppredictor import dec13_pack as d13

    snap = _snap()
    picks, _ = d13.rule_picks(snap)
    names = list(picks)
    if not (0 <= a < len(names) and 0 <= b < len(names)) or a == b:
        typer.echo("choose two different rules: " + ", ".join(f"{i}={n}" for i, n in enumerate(names)))
        raise typer.Exit(code=1)
    res = _d15().disagreement_diary(picks[names[a]], picks[names[b]], snap.monthly, names[a], names[b])
    if log:
        res["logged_new"] = _d15().append_diary(user_dir() / "disagreement_diary.jsonl", res)
    typer.echo(json.dumps({**{k: v for k, v in res.items() if k != "rows"}, "latest": res["rows"][-5:]}, indent=2))


@app.command("high3")
def high3_cmd(high3: float = typer.Option(..., "--high3", help="Average basic pay of your best 3 years, in dollars."),
              years: int = typer.Option(..., "--years"), months: int = typer.Option(0, "--months"),
              retire_age: int = typer.Option(..., "--retire-age"), survivor: str = typer.Option("none", "--survivor", help="none, partial or full.")) -> None:
    """FERS basic annuity sketch (illustration with your numbers)."""
    try:
        typer.echo(json.dumps(_d15().fers_pension_sketch(round(high3 * 100), years, months, retire_age, survivor), indent=2))
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)


@app.command("loan-impact")
def loan_impact_cmd(fund: str = typer.Option("C", "--fund"), start: str = typer.Option(..., "--start", help="YYYY-MM the loan starts."),
                    balance: float = typer.Option(..., "--balance"), loan: float = typer.Option(..., "--loan"), months: int = typer.Option(..., "--months"),
                    rate: float = typer.Option(..., "--rate", help="Loan rate in percent a year (yours; none is assumed).")) -> None:
    """What a past stretch of real monthly returns would have done with and without a TSP loan."""
    try:
        res = _d15().loan_impact(_snap().monthly, fund, start, round(balance * 100), round(loan * 100), months, rate)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("rmd")
def rmd_cmd(birth_year: int = typer.Option(..., "--birth-year"), separation_year: int = typer.Option(None, "--separation-year"),
            balance: float = typer.Option(None, "--balance"), divisor: float = typer.Option(None, "--divisor", help="From the IRS Uniform Lifetime Table.")) -> None:
    """When required minimum distributions start (and an estimate if you give a balance and an IRS divisor)."""
    d15 = _d15()
    try:
        res = d15.rmd_timeline(birth_year, separation_year)
        if balance is not None and divisor is not None:
            res["estimate"] = d15.rmd_estimate(round(balance * 100), divisor)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("survivor-income")
def survivor_income_cmd(file: Path = typer.Argument(..., help="JSON: {a: {...}, b: {...}} with monthly cents."), deceased: str = typer.Option("a", "--deceased")) -> None:
    """Household monthly income before and after one spouse dies, from figures you saved."""
    try:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        res = _d15().survivor_income(data["a"], data["b"], deceased)
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"Could not use that file: {exc}")
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("military-deposit")
def military_deposit_cmd(basic_pay: float = typer.Option(..., "--basic-pay", help="Total basic pay for the military service, dollars."),
                         interest: float = typer.Option(0.0, "--interest", help="OPM's interest figure, dollars."), credit_months: int = typer.Option(..., "--credit-months"),
                         high3: float = typer.Option(..., "--high3"), years: int = typer.Option(..., "--total-years"), months: int = typer.Option(0, "--total-months"),
                         retire_age: int = typer.Option(..., "--retire-age")) -> None:
    """FERS military deposit cost and payback (illustration with your numbers)."""
    try:
        res = _d15().military_deposit_payback(round(basic_pay * 100), round(interest * 100), credit_months, round(high3 * 100), years, months, retire_age)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("withdrawal-sequencer")
def withdrawal_sequencer_cmd(traditional: float = typer.Option(..., "--traditional"), roth: float = typer.Option(..., "--roth"),
                             need: float = typer.Option(..., "--need", help="Dollars wanted each year."), other_income: float = typer.Option(0.0, "--other-income"),
                             ceiling: float = typer.Option(..., "--ceiling", help="Top of the bracket you want to stay inside, dollars."),
                             years: int = typer.Option(10, "--years"), growth: float = typer.Option(0.0, "--growth")) -> None:
    """Three withdrawal orders and the taxable income each creates (education only; no tax is computed)."""
    try:
        res = _d15().withdrawal_sequencer(*(round(x * 100) for x in (traditional, roth, need, other_income, ceiling)), years=years, growth_pct=growth)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("check-statements")
def check_statements_cmd(file: Path = typer.Argument(..., help="CSV with pay_date, basic_pay, tsp (dollars)."), percent: float = typer.Option(..., "--percent"),
                         annual_limit: float = typer.Option(None, "--annual-limit", help="Dollars; pass the current limit from tsp.gov.")) -> None:
    """Check each pay statement's TSP deduction against the percent you elected."""
    import csv

    try:
        with Path(file).open(encoding="utf-8-sig", newline="") as fh:
            rows = [{"pay_date": r["pay_date"], "basic_pay_cents": round(float(r["basic_pay"]) * 100), "tsp_cents": round(float(r["tsp"]) * 100)} for r in csv.DictReader(fh)]
        res = _d15().check_statements(rows, percent, annual_limit_cents=None if annual_limit is None else round(annual_limit * 100))
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"Could not read the statements: {exc}")
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("story-mode")
def story_mode_cmd(category: list[str] = typer.Option(None, "--category"), limit: int = typer.Option(15, "--limit"), out: Path = typer.Option(None, "--out")) -> None:
    """A step-by-step walk through dated market events and what each fund did."""
    from tsppredictor import FUNDS

    d15, snap = _d15(), _snap()
    steps = d15.fund_story(snap.events, snap.daily[list(FUNDS)], category or None, limit)
    _show([{"title": s["title"], "led": s["led"], "lagged": s["lagged"]} for s in steps], out, d15.fund_story_page(steps))


@app.command("dec15-connect")
def dec15_connect_cmd(connector: str = typer.Argument(..., help="nyfed_wei, kc_lmci, richmond_mfg, ofr_fsi, philly_ads, ecb_rates or dts_cash."),
                      enable: bool = typer.Option(False, "--enable", help="Allow the network pull (off unless given).")) -> None:
    """Pull one outside context series into the local cache (no key needed; context only, never a signal)."""
    from tsppredictor.connectors import dec15 as c

    if connector not in c.SPECS:
        typer.echo("unknown connector; choose from " + ", ".join(c.SPECS))
        raise typer.Exit(code=1)
    res = c.call(connector, enabled=enable)
    rows = res.pop("rows", [])
    typer.echo(json.dumps({**res, "rows": len(rows), "latest": rows[-1] if rows else None}, indent=2, default=str))


@app.command("aaii-import")
def aaii_import_cmd(file: Path = typer.Argument(..., help="The AAII sentiment table you saved (.csv or .xlsx).")) -> None:
    """Read the AAII sentiment table you downloaded (AAII's file is member-only; nothing is fetched)."""
    from tsppredictor.connectors import dec15 as c

    try:
        res = c.import_aaii(file)
    except (OSError, ValueError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps({"rows": len(res["rows"]), "rejected": res["rejected"][:10], "rejected_count": len(res["rejected"]),
                           "latest": res["rows"][-1] if res["rows"] else None, "label": res["label"]}, indent=2))


@app.command("export-db")
def export_db_cmd(path: Path = typer.Argument(..., help="Output file: .sqlite, .db or .duckdb."), overwrite: bool = typer.Option(False, "--overwrite")) -> None:
    """Export the bundled data and the last build's scoreboard to one file you can query."""
    d15, snap = _d15(), _snap()
    try:
        res = d15.export_run_db(path, d15.run_tables(snap, dist_dir()), meta={"data_as_of": str(snap.daily.index[-1].date()), "source": "bundled snapshot"}, overwrite=overwrite)
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(json.dumps(res, indent=2))


@app.command("dec15-addons")
def dec15_addons(out: Path = typer.Option(Path("dec15-addons"), "--out", help="Local folder for the pages.")) -> None:
    """Write the Dec 15 pages offline: C-S spread, return calendars, ribbons, curve inversions, overlay, H.15 gaps, story mode, fact sheets,
    disagreement diary, G opportunity, calculators (with example inputs) and the macro context board."""
    written = _d15().write_addon_pages(out, snap=_snap(), user_dir=user_dir())
    typer.echo(f"Wrote {len(written)} files under {out} (nothing sent anywhere).")

dec31_app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Dec 31 idea pack: signal explainers, stale alarms, seed bands, paper IFT diary, model cards, and HUD feed.",
)
app.add_typer(dec31_app, name="dec31")


@dec31_app.command("explain-signal")
def dec31_explain_signal(
    date_a: str = typer.Argument(..., help="Earlier date YYYY-MM-DD."),
    date_b: str = typer.Argument(..., help="Later date YYYY-MM-DD."),
    fund: str = typer.Option("", help="Optional single fund (G, F, C, S, I)."),
) -> None:
    """List causal drivers that moved fund signal(s) between two dates."""
    from tsppredictor.dec31_pack import explain_signal_change

    res = explain_signal_change(date_a, date_b, fund=fund or None)
    typer.echo(json.dumps(res, indent=2))


@dec31_app.command("stale-series")
def dec31_stale_series(
    max_age_days: int = typer.Option(30, "--max-age-days", help="Freshness limit in days."),
) -> None:
    """List snapshot series past their freshness limit."""
    from tsppredictor.dec31_pack import list_stale_series

    typer.echo(json.dumps(list_stale_series(max_age_days), indent=2))


@dec31_app.command("next-ift")
def dec31_next_ift(
    as_of: str = typer.Argument(..., help="Reference date YYYY-MM-DD."),
    used: int = typer.Option(0, "--used", help="Unrestricted IFTs already posted this month (0, 1, or 2)."),
) -> None:
    """Show next allowed unrestricted IFT date and 12:00 ET cutoff."""
    from tsppredictor.dec31_pack import next_ift_window

    typer.echo(json.dumps(next_ift_window(as_of, monthly_unrestricted_used=used), indent=2))


@dec31_app.command("macro-weights")
def dec31_macro_weights() -> None:
    """Show macro scorecard inputs, scores, and disclosed weights."""
    from tsppredictor.dec31_pack import macro_scorecard_with_weights

    typer.echo(json.dumps(macro_scorecard_with_weights(), indent=2))


@dec31_app.command("fold-leak")
def dec31_fold_leak(
    study_id: str = typer.Argument("default-study", help="Study identifier."),
    out: Path = typer.Option(None, "--out", help="Optional directory to export dated JSON/MD reports."),
) -> None:
    """Run per-fold leakage verification (and optionally export dated report files)."""
    from tsppredictor.dec31_pack import export_fold_leak_report, fold_leak_report

    if out is not None:
        res = export_fold_leak_report(study_id, out)
    else:
        res = fold_leak_report(study_id)
    typer.echo(json.dumps(res, indent=2))


@dec31_app.command("weekly-digest")
def dec31_weekly_digest(
    out: Path = typer.Option(Path("dist/weekly-signal-digest.md"), "--out", help="Local Markdown output path."),
    study_id: str = typer.Option("weekly-digest", "--study-id"),
) -> None:
    """Write a local-only Friday/weekly signal digest file (never sent anywhere)."""
    from tsppredictor.dec31_pack import write_weekly_signal_digest

    typer.echo(json.dumps(write_weekly_signal_digest(out, study_id=study_id), indent=2))


@dec31_app.command("model-card")
def dec31_model_card(
    study_id: str = typer.Argument("tsp-baseline", help="Study identifier."),
    out: Path = typer.Option(None, "--out", help="Optional Markdown file path."),
) -> None:
    """Generate a Markdown model card with data period, trial count, leakage status, and limits."""
    from tsppredictor.dec31_pack import generate_model_card

    res = generate_model_card(study_id, output_path=out)
    typer.echo(res["markdown"] if out is None else json.dumps({k: v for k, v in res.items() if k != "markdown"}, indent=2))


@dec31_app.command("hud-card")
def dec31_hud_card(
    out: Path = typer.Option(None, "--out", help="Optional local JSON path for Decker HUD feed."),
    study_id: str = typer.Option("daily-signal", "--study-id"),
) -> None:
    """Generate the local Decker HUD JSON signal card feed."""
    from tsppredictor.connectors.dec31 import build_decker_hud_signal_card

    typer.echo(json.dumps(build_decker_hud_signal_card(study_id=study_id, output_path=out), indent=2))


@dec31_app.command("seed-sweep")
def dec31_seed_sweep(
    fund: str = typer.Argument("C", help="Fund symbol (G, F, C, S, I)."),
    seeds: int = typer.Option(20, "--seeds", help="Number of deterministic CPU seeds."),
    out: Path = typer.Option(None, "--out", help="Optional JSON output path."),
) -> None:
    """Run a CPU-only multi-seed stability sweep for a fund."""
    from tsppredictor.dec31_pack import run_seed_sweep

    typer.echo(json.dumps(run_seed_sweep(fund, seeds=seeds, output_path=out), indent=2))
@app.command("dec28")
def dec28_addons(
    out_dir: Path = typer.Option(Path("dist/dec28"), "--out-dir", help="Output folder for Dec 28 add-on reports."),
) -> None:
    """Render the 10 Dec 28 Idea Pack add-on programs and print the ET IFT cutoff countdown."""
    from tsppredictor.dec28_pack import ift_cutoff_countdown_banner, render_dec28_addons

    banner = ift_cutoff_countdown_banner()
    rendered = render_dec28_addons(out_dir)
    typer.echo(banner["banner"])
    typer.echo(json.dumps(rendered, indent=2))
    typer.echo(NOT_ADVICE)


@app.command("dec26-addons")
def dec26_addons(
    out: Path = typer.Option(Path("dec26-addons"), "--out", help="Local folder for the Dec 26 add-on pages."),
) -> None:
    """Write the Dec 26 offline add-on pages (IFT desk, vintage replay, weather map, journal, glidepath, and the rest)."""
    from tsppredictor.dec26_pack import write_addon_pages

    written = write_addon_pages(out)
    typer.echo(f"Wrote {len(written)} files to {out} (nothing sent anywhere).")


@app.command("lookahead-leak")
def lookahead_leak(loc: int = typer.Option(400, help="Decision row whose future prices are poisoned.")) -> None:
    """Lookahead Leak Detector: mutate future prices and assert past feature rows do not change."""
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.dec26_pack import lookahead_leak_detector
    from tsppredictor.features.pipeline import build_features

    snap = load_snapshot()
    prices = snap.daily[["G", "F", "C", "S", "I"]]

    def features_fn(px):
        return build_features(px, snap.h15, snap.bls, snap.gpr_daily, snap.events)

    result = lookahead_leak_detector(features_fn, prices, loc=loc)
    typer.echo(json.dumps(result, indent=2))
    if not result["ok"]:
        raise typer.Exit(code=1)


@app.command("dec24-addons")
def dec24_addons(
    out: Path = typer.Option(Path("dec24-addons"), "--out", help="Local folder for the add-on pages."),
    year: int = typer.Option(2026, "--year"),
) -> None:
    """Write the Dec 24 add-on pages offline."""
    from tsppredictor import dec24_pack as d
    from tsppredictor.data.snapshot import load_snapshot
    from tsppredictor.features.pipeline import build_features

    snap = load_snapshot()
    prices = snap.daily[["G", "F", "C", "S", "I"]]
    features = build_features(prices, snap.h15, snap.bls, snap.gpr_daily, snap.events)
    out.mkdir(parents=True, exist_ok=True)
    pages = {
        "regime-flashcards.html": d.regime_flashcards(prices, features),
        "ift-budget-calendar.html": d.ift_budget_calendar_wall(year),
        "fund-correlation.html": d.fund_correlation_explorer(prices),
        "vintage-diff.html": _vintage_diff_page(snap),
    }
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    typer.echo(f"Wrote {len(pages)} files to {out} (nothing sent anywhere).")


def _vintage_diff_page(snap) -> str:
    from tsppredictor.connectors.alfred import load_cached_first_print
    from tsppredictor.dec24_pack import _page, vintage_diff_viewer

    revised = snap.bls.rename(columns={"cpi_u_sa": "value"})[["month", "value"]].dropna()
    cached = load_cached_first_print().get("CPIAUCSL")
    if cached is None or cached.empty:
        return _page(
            "Macro Release Vintage Diff Viewer",
            "<p>No cached ALFRED first prints. Set FRED_API_KEY and run "
            "<code>tsp update --alfred --skip-tsp</code> before comparing revisions.</p>",
            "Unavailable first-print data is not treated as a zero revision.",
        )
    first = cached.rename(columns={"value": "value"})[["month", "value"]].dropna()
    return vintage_diff_viewer(revised, first)


@app.command("jan01-addons")
def jan01_addons(
    out: Path = typer.Option(Path("jan01-addons"), "--out", help="Local folder for Jan 1 add-on outputs."),
    as_of: str = typer.Option("2027-01-01", "--as-of", help="Reference date for reconciliation and validation."),
) -> None:
    """Write the Jan 1 add-on pages and HUD reconciliation packet offline (nothing sent)."""
    from tsppredictor import jan01_pack as j
    from tsppredictor.data.snapshot import load_snapshot

    snap = load_snapshot()
    raw_prices = snap.daily[["G", "F", "C", "S", "I"]]
    prices = raw_prices.dropna()
    out.mkdir(parents=True, exist_ok=True)
    # Validate the raw rows so missing or non-finite prices are reported instead of dropped.
    validation = j.validate_share_price_monotonic_dates(raw_prices, as_of=as_of)
    corr_map = j.fund_correlation_weather_map(prices, window=min(63, max(10, len(prices) - 2)))
    museum = j.retired_lifecycle_fund_museum()
    packet = j.export_hud_reconciliation_packet(
        f"cli-{as_of}",
        model_summary={"rows": validation["rows"], "valid": validation["valid"]},
        gate_result=validation.get("freshness_gate"),
        as_of=as_of,
    )
    (out / "correlation-weather-map.html").write_text(corr_map["html"], encoding="utf-8")
    (out / "retired-l-fund-museum.html").write_text(museum["html"], encoding="utf-8")
    (out / "hud-reconciliation-packet.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")
    typer.echo(f"Wrote {len(list(out.iterdir()))} Jan 1 add-on files to {out} (read-only, nothing sent).")
