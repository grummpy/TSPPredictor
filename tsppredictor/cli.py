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
) -> None:
    """Refresh TSP.gov files. Optional extras stay in the gitignored cache."""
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


@app.command()
def build() -> None:
    """Run the walk-forward models and write dist/."""
    from tsppredictor.build import run_build

    result = run_build()
    today = result["today"]
    typer.echo(f"data_as_of {result['meta']['data_as_of']} signal {today['fund']} stance {today['stance']}")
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
def check() -> None:
    """Compare today's signal with the last check and write dist/data/alert.json."""
    today_path = dist_dir() / "data" / "today.json"
    if not today_path.exists():
        typer.echo("No dist/data/today.json. Run tsp build first.")
        raise typer.Exit(code=1)
    today = json.loads(today_path.read_text())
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
    result = run_reproduce(reference, work_dir)
    typer.echo(json.dumps(result, indent=2))
    if not result["reproduced"]:
        raise typer.Exit(code=1)


@app.command("vintage-replay")
def vintage_replay() -> None:
    """Vintage Replay Lab: compare monthly rules on revised vs first-print macro data."""
    from tsppredictor.vintage_replay import replay

    typer.echo(json.dumps(replay(), indent=2))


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
    if tag:
        entries = filter_by_tag(entries, tag)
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
    host: str = typer.Option(..., "--host", help="Your other device's LAN address (private ranges only)."),
    port: int = typer.Option(53317, "--port"),
    https: bool = typer.Option(False, "--https", help="Use HTTPS (LocalSend's default encrypted mode)."),
) -> None:
    """Send the journal interchange file to your own device running LocalSend."""
    import tempfile

    from tsppredictor.connectors.localsend import send_file

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tsp-journal.json"
        try:
            export_journal(user_dir() / "journal.jsonl", path)
            typer.echo(json.dumps(send_file(path, host, port=port, https=https), indent=2))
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
