# Dec 7, 8 and 9, 2026 idea packs: TSP Predictor

Built on branch `grok/dec07-09-tsp-idea-pack`, on top of `main` (Dec 4 pack merged).

| What | Where |
|---|---|
| New code | `tsppredictor/dec07_pack.py`, `dec08_pack.py`, `dec09_pack.py`, `tsppredictor/connectors/dec07_09.py` |
| CLI | `tsp update --dry-run`, `tsp check --max-age-days` (stale-data gate), `tsp journal-resolve`, `tsp lesson`, `tsp localsend-device`, `tsp export localsend --host <saved name>`, `tsp dec07-09-addons` |
| Tests | `tests/test_dec07_pack.py`, `test_dec08_pack.py`, `test_dec09_pack.py`, `test_connectors_dec07_09.py` (real bundled snapshot where possible; no network) |

Educational only, not advice. Every network connector is off unless called with `enabled=True`. Keys and passwords come from the environment only. A missing key returns "not configured: set X" instead of failing. Pulls are cached in `data/cache/connectors/` (gitignored), and a failed pull falls back to the last good copy marked stale.

**Totals: 120 ideas. 82 built, 2 stubs, 36 skipped as duplicates** (already in `main`, or the same idea on another of these three days).

## Behavior changes to review

- `tsp check` now refuses to report a signal when share prices are more than 7 Eastern days old. It writes `alert.json` with `stale: true` and no fund, and leaves `last_signal.json` untouched. `--max-age-days` changes the limit. On the bundled Oct 5 snapshot, `tsp check` says "no signal" until `tsp update` and `tsp build` run.
- `tsp export localsend --host` also accepts a saved device name. `--port` defaults to the saved port.

## Dec 7

| # | Idea | Status | Where |
|---|---|---|---|
| I1 | Journal Conflict Side-by-Side | built | `conflict_side_by_side()`, `resolve_conflicts()`, `tsp journal-resolve FILE --take id` (others keep local; backup first) |
| I2 | Journal Tag Cloud | built | `tag_cloud_html()` |
| I3 | Provenance Badge in Header | duplicate | already in the header (`#provenance-badge`, `write_provenance_badge`) |
| I4 | Reproduce Old Report Button | duplicate | `tsp reproduce` + `reproduction_receipt()`; a browser button would need a write endpoint on the read-only server |
| I5 | First-Print Data Indicator | built | `vintage_labels(first_print_status())` |
| I6 | Pointblank Report Link | built | `pointblank_report_html()` writes `data-validation.html` and a footer link |
| I7 | News Source Health Panel | built | `news_health_panel()` (fresh / stale / failing) |
| I8 | Quarter-Close Benchmark Note | built | `benchmark_quarter_note()` |
| I9 | LocalSend Named Devices | built | `save_localsend_device()`, `tsp localsend-device` |
| I10 | Journal Backup Retention | built | `prune_journal_backups(keep=20)`: dry run unless `apply=True` |
| F1 | journal_conflicts() | built | no writes |
| F2 | journal_by_tag() | duplicate | `journal.filter_by_tag()` |
| F3 | manifest_verify_report() | duplicate | `verify_build_manifest()` + `dec02.mismatch_names()` |
| F4 | reproduce_report() | duplicate | `provenance.reproduce()` / `compare_builds()` |
| F5 | first_print_status() | built | |
| F6 | price_validation_summary() | duplicate | `dec02.price_guard_summary()` + `validate_prices()` |
| F7 | news_source_health() | duplicate | `dec01.feed_health()` |
| F8 | benchmark_snapshot_view(as_of) | duplicate | `reflection.benchmark_snapshot(monthly, as_of)` |
| F9 | localsend_targets() | built | |
| F10 | journal_confidence_calibration() | duplicate | `journal_insights.confidence_calibration()` |
| A1 | Monthly Decision Review Ritual | built | `monthly_ritual_page()`, `tsp lesson` (append-only) |
| A2 | Hindsight Scorecard | duplicate | `with_outcomes()` + `monthly_review()` + calibration card |
| A3 | Report Archive Browser | built | `archive_build()`, `archive_index()`, `archive_browser_page()` |
| A4 | First-Print vs Revised CPI Viewer | built | `first_print_vs_revised()` (says how to enable it when there's no ALFRED cache) |
| A5 | Data Quality Dashboard | built | `data_quality_dashboard()` |
| A6 | TSP Rule Text Diff Watcher | built | `watch_rule_snapshots()` against `data/snapshot/rules` |
| A7 | IFT Count Tracker | duplicate | `ift_month_summary()`, `dec03.ift_month_sheet()`, `ift_budget_line()` |
| A8 | Paycheck Contribution Planner | built | `contribution_change_per_paycheck()` (integer cents; flags the annual limit) |
| A9 | Retirement Date Countdown | built | `retirement_countdown()` |
| A10 | Fund Correlation Explorer | built | `fund_correlation_matrix()`, `correlation_explorer_page()` (I post-2024 only) |
| C1-C5 | Bogleheads, FedSmith, Regulations.gov, FRTIB meetings, Federal News Network | built | `connectors/dec07_09.py` (opinion and news labelled context only) |
| C6, C10 | Koofr / Nextcloud WebDAV | built | `webdav_put()` / `webdav_get()` (https only, credentials from env) |
| C7, C8 | Logseq / GnuCash CSV | built | `logseq_export()`, `gnucash_csv()` |
| C9 | Google Sheets read-only export | **stub** | `sheets_payload()`: needs a Google OAuth decision |

## Dec 8

| # | Idea | Status | Where |
|---|---|---|---|
| I1 | Window Count Disclosure | duplicate | reflection already shows "wins of N windows" and the 40-window minimum |
| I2 | Benchmark Change Marker | built | `benchmark_change_marker(dates)` |
| I3 | Historical Price Age Hover | built | `price_age_title()` |
| I4 | Build Time Estimate | built | `build_time_note(meta)` |
| I5 | Headline Topic Legend | built | `topic_legend()` |
| I6 | Baseline Below Notice Style | built | `below_baseline_notice()` (role=alert, bold, bordered) |
| I7 | Monthly Table Source Link | built | `monthly_source_links()` |
| I8 | Reflection Card Print View | built | `print_view()` |
| I9 | Snapshot Folder Integrity Hash | built | `snapshot_hash()`, `snapshot_footer()` |
| I10 | Update Dry Run | built | `tsp update --dry-run` (`update_plan()`; fetches nothing) |
| F1 | window_counts() | built | every fund pair, same anchors as the reflection |
| F2 | price_age_days() | built | Eastern calendar |
| F3 | snapshot_hash() | built | |
| F4 | baseline_gap(model) | built | with sample size |
| F5 | headline_topic_counts() | built | |
| F6 | transfer_budget_left(month) | duplicate | `TransferBook.used()` + `dec03.ift_budget_line()` |
| F7 | what_if_hold(fund, start) | built | |
| F8 | drawdown_table() | built | real share prices; reuses `drawdown_recovery_sessions()` |
| F9 | fee_drag_note() | built | no hard-coded TSP expense ratios |
| F10 | export_today_card() | built | dependency-free one-page PDF |
| A1 | Plain-English Glossary Page | built | `glossary_page()` |
| A2 | Rebalance Reminder Page | built | `rebalance_reminders(dates)` makes an .ics file |
| A3 | Contribution Limit Tracker | duplicate | `dec01.contribution_pace()` / `payday_planner()` |
| A4 | Catch-Up Eligibility Note | built | 2026 figures from tsp.gov ($8,000; $11,250 at 60-63; Roth-only over $150,000) |
| A5 | Loan and Withdrawal Rules Explainer | built | official links |
| A6 | Beneficiary Review Reminder | built | yearly .ics |
| A7 | Fund Fact Sheet Shelf | built | indexes PDFs you saved; downloads nothing |
| A8 | Spouse View Page | built | read only, no balances |
| A9 | Retirement Age Rules Page | built | FERS MRA table + `minimum_retirement_age()` |
| A10 | Decision Log Prompt | built | `prompted_entry()` refuses an entry with no reason |
| C1 | Treasury yields (FRED) | duplicate | `connectors/h15.py`, `dec04.fed_h15`, and the Dec 9 FRED bulk puller |
| C2 | BLS release calendar | duplicate | `data/release_calendar.py` |
| C3 | Federal Reserve calendar | duplicate | `dec01.parse_fomc_ics()` |
| C4 | BEA GDP releases | built | BEA calendar ICS, GDP only |
| C5, C6 | FRTIB news, OPM retirement news | built | Federal Register RSS |
| C7 | Stooq CSV | duplicate | `dec03.parse_stooq_csv()` |
| C8 | iCloud Calendar (ICS export) | built | `release_dates_ics()` |
| C9 | Apple Reminders (manual) | built | `reminders_applescript()`: a script you run yourself |
| C10 | GitHub Actions status | built | optional `GITHUB_TOKEN` |

## Dec 9

| # | Idea | Status | Where |
|---|---|---|---|
| I1 | Scoreboard Footnote | built | `scoreboard_footnote()` |
| I2 | Fold-Length Disclosure | built | `fold_lengths()`, `fold_disclosure()` |
| I3 | IFT Counter Preview | duplicate | `dec04.next_ift_reset()` + `ift_budget_line()` |
| I4 | Regime Label Confidence | built | `regime_label_confidence()` (same yearly refits; no future rows) |
| I5 | Ensemble Weight History | built | `ensemble_weight_history()` |
| I6 | Vintage Replay Speed Mode | built | `cached_replay()`, keyed by manifest + first-print data |
| I7 | Journal Search | built | `search_journal()` |
| I8 | Provenance Tooltip | built | `source_tier_tooltip()` |
| I9 | Release Calendar Next-Event Chip | duplicate | `dec02.releases_card()` |
| I10 | README Honesty Checklist Test | built | `test_readme_honesty_checklist` (6 required phrases) |
| F1 | fold_stability_score() | built | |
| F2 | drawdown_recovery_table() | duplicate | `dec01.drawdown_recovery_sessions()` + Dec 8 `drawdown_table()` |
| F3 | fund_correlation_matrix() | duplicate | same function as Dec 7 A10 |
| F4 | rolling_hit_rate() | built | |
| F5 | lag_sensitivity_sweep() | duplicate | `evidence.lag_sensitivity()` / `lag_cost_table()` |
| F6 | calibration_curve() | duplicate | `honesty.reliability()` |
| F7 | snapshot_age_gate() | built | wired into `tsp check` |
| F8 | reflection_digest() | duplicate | `dec01.reflection_digest_draft()` |
| F9 | transfer_cost_of_wrong() | duplicate | `studies.cost_of_being_wrong()` / `dec03.wrong_call_page()` |
| F10 | L_fund_glide_overlay() | built | retired L 2010/2020/2025 vs L Income, TSP monthly returns |
| A1 | One-Page Quarterly Review PDF | built | `quarterly_review_pdf()` |
| A2 | Glossary Page | duplicate | Dec 8 A1 |
| A3 | "Do Nothing" Baseline Explorer | built | `do_nothing_explorer()` |
| A4 | Retirement-Year L Fund Picker | built | `l_fund_for_year()` |
| A5 | Data Freshness Wall Poster | duplicate | `dec04.macro_freshness_board()` |
| A6 | Event Study Browser | built | `event_study_browser()` |
| A7 | Journal Timeline Viewer | built | `journal_timeline()` |
| A8 | What-If Contribution Calculator | duplicate | Dec 7 A8 |
| A9 | Spouse Handoff Summary | duplicate | Dec 8 A8 |
| A10 | Obsidian Export Checker | built | `obsidian_export_check()` |
| C1 | FRED bulk series puller | built | `FRED_API_KEY`, labelled exploration only (FRED terms bar model training) |
| C2 | Treasury yield curve CSV | built | no key; `yield_curve_snapshot()` |
| C3 | BLS release feed | duplicate | `release_calendar.py` |
| C4 | Fed FOMC calendar ICS | duplicate | `dec01.parse_fomc_ics()` |
| C5 | LocalSend share | duplicate | `connectors/localsend.py` |
| C6 | HUD retirement endpoint push | **stub** | `hud_payload()`: the HUD has no read-only research endpoint |
| C7 | Shiller CAPE refresher | duplicate | `ingest_macro.fetch_shiller()` |
| C8 | Obsidian vault writer | duplicate | `connectors/exports.export_obsidian()` |
| C9 | Apple Reminders for transfer windows | built | `transfer_window_items()` + the Dec 8 script writer |
| C10 | Frame/profiling export | duplicate | `connectors/frames.py`, `profiling.py` |
