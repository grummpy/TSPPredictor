# Dec 14, 2026 idea pack: TSP Predictor (section D)

Built on branch `grok/dec14-tsp-idea-pack`, stacked on PR #24 (`grok/dec13-tsp-idea-pack`, itself on #22 and #21). Merge #21, #22, #24, then this.

| What | Where |
|---|---|
| New code | `tsppredictor/dec14_pack.py` (offline, no network) |
| Changed | `models/ml.py` (the refit schedule moved into `retrain_start_points()`, same logic, now reusable), `report/templates/reflection.html.j2` (disclosure), `report/static/app.js` (hash deep links), `app.css` |
| CLI | `tsp calendar-effects`, `baseline`, `rebalance-what-if`, `withdrawal-sandbox`, `match-check`, `deep-links`, `news-countdown`, `journal-streaks`, `fold-visualizer`, `ha-tile`, `dec14-addons` |
| Tests | `tests/test_dec14_pack.py` (real snapshot; toy prices only where a hand calculation is the point; journal rows, diary rows and news caches are fictional; no network) |

Educational only, not advice. No TSP login, no money, nothing sent, no invented data. The match rule is quoted from 5 CFR 1600.19 (eCFR, checked 2026-12-14). Salary and withdrawal numbers on the generated pages are labelled examples.

**Totals: 40 ideas. 15 built, 25 skipped** (23 duplicates of main or open PRs #21, #22, #24; 2 not buildable as specified).

## Improvements (8 built, 2 duplicates)

| # | Idea | Status | Where |
|---|---|---|---|
| I1 | Vintage Replay Compare Slider | duplicate | `daily_lab.vintage_diff()`, Dec 13 `tsp vintage-at` and `replay_reel()` slider |
| I2 | Reflection "Why this is not a forecast" | built | `why_not_forecast_html()`, a keyboard-friendly <details> under the card title (the test checks the template holds the exact text) |
| I3 | Journal Insight Streaks | built | `journal_streaks()`, `tsp journal-streaks` (month streak and right-call run; unclear and too_early skipped; "a habit, not skill") |
| I4 | Calendar Effects Table Sorting | built | `calendar_effects_rows()`, `tsp calendar-effects --sort n --asc` (missing values last, stable ties, thin cells flagged, multiple-testing warning kept) |
| I5 | Walk-Forward Fold Visualizer | built | `fold_visualizer_svg()`, `tsp fold-visualizer`; uses the real refit schedule via `retrain_start_points()` (test proves it equals what `walk_forward_models()` does) |
| I6 | Freshness Banner Color Scale | built | `freshness_level()`: fresh up to half the limit, aging to the limit, stale beyond; text label and symbol as well as colour; unknown is never fresh |
| I7 | Provenance Hash Footer on Every Chart | built | `chart_footer()`, `with_provenance_footer()`; recomputes the file hash, reports verified, HASH MISMATCH, not in MANIFEST or not present |
| I8 | IFT Counter Mini-Gauge | duplicate | the Transfer budget card already has the pip meter (`#ift-meter`), plus `dec03.ift_budget_line()` |
| I9 | Baseline Selector (C, L 2050, G, 60/40 + custom) | built | `baseline_wealth()`, `baseline_selector()`, `tsp baseline`; common start date, custom weights validated, reset rule selectable |
| I10 | Cached-News Expiry Countdown | built | `news_expiry_countdown()`, `tsp news-countdown`; reads the 48 hour and 21 day limits from `reflection.py` |

## Functions (2 built, 8 duplicates)

| # | Idea | Status | Where |
|---|---|---|---|
| F1 | Transfer Journal Reason Tags | duplicate | `journal.journal_tags()` and `--tags`, Dec 2 `journal_tag_report()`, Dec 7 tag cloud, Dec 10 hit rate by tag |
| F2 | Lifecycle Fund Glide Viewer | duplicate, and still needs data | `dec01.lifecycle_glide_compare()`, `dec03.l_fund_xray_page()`, `dec09.l_fund_glide_overlay()`. A true allocation glide path needs the L Fund allocation tables, which are not in the repo; not inventing them |
| F3 | Contribution-vs-Limit Pacing Chart | duplicate | `dec01.contribution_pace()`, `payday_planner()` |
| F4 | Drawdown Anatomy Page | duplicate | `dec08.drawdown_table()`, `dec01.drawdown_recovery_sessions()`, Dec 13 `drawdown_overlay_svg()` |
| F5 | Rebalance-What-If | built | `rebalance_what_if()`, `tsp rebalance-what-if`: drift versus monthly, quarterly, annual resets on real prices; counts events; no advice |
| F6 | Rolling Sharpe vs Baselines | built | `rolling_sharpe_vs_baselines()` extends Dec 13 `rolling_sharpe_view()` (G only) to C, L 2050, 60/40 and to any strategy wealth series |
| F7 | Event Study Pack Browser | duplicate | `dec09.event_study_browser()` |
| F8 | Printable One-Page Quarterly Review | duplicate | `dec09.quarterly_review_pdf()`, `dec08.print_view()` |
| F9 | Regime Label Change Log | duplicate | `dec10.regime_history()`, `dec02.regime_strip()` |
| F10 | Monthly TSP.gov Return Reconciler | duplicate | snapshot validation already reconciles the monthly returns with daily prices from 2003-07 (`data/snapshot.py`, `recon_*` stats, fails above 0.01 pp). Measured while checking: 280 months x 5 funds, worst gap 0.005 pp |

## Add-on programs (3 built, 7 skipped)

| # | Idea | Status | Where |
|---|---|---|---|
| A1 | TSP Statement Parser Companion | skipped: no real format | No real TSP statement (a personal PDF) is in the repo, so a parser would be guesswork; needs a redacted sample from you |
| A2 | Beneficiary Date Reminder | duplicate | `dec08.beneficiary_reminder()` |
| A3 | Fund Fee Drag Calculator | duplicate | `dec08.fee_drag_note()` (takes your expense ratio; none hard-coded) |
| A4 | Retirement Withdrawal Sandbox | built | `withdrawal_sandbox()`, `withdrawal_sweep()`, `tsp withdrawal-sandbox`: replays real monthly TSP returns, whole cents, never bridges a missing month; counts paths, never probabilities; no tax or TSP withdrawal rules |
| A5 | Match Optimizer Checker | built | `match_check()`, `tsp match-check`: 1% automatic plus 100% of the first 3% and 50% of the next 2% (5 CFR 1600.19); BRS timing; CSRS none; flags the annual limit |
| A6 | Roth vs Traditional Illustrator | duplicate | `dec04.roth_split_explorer()` |
| A7 | Inflation Overlay | duplicate | `dec01.real_return_lens()` |
| A8 | Weekly Email-to-Self Digest (local) | duplicate | `dec01.reflection_digest_draft()` (a local DRAFT file, never sent) |
| A9 | Backtest Reproducibility Zipper | duplicate | `dec02.notebook_bundle()`, `reproduction_receipt()`, `tsp reproduce` |
| A10 | Learning Glossary Pop-ups | built | `glossary_tooltips()`: first use of each Dec 8 glossary term becomes a focusable <abbr>; links, headings, code and attributes untouched; applied to the Dec 14 pages |

## Connectors and plugins (2 built, 8 skipped). Both are local files only; no network.

| # | Idea | Status | Where |
|---|---|---|---|
| C1 | FRED macro series | duplicate | Dec 9 FRED bulk puller, `ingest_macro`, Dec 13 `fred_md` |
| C2 | BLS CPI feed | duplicate | Dec 2 `bls_v2`, `bls_preview`, Dec 13 `bls_jolts` |
| C3 | Treasury yield curve | duplicate | Dec 9 `yield_curve_snapshot()`, `connectors/h15.py` |
| C4 | Federal Reserve calendar | duplicate | `dec01.parse_fomc_ics()`, Dec 2 `fomc_statements` |
| C5 | Decker HUD TSP KPI bridge | skipped: no endpoint | The HUD has no read-only research endpoint; `dec07_09.hud_payload()` stays a stub. A bridge needs a HUD-side change in another repo |
| C6 | Master Chief deep link | built (this side) | `deep_links()`, `tsp deep-links`, and hash routing in `app.js` so `http://127.0.0.1:8765/#scoreboard` opens that section. Loopback hosts only; unknown hashes ignored. The Master Chief side is not changed |
| C7 | iCal export of IFT dates | duplicate | `dec07_09.transfer_window_items()` + `dec08.ics_calendar()`, `rebalance_reminders()` |
| C8 | Obsidian note export | duplicate | `connectors/exports.export_obsidian()`, `dec09.obsidian_export_check()` |
| C9 | CSV export for Excel | duplicate | `dec04.ift_history_csv()`, `dec01.write_xlsx()` |
| C10 | Home Assistant dashboard tile | built | `ha_tile()`, `ha_sensor_yaml()`, `tsp ha-tile`: freshness, transfers used this month from your own diary, reset date. No balances. You copy the files yourself. Not tested against a live Home Assistant |
