# Dec 10, 2026 idea pack: TSP Predictor (section 4)

Built on branch `grok/dec10-tsp-idea-pack`, stacked on PR #21 (`grok/dec07-09-tsp-idea-pack`) so the two do not conflict. Merge #21 first.

| What | Where |
|---|---|
| New code | `tsppredictor/dec10_pack.py` |
| CLI | `tsp journal-score [ID --result right/wrong/unclear]`, `tsp cutoff`, `tsp ci-report`, `tsp rule-text ID`, `tsp dec10-addons` |
| Tests | `tests/test_dec10_pack.py` (bundled real snapshot for prices, calendar, rule texts and retired L funds; journal entries and today/scoreboard values are fictional; no network) |

Educational only, not advice. Nothing in this pack makes a network call, reads a TSP account, or sends anything. No new connectors were added (all ten in the pack already exist), so nothing new can switch on by itself. The Nova briefing is a JSON script file with `"send": false`; it leaves out the hypothetical balance.

**Totals: 40 ideas. 18 built, 0 stubs, 22 skipped as duplicates** (already in `main` or in open PR #21).

## Improvements

| # | Idea | Status | Where |
|---|---|---|---|
| I1 | Journal Entry Outcome Reminder | built | `outcome_reminders()`, `mark_scored()` (append-only `data/user/journal_scores.jsonl`; never edits the journal), `tsp journal-score` |
| I2 | Deflated Sharpe Explainer Tooltip | built | `deflated_sharpe_explainer()`, `deflated_sharpe_tooltip()` (plain words for the 0.95 bar in `verdict()`) |
| I3 | Regime Label Confidence | duplicate | PR #21: `dec09_pack.regime_label_confidence()` |
| I4 | Transfer Budget Month-Reset Note | duplicate | `dec04.next_ift_reset()` + `dec03.ift_budget_line()` (same call as Dec 9 I3) |
| I5 | Stale Macro Series Sorting | built | `stale_alarm_oldest_first()` over `dec04.macro_staleness_table()` |
| I6 | Benchmark Switch Footnote | duplicate | PR #21: `dec08_pack.benchmark_change_marker()`; `dec01.i_benchmark_label()`; README I Fund note |
| I7 | Vintage Replay Compare | duplicate | `daily_lab.vintage_diff(rows, earlier, later)` |
| I8 | Snapshot MANIFEST Verify on Build | duplicate | `load_snapshot()` raises on any hash mismatch before `run_build()` does anything |
| I9 | Small-Sample Headline Color | built | `verdict_css_class()` (neutral below 10), `small_sample_headline_html()` |
| I10 | Reflection News Source Filter | built | `filter_news_rows(context, ["fed"])` / `["bls"]` |

## Functions

| # | Idea | Status | Where |
|---|---|---|---|
| F1 | ift_remaining_moves(date) | duplicate | `TransferBook.used()` + `dec03.ift_budget_line()` (same as Dec 8 F6) |
| F2 | noon_cutoff_countdown() | built | uses `TSPCalendar.posting_date()`; `tsp cutoff` |
| F3 | bootstrap_ci_report() | built | reads `today.json` `versus`; `tsp ci-report` |
| F4 | regime_history(n) | built | last n runs with session counts (works for rule or GMM labels) |
| F5 | journal_score_summary() | built | hit rate by tag, small-sample flag |
| F6 | snapshot_age_by_series() | duplicate | `dec04.macro_staleness_table()` |
| F7 | rule_text_lookup(id) | built | model rule docstrings or `data/snapshot/rules/*.txt`; `tsp rule-text` |
| F8 | lfund_retired_note() | built | first/last month from the bundled retired-L file (no hard-coded dates) |
| F9 | purged_label_audit() | duplicate | `dec03.fold_leak_check()` + `dec04.leak_gate()` |
| F10 | macro_vintage_gap() | duplicate | `evidence.vintage_gap_report()` + `dec02.vintage_gap_sentence()` |

## Add-on programs

| # | Idea | Status | Where |
|---|---|---|---|
| A1-A4 | Contribution Pace Glance, Annual Review Packet, Election Reset Reminder, Year-End Check (sibling repos) | built (4) | `sibling_tool_chips()`, `sibling_tools_page()`: links plus date-only chips; reads no balances |
| A5 | Journal Calibration Chart | built | `journal_brier()`, `journal_calibration_chart()` (SVG + Brier score) |
| A6 | Rule Backtest Gallery | built | `rule_backtest_gallery(scoreboard)` |
| A7 | Event Study Browser | duplicate | PR #21: `dec09_pack.event_study_browser()` |
| A8 | Offline PDF Export | duplicate | PR #21: `export_today_card()`, `quarterly_review_pdf()` |
| A9 | Nova Voice Briefing | built | `nova_briefing()` writes a script file only (`send: false`) |
| A10 | Decker HUD Handoff Card | duplicate | PR #21 stub `connectors/dec07_09.hud_payload()`; still waiting on a read-only HUD endpoint |

## Connectors / plugins

All ten already exist and are off until configured: FRED (`ingest_macro.fetch_fred`, PR #21 FRED bulk puller), Fama-French (`fetch_fama_french`), Shiller (`fetch_shiller`), MLflow (`connectors/tracking.py`), Evidence.dev (`exports.export_evidence_project`), Obsidian (`exports.export_obsidian`), Logseq (PR #21 `logseq_export`), whylogs (`connectors/profiling.py`), Pointblank (`connectors/validation.py`), LocalSend (`connectors/localsend.py`). **10 duplicates.**
