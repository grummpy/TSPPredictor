# Dec 31, 2026 Daily Idea Pack — TSP Predictor

Implements all 40 items from the Dec 31, 2026 Daily Idea Pack for `grummpy/TSPPredictor` on branch `dec31-idea-pack-tsp` (branched from `main`).

## Architecture & Conflict Avoidance
Open PRs #28 (`cursor/dec26-tsp-idea-pack-72da`) and #29 (`dec28-idea-pack-s4`) modify existing core modules (`build.py`, `daily_lab.py`, `journal_insights.py`, `provenance.py`, `vintage_replay.py`, `cli.py`).
To keep merge conflicts minimal:
- Items 1–30 live in `tsppredictor/dec31_pack.py`.
- Items 31–40 live in `tsppredictor/connectors/dec31.py`.
- CLI wiring appends a dedicated `tsp dec31` subcommand group at the end of `tsppredictor/cli.py`.
- Tests live in `tests/test_dec31_pack.py`.

## Implemented Items

### Improvements (1–10)
1. **Evidence Sentence Source Links**: `link_evidence_sentences`, `render_linked_evidence_html`
2. **Stale-Series Snooze With Reason**: `snooze_stale_alarm`, `load_active_snoozes`, `filter_stale_alarms_with_snooze`
3. **Seed Stability Band on Charts**: `seed_stability_band_svg`, `seed_stability_band_chart_html`
4. **Transfer Budget Calendar Strip**: `transfer_budget_calendar_strip`, `render_transfer_budget_strip_html`
5. **Month-End Reasons Grouped**: `classify_reason_driver`, `group_month_end_reasons`, `render_grouped_reasons_html`
6. **Projected-Date Tooltips**: `projected_date_tooltip`, `render_date_badge_html`
7. **Macro Scorecard Weight Disclosure**: `macro_scorecard_with_weights`, `render_macro_scorecard_html`
8. **Trial Count in Every Report Footer**: `report_footer`, `inject_trial_count_footer`
9. **Fold Leakage Report Export**: `export_fold_leak_report`
10. **Release List Freshness Diff**: `release_list_freshness_diff`

### Functions (11–20)
11. `explain_signal_change(date_a, date_b)`
12. `list_stale_series(max_age_days)`
13. `seed_band_series(fund, n)`
14. `next_ift_window(as_of)`
15. `macro_weight_table()`
16. `count_trials(study_id)` (with `record_trial`)
17. `fold_leak_report(study_id)`
18. `month_end_reason_summary(ym)`
19. `compare_fund_signals(a, b, window)`
20. `calibration_curve(fund)`

### Add-ons (21–30)
21. **Signal Explainer Notebook**: `generate_signal_explainer_notebook`
22. **IFT Paper-Trade Diary**: `log_paper_ift`, `grade_paper_ifts`
23. **Rolling Beta Dashboard**: `compute_rolling_beta`, `render_rolling_beta_dashboard_html`
24. **FOMC Day Volatility Lens**: `fomc_day_volatility_lens`, `render_fomc_lens_html`
25. **Retirement Glide Path Viewer**: `retirement_glide_path_comparison`, `render_glide_path_html`
26. **Agency Match Checker**: `check_agency_match`
27. **Weekly Signal Digest (Local File)**: `write_weekly_signal_digest`
28. **Study Comparison Board**: `compare_studies_board`, `render_study_comparison_html`
29. **Seed Sweep Runner (CPU-only)**: `run_seed_sweep`
30. **Model Card Generator**: `generate_model_card`

### Connectors (31–40 — Offline-first, No Paid Keys Required)
31. **ALFRED Vintage Data Reader**: `read_alfred_vintage` (strict `realtime_start <= as_of` point-in-time filtering)
32. **Stooq Index CSV Reader**: `read_stooq_csv`
33. **Nasdaq Data Link Adapter**: `read_nasdaq_data_link` (optional `NASDAQ_DATA_LINK_API_KEY`)
34. **FOMC Statement Fetcher**: `fetch_fomc_statements`
35. **Treasury Yield Curve Daily XML Reader**: `read_treasury_yield_curve_xml`
36. **ICE BofA Index Series via FRED**: `read_ice_bofa_fred_series`
37. **MSCI EAFE ETF Proxy Reader**: `read_msci_eafe_proxy`
38. **SEC EDGAR Earnings Calendar**: `read_sec_edgar_earnings_calendar`
39. **Google Sheets Export Bridge**: `build_google_sheets_payload`, `export_google_sheets_bridge`
40. **Decker HUD Signal Card Feed**: `build_decker_hud_signal_card`

## Lookahead & Safety Guarantees
- All signal, calibration, seed-band, and paper-trade grading calculations are strictly causal or purged by the forecast horizon.
- All connectors default to `enabled=False` (offline mode) and require zero paid API keys to pass tests.
- Educational TSP decision support only — not financial advice.
