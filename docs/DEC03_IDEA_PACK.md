# Dec 3, 2026 idea pack: TSP Predictor

Built on branch grok/dec03-idea-pack. New code is in `tsppredictor/dec03_pack.py` and `tsppredictor/connectors/dec03.py`. Tests: `tests/test_dec03_pack.py`, which uses the bundled real snapshot where it can. Bench: `python scripts/bench_dec03.py`. Educational only, not advice. Every connector is off unless called with enabled=True, and keys come from the environment only. On the real event file, all 65 category/fund rows have fewer than 10 events, so every row is flagged small.

## 10 improvements

| # | Idea | Where it lives |
|---|---|---|
| 1 | Ensemble Module Tests | `tests/test_dec03_pack.py`: chosen_index ties and no-majority fallback, average_probabilities shape mismatch and missing model, policy_over_folds with an unlisted I Fund |
| 2 | Studies Module Tests | `tests/test_dec03_pack.py`: fan_chart(n_boot=300, seed=0) is repeatable; missed_best_days locked on a toy fixture |
| 3 | Macro Download Scorecard | `macro_fetch_status(cache_dir)`: source, files, modified date (ET) and row counts |
| 4 | Discontinued Series Alarm | `stale_fred_series()` with per-series normal lags (`NORMAL_LAG_DAYS`) |
| 5 | Transfer Count on the Page | `ift_budget_line()` |
| 6 | GMM Seed Stability | `gmm_seed_agreement()` |
| 7 | Fold Leak Assertion | `fold_leak_check()` |
| 8 | First-Print Replay Instructions | `alfred_setup_hint()`; `vintage_replay.replay()` now returns `setup_hint` when the cache is missing |
| 9 | 63-Day Calibration View | `calibration_by_horizon()` (21 and 63 sessions) |
| 10 | Release Context in the IFT Diary | `diary_release_rows()` |

## 10 functions to add

| # | Idea | Where it lives |
|---|---|---|
| 1 | ensemble_tie_report | `ensemble_tie_report` |
| 2 | event_sample_sizes | `event_sample_sizes` |
| 3 | macro_fetch_status | `macro_fetch_status` |
| 4 | stale_fred_series | `stale_fred_series` |
| 5 | ift_budget_line | `ift_budget_line` |
| 6 | gmm_seed_agreement | `gmm_seed_agreement` |
| 7 | fold_leak_check | `fold_leak_check` |
| 8 | alfred_setup_hint | `alfred_setup_hint` |
| 9 | calibration_by_horizon | `calibration_by_horizon` |
| 10 | diary_release_rows | `diary_release_rows` |

## 10 add-on programs

| # | Idea | Where it lives |
|---|---|---|
| 1 | Sit-Out Penalty Explorer | `sit_out_page()` |
| 2 | Wrong-Call Cost Calculator | `wrong_call_page()` |
| 3 | Lifecycle Fund X-Ray Page | `l_fund_xray_page()` |
| 4 | G Against F Duel Chart | `g_vs_f_page()` |
| 5 | Stress Window Gallery | `stress_gallery()` |
| 6 | Seasonality Calendar Heatmap | `seasonality_heatmap()` (cells greyed when n < 15) |
| 7 | Fan Chart Viewer | `fan_chart_page()` (prints the seed and repetitions) |
| 8 | Transfer Limit Cost Explainer | `scarcity_explainer()` |
| 9 | Geopolitical Spike Study Page | `gpr_spike_page()` |
| 10 | Monthly IFT Sheet | `ift_month_sheet()` (personal diary only) |

## 10 connectors/plugins

| # | Idea | Where it lives |
|---|---|---|
| 1 | Geopolitical Risk Index Download | `SPECS['gpr_index']` |
| 2 | CBOE VIX Term Structure | `SPECS['cboe_vix_term']` + `parse_cboe_csv()` + `term_structure_flag()` |
| 3 | French International Factors | `SPECS['french_international']` |
| 4 | Stooq Price CSV | `SPECS['stooq']` + `parse_stooq_csv()` (symbol validated; labelled outside evidence) |
| 5 | Atlanta Fed GDPNow | `SPECS['gdpnow']` + `dated_feature()` (no look-ahead) |
| 6 | Cleveland Fed Inflation Nowcast | `SPECS['cleveland_nowcast']` |
| 7 | Philadelphia Fed SPF | `SPECS['philly_spf']` (labelled outside view) |
| 8 | OECD Composite Leading Indicators | `SPECS['oecd_cli']` |
| 9 | Quarto Render | `SPECS['quarto_render']` (local; pdf or html only; off by default) |
| 10 | OPM Pay Calendar | `SPECS['opm_pay_calendar']` + `pay_dates_biweekly()` |
