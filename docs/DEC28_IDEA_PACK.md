# Dec 28, 2026 Daily Idea Pack — Section 4: TSP Predictor

Built on branch `dec28-idea-pack-s4`. Educational decision support only, not financial advice. Every network or external-write connector stays OFF unless explicitly called with `enabled=True`, and API keys are read from environment variables only.

## 10 Improvement Recommendations

| # | Idea | Location |
|---|---|---|
| 1 | Vintage Replay Leakage Guard | `tsppredictor/vintage_replay.py::assert_no_vintage_leakage`, `VintageLeakageError` |
| 2 | IFT Cutoff Countdown Banner | `tsppredictor/dec28_pack.py::ift_cutoff_countdown_banner`, `tsppredictor/daily_lab.py::cutoff_countdown_banner`, `tsp build` |
| 3 | Volatility Regime Persistence Filter | `tsppredictor/models/regimes.py::apply_regime_persistence_filter` |
| 4 | Ensemble Disagreement Meter | `tsppredictor/models/ensemble.py::ensemble_disagreement_meter` |
| 5 | Journal Outcome Attribution | `tsppredictor/journal_insights.py::attribute_journal_outcomes` |
| 6 | H.15 Yield-Curve Interpolation Check | `tsppredictor/connectors/h15.py::check_yield_curve_interpolation` |
| 7 | Backtest Slippage & T+1 Audit | `tsppredictor/backtest/honesty.py::audit_backtest_t_plus_1_slippage` |
| 8 | Provenance Hash on Daily Reports | `tsppredictor/provenance.py::compute_dataset_sha256`, `stamp_report_provenance` |
| 9 | Small-Sample Regime Warning | `tsppredictor/models/diagnostics.py::regime_win_rate_with_sample_warning` |
| 10 | CLI Dry-Run Diff Preview | `tsppredictor/cli.py` (`tsp build --diff`), `tsppredictor/dec28_pack.py::dry_run_allocation_diff` |

## 10 Functions to Add (`tsppredictor/dec28_pack.py`)

1. `remaining_ifts_this_month(as_of)`
2. `audit_alfred_revision_drift(series_id)`
3. `compute_fund_correlation_shift(window)`
4. `grade_reflection_bias(entries)`
5. `simulate_g_fund_safe_harbor(drawdown)`
6. `verify_calendar_tsp_holidays(year)`
7. `rank_feature_stability_by_decade()`
8. `export_monthly_scorecard_csv(ym)`
9. `check_data_frame_continuity(df)` (also in `tsppredictor/connectors/validation.py`)
10. `summarize_ensemble_drivers(date)`

## 10 Add-On Programs (`tsppredictor/dec28_pack.py`, CLI: `tsp dec28`)

1. `addon_ift_preflight_checklist`
2. `addon_lifecycle_fund_comparator`
3. `addon_macro_release_calendar_board`
4. `addon_drawdown_stress_test_lab`
5. `addon_tax_bracket_contribution_pacer`
6. `addon_monthly_allocation_journal_reader`
7. `addon_bond_vs_equity_regime_atlas`
8. `addon_localsend_morning_brief_pusher`
9. `addon_model_drift_watchtower`
10. `addon_withdrawal_sequence_simulator`

## 10 Connectors / Plugins (`tsppredictor/connectors/dec28.py`)

1. `bls_public_api_macro_adapter` (off by default; `BLS_API_KEY` optional)
2. `treasury_fiscal_data_yield_adapter` (off by default)
3. `cboe_vix_term_structure_reader` (off by default; offline CSV parse supported)
4. `decker_hud_net_worth_bridge` (off by default; loopback/private LAN only)
5. `tsp_share_price_csv_verifier` (offline reconciliation against cached prices)
6. `ism_pmi_regional_fed_scraper` (off by default; offline CSV parse supported)
7. `credit_spread_hy_oas_connector` (off by default; `FRED_API_KEY` env var)
8. `master_chief_morning_digest_hook` (off by default; local JSON card)
9. `parquet_archive_exporter` (wraps `connectors/exports.py::export_parquet_archive`)
10. `icalendar_ift_cutoff_notifier` (local RFC 5545 `.ics` generator)
