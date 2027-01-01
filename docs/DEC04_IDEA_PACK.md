# Dec 4, 2026 idea pack: TSP Predictor

Built on branch grok/dec04-idea-pack.

| What | Where |
|---|---|
| New code | `tsppredictor/dec04_pack.py`, `tsppredictor/connectors/dec04.py`, `scripts/fetch_alfred.py` |
| Tests | `tests/test_dec04_pack.py`, run on the bundled real snapshot and `MANIFEST.csv` |
| Bench | `python scripts/bench_dec04.py` |

Educational only, not advice. Every network connector is off unless it's called with `enabled=True`, and keys come from the environment only.

## Real-data results (snapshot as of 2026-12-04)

- **Stale series:** 34 of 40 manifest series are past their limit. The bundled snapshot was taken Oct 5, so BAA10Y, for example, is 63 days old against a 10-day limit. Refresh order starts with CPIAUCSL and UNRATE, which 4 modules use.
- **Local-only files:** 29 manifest files are local-only. These are FRED, Fama-French, NY Fed and Shiller (tier B) and Cboe VIX (tier C). Nothing committed is outside tier A.
- **Event rows:** all 65 event rows are small, so a single headline now says that.
- **Untested functions:** before this PR, 131 public functions had no test that names them. This PR adds tests for the five most used.
- **Leak gate:** every real fold passes.

## 10 improvements

| # | Idea | Where it lives |
|---|---|---|
| 1 | Stale Macro Banner | `stale_banner(page_series, macro_staleness_table())` |
| 2 | Tests for the untested functions | `tests/test_dec04_pack.py` covers `cache_dir`, `number`, `bootstrap`, `gaps` and `walk_forward_gmm` (the most used first). `untested_functions()` lists the rest. |
| 3 | Small-Sample Headline | `small_sample_summary(rows)["headline"]` |
| 4 | Local-Only Data Note | `local_data_note(page_series, local_only_sources())` |
| 5 | Horizon Toggle | `calibration_toggle_payload(calibration_by_horizon(...), 21 or 63)` |
| 6 | Seed Disagreement Threshold | `unstable_regimes(agreement, floor=0.8)` and `seed_agreement_by_year()` |
| 7 | Next Transfer Reset Date | `next_ift_reset(today)`, which uses US federal holidays (Jan 1 2027 gives Mon Jan 4) |
| 8 | Release Links in the Diary | `release_link(row)` uses the BLS calendar's `source_url`, falling back to the series page |
| 9 | Leak Check in CI | `leak_gate()` raises `FoldLeakError`. `test_leak_gate_real_folds` runs it on every real fold, so a leak fails the test suite. |
| 10 | ALFRED One-Command Setup | `python scripts/fetch_alfred.py` checks `FRED_API_KEY`, then runs `tsp update --alfred --skip-tsp` |

## 10 functions to add

`macro_staleness_table`, `refresh_order`, `small_sample_summary`, `local_only_sources`, `next_ift_reset`, `unstable_regimes`, `leak_gate`, `release_link`, `untested_functions` and `calibration_toggle_payload` are all in `dec04_pack.py` and all tested.

## 10 add-on programs (offline pages and payloads)

| # | Add-on | Function |
|---|---|---|
| 1 | Macro Freshness Board | `macro_freshness_board(table)` |
| 2 | Event Study Sample Meter | `sample_meter_page(rows)` |
| 3 | Paycheck to Fund Planner | `paycheck_planner(anchor, year)` (26 biweekly paydays by month) |
| 4 | Roth and Traditional Split Explorer | `roth_split_explorer(...)` (educational) |
| 5 | Year-End TSP Recap Page | `year_end_recap(user_dir, year)` |
| 6 | IFT History Export | `ift_history_csv(user_dir)` |
| 7 | Two-Transfer Rule Calendar | `two_transfer_calendar(user_dir, month)` |
| 8 | Regime Stability Chart | `regime_stability_chart(seed_agreement_by_year(frame))` |
| 9 | Leak Check Report | `leak_check_report(test_starts, h, lag, dates)` |
| 10 | Data License Sheet | `data_license_sheet()` (tiers from `data/snapshot/SOURCES.md`) |

## 10 connectors/plugins (`connectors/dec04.py`, all off by default)

`fed_h15`, `umich_sentiment`, `aaii_sentiment`, `msci_factsheets`, `pandas_datareader_ff` (local only), `ecb_data_portal`, `imf_sdmx` and `bis_data` are fetch-gated context sources.

Two run offline:

- `frictionless` (`validate_csv`) checks headers, number and ISO date types, and ascending keys. The real daily price file passes.
- `diff_cover` (`changed_lines_untested`) reports changed lines that have no coverage.
