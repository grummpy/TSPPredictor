# Dec 2, 2026 idea pack: TSP Predictor

Code: `tsppredictor/dec02_pack.py` and `tsppredictor/connectors/dec02.py`. Tests: `tests/test_dec02_pack.py` (real snapshot calendar and release table). Benchmark: `python scripts/bench_dec02.py`. Educational decision support, not financial advice; connectors stay off unless enabled and keys come from the environment only.

## 10 improvements

| # | Idea | Where it lives |
|---|---|---|
| 1 | Calendar Projection Source Label | `projection_label()` |
| 2 | Month-End Trap Explanation | `month_end_reason()` (posting_date + reason) |
| 3 | Vintage Gap Wording | `vintage_gap_sentence()` |
| 4 | Lag Cost Table Sorting | `sort_lag_costs()` + `lag_cost_knee()` |
| 5 | Bootstrap Seed Disclosure | `band_disclosure()` (seed + reps on every band) |
| 6 | Deflated Sharpe Trial Count | `trial_count_from_log()` + `honest_verdict()` |
| 7 | Reliability Bin Warning | `sparse_bins()` |
| 8 | Journal Import Preview Summary | `import_preview_counts()` |
| 9 | Release Calendar Coverage Note | `schedule_end_month()` (real table: 2026-11) |
| 10 | Provenance Badge Detail | `mismatch_names()` |

## 10 functions to add

| # | Idea | Where it lives |
|---|---|---|
| 1 | projection_label | `projection_label` |
| 2 | month_end_reason | `month_end_reason` |
| 3 | vintage_gap_sentence | `vintage_gap_sentence` |
| 4 | lag_cost_knee | `lag_cost_knee` |
| 5 | band_disclosure | `band_disclosure` |
| 6 | trial_count_from_log | `trial_count_from_log` |
| 7 | sparse_bins | `sparse_bins` |
| 8 | import_preview_counts | `import_preview_counts` |
| 9 | schedule_end_month | `schedule_end_month` |
| 10 | mismatch_names | `mismatch_names` |

## 10 add-on programs

| # | Idea | Where it lives |
|---|---|---|
| 1 | Posting Day Explainer | `posting_day_steps()` |
| 2 | Release Replay Browser | `replay_pages()` |
| 3 | Honesty Scoreboard | `honesty_scoreboard()` (HTML) |
| 4 | Journal Tag Report | `journal_tag_report()` |
| 5 | Build Reproduction Receipt | `reproduction_receipt()` |
| 6 | Releases This Month Card | `releases_card()` (next 30 days) |
| 7 | Regime Strip Chart | `regime_strip()` |
| 8 | Price Pull Guard Summary | `price_guard_summary()` |
| 9 | Fund Spread Heat Table | `spread_heat()` |
| 10 | Notebook Export Bundle | `notebook_bundle()` (deterministic zip) |

## 10 connectors/plugins

| # | Idea | Where it lives |
|---|---|---|
| 1 | Federal Reserve FOMC Statements | `fomc_statements` |
| 2 | BLS Public Data API v2 | `bls_v2` (key optional, env only) |
| 3 | Treasury FiscalData API | `fiscaldata` |
| 4 | St. Louis Fed News Feed | `stlfed_news` (RSS) |
| 5 | Yahoo Finance CSV Cross-Check | `yahoo_crosscheck` + `crosscheck()` (labelled outside evidence) |
| 6 | Alpha Vantage Series Reader | `alpha_vantage` (ALPHAVANTAGE_API_KEY env) |
| 7 | Pandas DataReader Wrapper | `pandas_datareader` |
| 8 | Google Sheets Export | `google_sheets` (write, approval required) |
| 9 | Zotero Source Library | `zotero` (read, env key) |
| 10 | DuckDB Parquet Store | `duckdb_parquet` (local) |
