# Nov 29 Daily Idea Pack — TSP Predictor

Stacked on the Nov 27 pack (PR #10). Descriptive tools, not investment advice.
Tests: `tests/test_nov29_idea_pack.py`.

## Improvements
1. Baseline age warning — `profiling.baseline_age()`; baselines record `_set_at` (file time for old ones); stale after 90 days, shown in today.json and the Baseline Manager. **done**
2. Dropped days in the fan chart — `settings.dropped_non_finite` / `dropped_inside_sample` and a note. **done**
3. Accept one flag — `profiling.accept_one_flag()`, `tsp profile accept FUND FLAG --reason`, POST `/api/profile/accept-one`. **done**
4. More draws — `n_boot` default 2000 (`TSP_FAN_N_BOOT` overrides), vectorized. **done**
5. Block length check — `studies.block_sensitivity()` (5/21/63), `tsp lab fan --blocks`. **done**
6. Partial-G days — `weighted_missed_return` and `partial_g_sessions` in `missed_best_days()`. **done**
7. New gaps — `new_nan_gaps` and `nonpositive_prices` flags (old baselines without gap counts don't flag old gaps). **done**
8. Per-fund thresholds — `compare()` takes a dict; optional `profile_thresholds.json`; `tsp profile thresholds --save`. **done**
9. Seed and draws recorded — `fan.settings = {seed, n_boot, block, ...}`. **done**
10. Sample size on every study — `sample` badge on event categories, GPR spikes and seasonality cells. **done** (dashboard panels themselves are unchanged; badges are in the data and on the Study Confidence Badges page)

## Functions
baseline_age, acknowledge_log (`profile_acks.jsonl`, `tsp profile log`), accept_one_flag, fan_chart_stability, block_sensitivity, weighted_missed_days, gap_flags, fund_thresholds, study_sample_sizes, profile_diff (`tsp profile diff`). **all done**

## Add-ons (dist/addons/)
Baseline Manager, Flag Review Queue (accept/keep with a required note), Fan Chart Lab (27 precomputed settings), Best Days Explorer, Data Gap Calendar, Study Confidence Badges, Profile History Chart (extends the Nov 27 Profile Timeline with acknowledgment markers and the last diff), Seasonality Month Card, G vs F Side by Side (plain-language companion to the Rate-Rise Atlas), Reproduce This Chart (`tsp lab fan`, build-time identity check). **all done**. Buttons work only under `tsp serve` (loopback + `X-TSP-Local` header).

## Connectors (`tsppredictor/connectors/nov29.py`, `tsp lab connectors`)
| Connector | Status |
|-----------|--------|
| arch | done: native stationary bootstrap check; arch used when installed (`tsp lab bootstrap-check`) |
| linearmodels | done: native OLS with HC1 errors; PanelOLS when installed |
| pingouin | done: scipy Welch t-test + Cohen's d; pingouin when installed (`tsp lab season-tests`) |
| Great Tables | done with fallback: plain pandas HTML when not installed |
| Bokeh | stub: code path untested here (bokeh not installed) |
| Jupyter Book | stub: writes the book source folder (`tsp lab book`); building needs jupyter-book |
| nbQA | stub: commands and pre-commit snippet |
| Snakemake | stub: Snakefile generator; `tsp lab study` does not exist yet |
| DVC | stub: command plan only; versioning snapshots is Chris's call |
| nbstripout | done: native stripper (`tsp lab strip`) |

None of the optional libraries could be installed for testing (the venv's pip is damaged), so every library path is labelled and the native fallbacks are what the tests cover.
