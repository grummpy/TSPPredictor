# Dec 26, 2026 idea pack: TSP Predictor

Built on branch `cursor/dec26-tsp-idea-pack-72da` from `main` @ `a054072`.

Educational only, not advice. Every network connector is off unless called with `enabled=True`. Keys come from the environment only. Nothing in this pack logs into TSP or stores personal financial credentials.

## Already present on main (extended, not rewritten)

| Spec item | What was already there | What this pack adds |
|---|---|---|
| I1 IFT quota | `simulate_targets(..., enforce_ift=True)` and `rules/ift.py` | Post-run quota audit; simulator raises if a month exceeds two unrestricted IFTs |
| I2 Noon cutoff | `TSPCalendar.posting_date` and lag-1/lag-2 backtests | `noon_cutoff_lag()` plus T+1 drag in `simulateCutoffDelayImpact` |
| I3 Release lag | `features/lags.py` already uses `bls_release_calendar.csv` | `vintage_replay.py` now blanks CPI/unemployment until the release date |
| I5 Manifest hashes | `data.snapshot.verify_manifest` on load | CLI and `daily_lab` startup call `provenance.require_snapshot_manifest` |
| Lookahead tests | `tests/test_lookahead.py` | Standalone detector CLI that poisons future rows |

## 10 improvements

| # | Idea | Where |
|---|---|---|
| 1 | 5 CFR 1601.32 IFT quota guardrail | `walkforward.simulate_targets`, `ift_quota_audit` |
| 2 | Noon Eastern cutoff slippage | `noon_cutoff_lag`, `simulateCutoffDelayImpact` |
| 3 | ALFRED / BLS vintage release-lag | `gate_bls_as_of`, `vintage_replay.replay` |
| 4 | Small-sample regime confidence bands | `studies.regime_confidence_bands` |
| 5 | Manifest hash verification on CLI startup | `cli.main`, `daily_lab.entry`, `provenance.require_snapshot_manifest` |
| 6 | Retired L-Fund stitching continuity | `monthly_history.retired_lfund_stitching_check` |
| 7 | Journal reflection bias tagging | `reflection.tag_decision_bias`, `journal_insights.tag_reflection_bias` |
| 8 | Ensemble disagreement alert banner | `daily_lab.ensemble_disagreement_banner` |
| 9 | GPR spike decay curve | `features.pipeline` column `gpr_decay` (half-life 10 sessions, not in the model matrix) |
| 10 | Benchmark lockfile reproducibility pin | `build._dump` / `meta.reproducibility` and the dashboard footer |

## 10 functions

`checkIftBudgetRemaining`, `simulateCutoffDelayImpact`, `auditMacroFeatureVintage`, `rankDrawdownRecoveryWindows`, `scoreJournalAdherenceAlpha`, `buildYieldCurveInversionRegimeTable`, `exportDailyLabSummaryJson`, `stressTestInflationShock`, `detectSnapshotStalenessBySource`, `generateMonthlyRebalanceChecklist` — all in `tsppredictor/dec26_pack.py`.

## 10 add-on programs

`tsp dec26-addons` writes offline HTML/JSON: IFT calendar desk, vintage time-machine, macro weather map, journal notebook, L-Fund glidepath studio, lookahead leak JSON, provenance appendix, contribution planner, drawdown sleep-test, walk-forward arena.

## 10 connectors (`tsppredictor/connectors/dec26.py`, off by default)

ALFRED PIT sync, TSP share prices, BLS release calendar, H.15 daily rates, GPR feed (schema-checked), HUD JSON bridge (local path only), NBER watcher, G-Fund rate estimator, Parquet/DuckDB exporter (optional libraries), IFT `.ics` reminders.
