# Dec 24, 2026 idea pack: TSP Predictor (Section 4)

Educational only, not advice. Built on branch `cursor/dec24-tsp-section4-6cfb`.

| What | Where |
|---|---|
| New code | `tsppredictor/dec24_pack.py`, `tsppredictor/connectors/dec24.py`, plus wiring in calendar, metrics, vintage replay, journal insights, features audit, studies, provenance, evidence, snapshot, contributions, delay |
| Tests | `tests/test_dec24_pack.py` |
| Add-on pages | `tsp dec24-addons` |

## Duplicates skipped

| Item | Why skipped |
|---|---|
| ALFRED Point-in-Time Macro Feed | `tsppredictor/connectors/alfred.py` already fetches vintage first prints when `FRED_API_KEY` is set. |
| BLS Release Schedule Calendar | `tsppredictor/data/release_calendar.py` and `tsp update --release-calendar` already import CPI and Employment Situation dates. |
| Obsidian Research Journal Export | `tsppredictor/connectors/exports.py` `export_obsidian` and `tsp export obsidian` already write journal notes. |

Related existing pieces that this pack extends rather than replaces: H.15 Treasury yields (`connectors/h15.py`), FOMC ICS parser (`connectors/dec01.py`), Cboe VIX and Shiller cache ingest (`data/ingest_macro.py`), provenance verify badge (`provenance.py`), two-transfer meter, and max-drawdown recovery sessions (`dec01_pack.drawdown_recovery_sessions`).

## 10 improvements

| # | Idea | Where |
|---|---|---|
| 1 | Noon ET Cutoff Countdown Chip | `calendar.noon_cutoff_countdown`, Today `#noon-countdown` |
| 2 | Drawdown Recovery Duration Column | `metrics.max_months_underwater`, scoreboard column |
| 3 | G-Fund Only Third-IFT Reminder | `rules.ift.g_only_third_ift_reminder`, Today `#g-only-reminder` |
| 4 | Vintage Replay Slippage Stress Band | `vintage_replay.replay(..., delay_sessions=)` and `tsp vintage-replay --delay 1` |
| 5 | Journal Emotion Tag Correlation | `journal_insights.emotion_tag_correlation` |
| 6 | Feature Collinearity Heatmap | `features.audit.feature_collinearity` |
| 7 | Walk-Forward Fold Size Sensitivity | `studies.fold_size_sensitivity` |
| 8 | Snapshot Provenance Badge | `provenance.snapshot_provenance`, report footer |
| 9 | Small-Sample Warning Auto-Dim | `studies.small_sample_sharpe_display`, muted Sharpe cells |
| 10 | Contribution-Aware Educational Sim | `backtest.contributions.contribution_aware_sim` |

## 10 functions

`computeUnderwaterSeries`, `simulateMissedCutoffDelay`, `auditFeatureLeakageWindow`, `rankRegimeHitRates`, `generateMonthlyIftLedger`, `compareL2050GlidepathDrift`, `exportEvidenceMarkdown`, `detectSnapshotPriceAnomalies`, `summarizeJournalLessons`, `computeRollingAlphaVs6040`.

## 10 add-ons

Regime flashcards, IFT budget calendar wall, fund correlation explorer, payday allocation lab, vintage diff viewer, overfitting stress bench, withdrawal sequence tester, daily-lab hypothesis tracker, TSP CSV normalizer, study-pack archiver.

## Connectors

Implemented: Treasury yield CSV parser, FOMC date marks, NYSE/federal holiday sync, Decker HUD baseline relay, Cboe VIX CSV loader, Shiller CAPE loader, SQLite telemetry logger.

Skipped as duplicates: ALFRED, BLS release schedule, Obsidian export.
