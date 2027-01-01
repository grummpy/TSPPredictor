# Jan 1, 2027 Daily Idea Pack — TSP Predictor (40 Items)

All 40 TSP Predictor items from the Jan 1, 2027 Daily Idea Pack are implemented as real, tested, offline-reproducible Python modules with parent-child reuse of `grummpy/ml-quality-workbench`.

## Parent-Child Reuse
- **`tsppredictor/ml_quality_bridge.py`**: Delegates pre-train quality checks (`asofjoinguard`, `splitcheck`, `leaksniff`, `unitdriftlint`, `freshness`, `samplelabels`, `calibrationcard`, `modelcardmaker`) directly to `grummpy/ml-quality-workbench` (`mlqual.pipeline.run_pretrain_gate`) whenever `mlqual` is importable, with an explicit compatibility fallback when absent.
- Reuses TSPPredictor's core modules (`backtest.walkforward`, `backtest.honesty`, `backtest.metrics`, `rules.ift.TransferBook`, `calendar.TSPCalendar`, `features.spec.FEATURES`, `data.ingest_macro.FRED_SERIES`, `data.release_calendar`).

## Modules Added
- `tsppredictor/ml_quality_bridge.py` — parent-child bridge to `ml-quality-workbench`
- `tsppredictor/jan01_pack.py` — 10 TSP Functions, 10 TSP Improvements, 10 TSP Add-ons
- `tsppredictor/connectors/jan01.py` — 10 off-by-default TSP Connectors (env-only keys)
- `tsppredictor/cli.py` — `tsp jan01-addons` offline CLI command
- `tests/test_jan01_pack.py` — 26 unit, integration, and CLI tests
- `scripts/bench_jan01.py` — reproducible hot-path benchmark

## Optimization Pass (Before vs After)
| Benchmark / Path | Before | After | Speedup |
|---|---:|---:|---:|
| `bootstrap_paired_strategy_difference` (3,000d × 1,000 boot) | 156.48 ms | 7.65 ms | **20.5×** |
| `attribute_return_by_holding` (3,000d) | 29.51 ms | 7.38 ms | **4.0×** |
| `catboost_walkforward_challenger` (connector test) | 15,710 ms | 270 ms | **58.2×** |
| `tests/test_jan01_pack.py` full suite | 18.72 s | 2.28 s | **8.2×** |
