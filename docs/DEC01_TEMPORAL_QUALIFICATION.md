# December 1 TSP Predictor qualification

Educational offline fixtures only. Nothing here connects an account, sends an order, fetches a financial feed, activates a model, or changes the dashboard's forecast path.

Baseline: GitHub main `f4b4e304c9d054e8e32b12a1a93525fc775af07f`, including the separate Dec 1 idea pack (#16); that pack is not a check-off for this list.

```sh
pip install -e '.[dev,temporal]'
python -m pytest -o addopts='' -q tests/test_temporal_lab.py
python -m pytest -o addopts='' -q
python -m tsppredictor temporal-lab 171 fixture.json
python -m tsppredictor temporal-lab 199 chart.json --output chart.svg
python -m tsppredictor temporal-lab 200 decimal.json --output decimal.arrow
```

JSON fixture keys are the named arguments to the corresponding operation in `temporal_lab.py`; the tests give complete fixture examples. Times for as-of selection require explicit timezone offsets; observation dates use UTC date comparison. One-off CLI operations are intentionally separate from the forecast pipeline. New chart/IPC files are never overwritten. Local evidence and import paths cannot leave the fixture folder, even through symlinks.

## Item scorecard

**Offline pass** means only the defined local fixture has passed; UI-only, provider, and production gates are not silently promoted. **Partial** means a useful offline component exists but the requested surface, independent source, or feature behavior remains unverified. **Blocked** means permission, credential, source, or provider evidence is absent within this offline run. **Not implemented** means no test credit.

| ID | Scope | Result/evidence |
|---|---|---|
| 161 | Real-availability forecast cutoff/banner | Partial: cutoff kernel checked independently in 181 and in 510 generated cutoffs; forecast data-loading path/banner unchanged |
| 162 | Transfer ledger explanations | Offline pass: synthetic posting calendar, accepted/rejected/no-op reason codes and monthly counts. Not a statement of current rules |
| 163 | Regime timestamps | Offline pass: exported observation, decision, and assumed trade on separate supplied sessions |
| 164 | Fund/proxy distinction | Offline pass: retained source lineage and visible excluded proxy rows in the forced fixture, not live model integration |
| 165 | Vintage changes | Partial: synthetic before/after vintages prove point-in-time revision selection; authorized archive vintages not obtained |
| 166 | Metric unit tile | Partial: table/axis/tooltip share normalized units; no dashboard tile |
| 167 | Outage-aware import | Offline pass: two null sessions retained explicitly with no carry-forward or bridging returns in JSON table |
| 168 | Comparator name | Partial: three explicit recipes round-trip through fixture export; not integrated with every result exporter |
| 169 | Model drift date ruler | Partial: inclusive date overlap refused at CLI; no dashboard ruler |
| 170 | Evidence download status | Offline pass: link-only, missing, digest mismatch and verified differentiated, escape attempts denied |
| 171 | Counterfactual cutoff | Offline pass: frozen mock revisions and differing timezone representations, exactly one expected row changed |
| 172 | Drawdown episodes | Partial: three independently checked episodes including censored episode, educational pane not wired |
| 173 | Regime compare | Offline pass: two distinct frozen definitions retained verbatim and evaluated at the same observation boundary |
| 174 | Source quality split view | Partial: per-point lineage available in 164; split view and per-point file trace not tested |
| 175 | Transfer rule parameters | Not implemented: existing fixed-rule replay is not alternative-rule manipulation |
| 176 | Baseline recipe printer | Partial: reusable recipe contract in 168; no printable template or reopen fixture |
| 177 | Gap timeline | Offline pass: tested observed, missing, expected closure, weekend, and unexpected observation separately |
| 178 | Model unlock diagnostics | Not implemented: no enablement or approval gate changed |
| 179 | Blind analysis view | Not implemented: no access split or role fixture |
| 180 | Crossover distribution | Partial: hand-verified median and quantile bounds in fixture output, chart not built |
| 181 | Vintage citation cutoff | Offline pass: offset and one-second boundaries, rejects original timestamp changes and ambiguous release times |
| 182 | Walk-forward lint | Offline pass: exact row/column/rule in malformed fixture; no imputation |
| 183 | Dated rule pack | Offline pass: dates and cited assumptions preserved; current rules not verified |
| 184 | Reference return distributions | Partial: annualized example values against independent exponent calculation; notebook not produced |
| 185 | Revision docket | Offline pass: quoted/physical multiline cells, blanks, reordered rows, exact values and source row start lines |
| 186 | Holiday heatmap | Partial: calendar-vs-source fixture from 177; no independent authoritative calendar acquisition or heatmap |
| 187 | Proxy sensitivity | Offline pass: hand-calculated result for omission of each fictional series |
| 188 | Environment freezer | Offline pass: local descriptors and external shell digest, no file contents exported |
| 189 | Toy tax story | Offline pass: whole-cent arithmetic with invented inputs, no personalized judgment |
| 190 | Replay comparison | Offline pass: matching sample/metric/unit/comparator required; incompatible deltas withheld |
| 191 | Official fund pages | Blocked: no freshly sourced public snapshot inspected |
| 192 | FRED | Blocked: no approved API-scoped trial or vintage receipt |
| 193 | ALFRED | Blocked: no pinned authoritative release snapshot acquired; 181 verifies only local time gating |
| 194 | BLS | Blocked: no requested public historical series used in this benchmark |
| 195 | BEA | Blocked: no API key or cached response validated |
| 196 | SEC public APIs | Not implemented: no accession example validated |
| 197 | Census public API | Not implemented: earlier Census date helper is not proof of unit/vintage-labelled series |
| 198 | DuckDB | Offline pass: bounded local CSV, fixed SQL, no remote/unsigned extensions, two aliases agree |
| 199 | Matplotlib | Offline pass: independently parsed actual SVG, verified session tick text and manually recomputed percent values |
| 200 | Arrow IPC | Offline pass: reopened actual Arrow export and checked date32/decimal128 precision, record values and digest |

Advanced challenge: five deterministic seeds; each permutes 104 release events across 26 series and checks 102 cutoffs against a separately written event-log oracle. It verifies selection invariants, not model quality. Use retained authorized archival releases and a different held-out fixture before qualifying the forecasting pipeline itself.
