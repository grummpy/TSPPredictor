# Dec 15, 2026 idea pack: TSP Predictor (section 4)

Built on branch `grok/dec15-tsp-idea-pack`, stacked on PR #25 (`grok/dec14-tsp-idea-pack`, itself on #24, #22 and #21). Merge #21, #22, #24, #25, then this.

| What | Where |
|---|---|
| New code | `tsppredictor/dec15_pack.py` (offline; every function takes its data as an argument), `tsppredictor/connectors/dec15.py` (seven context connectors, an .xlsx reader with no dependencies, the AAII importer) |
| Separate fix commit | `data/snapshot.py` `clean_h15()`, `features/pipeline.py` `_lagged_h15()`, `tests/test_h15_sentinel.py`. See "H.15 sentinel" below: this one can change backtest numbers, so it is its own commit |
| Changed | `report/static/app.js` (report search), `report/templates/index.html.j2` (search box), `report/static/app.css`, `cli.py` (new commands; `export localsend` now writes a receipt), `pyproject.toml` (optional `duckdb` extra) |
| CLI | `tsp ensemble-ablation`, `regime-transitions`, `h15-gaps`, `localsend-receipts`, `fact-sheets`, `studies-search`, `cs-spread`, `return-calendar`, `adverse-moves`, `equity-ribbons`, `ift-slippage`, `curve-inversions`, `yearly-overlay`, `g-opportunity`, `disagreement-diary`, `high3`, `loan-impact`, `rmd`, `survivor-income`, `military-deposit`, `withdrawal-sequencer`, `check-statements`, `story-mode`, `dec15-connect`, `aaii-import`, `export-db`, `dec15-addons` |
| Tests | `tests/test_dec15_pack.py` (88 tests), `tests/test_h15_sentinel.py` (8), `tests/fixtures/dec15_*` (real source samples downloaded 2026-12-15), `tests/fixtures/dec15_search_smoke.js` |

Educational only, not advice. No TSP login, no money, nothing sent, no invented data. Share prices end 2026-10-05 in the bundled snapshot; run `tsp update` yourself to extend them.

**Totals: 40 ideas. 32 built, 8 skipped** (7 duplicates or already covered; 1 not buildable as specified).

## What the data shows (read before trusting a number)

- **H.15 sentinel.** The bundled H.15 file stores `-9999.0` for days with no published rate (holidays). It was read as a real rate: 248 of 5,830 daily sessions and 10 monthly rows carried a bogus value, and 38 holiday zeros split inverted-curve stretches. `clean_h15()` turns the marker into a blank and blanks a spread when either rate is blank; the feature pipeline carries the last published rate forward as before. Commit 614f791. Backtest numbers can move because of it, so decide on that commit separately.
- **Ablation (idea 2).** Monthly ensemble, 405 months from 1993-01-31 to 2026-09-30: full 5.43% CAGR; without the logistic member 5.05%; without the rule member 6.32%; without gradient boosting 4.06%. One path each, no interval, so these gaps are descriptive. The full-ensemble row is tested to equal the build's own monthly ensemble row.
- **Calculators** (21, 22, 23, 25, 26, 27, 28) use labelled example inputs on the generated pages; the CLI takes your own. They are illustrations, not OPM or IRS estimates.

## Improvements (6 built, 4 skipped)

| # | Idea | Status | Where |
|---|---|---|---|
| 1 | One-Line Honesty Verdict | duplicate | `backtest/honesty.verdict()` already produces the plain verdict per model and the scoreboard prints it (`build._restamp_verdicts`); Dec 2 `honest_verdict()` |
| 2 | Ensemble Ablation Table | built | `ensemble_ablation()`, `tsp ensemble-ablation`: rebuilds the ensemble from its three members, then drops each; same refit schedule, probability average, policy and transfer-limited simulation as the build; same out-of-sample window for every row |
| 3 | Regime Transition Matrix | built | `regime_transition_matrix()`, `tsp regime-transitions`: session-to-session and run-to-run counts on the rule regime labels; rows with under 20 exits are flagged thin |
| 4 | Feature Spec Page | duplicate | the Methods page "Feature dictionary" card is generated from `features/spec.py` |
| 5 | H.15 Gap Note | built | `h15_gap_note()`, `tsp h15-gaps`: blank rows, absent weekdays, longest gap, sessions using an older rate; a gap is labelled and never filled |
| 6 | LocalSend Receipt | built | `localsend_receipt()`, `send_with_receipt()`, wired into `tsp export localsend`; `tsp localsend-receipts`: file, bytes, sha256, device, host, sent or failed with the reason |
| 7 | Fold Size Selector | skipped: covered in part, needs your call | fold lengths are already disclosed (Dec 9 `fold_lengths()`) and drawn (Dec 14 fold visualizer). A real selector re-runs the walk-forward per length. Not built: it changes what is being evaluated, so it is yours to choose (for example `--refit quarterly`) |
| 8 | Model Fact Sheets | built | `model_fact_sheets()`, `tsp fact-sheets`: features are read from each rule's own source (including templated names such as `features[f"{fund}_dual_mom"]`), lags and vintage caveats from the feature dictionary, the period from the real picks |
| 9 | Report Dark Theme | duplicate | the report is already dark (`color-scheme: dark` in `app.css`) |
| 10 | Studies Search | built | the report has a search box (`app.js` `tspSearchCards`, plain text only, no innerHTML) and `tsp studies-search WORDS` searches the built page; node smoke test in `tests/fixtures/dec15_search_smoke.js` |

## Functions (8 built, 2 skipped)

| # | Idea | Status | Where |
|---|---|---|---|
| 11 | C-S Spread Tracker | built | `cs_spread_tracker()`, `tsp cs-spread`: relative level and rolling 63-session gap, tested against the prices |
| 12 | Return Calendar Heatmap | built | `return_calendar()`, `return_calendar_html()`, `tsp return-calendar`: official monthly returns; a year total only with all 12 months; tested against the official annual returns |
| 13 | Post-IFT Adverse Move Study | built | `post_ift_adverse_moves()`, `tsp adverse-moves` (reads your journal); a window still running is marked partial |
| 14 | Resampled Equity Ribbons | built | `equity_ribbons()`, `equity_ribbons_svg()`, `tsp equity-ribbons`: block resampling, seeded, bands never called a probability |
| 15 | Lag Sensitivity Sweep | duplicate | `evidence.lag_sensitivity()` and the "execution lag sensitivity" scoreboard section (paired lag 1 and lag 2 runs) |
| 16 | IFT Timing Slippage | built | `ift_timing_slippage()`, `tsp ift-slippage`: noon-ET cutoff through `TSPCalendar.posting_date`; past the price file is reported as no price, never guessed |
| 17 | Curve Inversion Markers | built | `inversion_runs()`, `inversion_chart_svg()`, `tsp curve-inversions`: uses the cleaned H.15 data, blank days do not end a stretch |
| 18 | Year-over-Year Overlay | built | `yearly_overlay()`, `yearly_overlay_svg()`, `tsp yearly-overlay` |
| 19 | G Fund Opportunity Meter | built | `g_fund_opportunity()`, `tsp g-opportunity`: official monthly returns for the months a rule held G, history only |
| 20 | Journal Outcome Grader | duplicate | `journal_insights.entry_outcome()` and `with_outcomes()` (30, 60, 90 days), Dec 10 `outcome_reminders()`, Dec 13 `outcome_tag_counts()` |

## Add-on programs (7 built, 3 skipped)

| # | Idea | Status | Where |
|---|---|---|---|
| 21 | High-3 Pension Sketch | built | `high3_from_salaries()`, `fers_pension_sketch()`, `tsp high3`: 1% (1.1% at 62 or older with 20+ years) x high-3 x service, 5% or 10% survivor reduction (OPM, linked, checked 2026-12-15); the early-retirement reduction, supplement, special groups and COLAs are not modelled |
| 22 | TSP Loan Impact Illustrator | built | `loan_impact()`, `tsp loan-impact`: a real stretch of monthly returns with and without a loan; the rate is yours, none is assumed |
| 23 | RMD Age Planner | built | `rmd_timeline()`, `rmd_estimate()`, `tsp rmd`: age 73 (born 1951-1959) or 75 (1960 and later), first due April 1 of the next year. **Age 75 is from IRS and secondary sources; born 1959 is flagged ambiguous.** Verify before acting |
| 24 | Catch-Up Contribution Planner | duplicate | Dec 8 `catch_up_note_page()` (2026 eligibility, from tsp.gov) and Dec 1 `contribution_pace()` / `payday_planner()` |
| 25 | Survivor Income Sketch | built | `survivor_income()`, `tsp survivor-income FILE`: your own monthly figures; age rules and survivor Social Security reductions are not modelled |
| 26 | Military Deposit Payback | built | `military_deposit_payback()`, `tsp military-deposit`: 3% deposit plus the interest you enter, against the annuity the extra service adds |
| 27 | Withdrawal Tax Sequencer | built | `withdrawal_sequencer()`, `tsp withdrawal-sequencer`: fill the bracket, traditional first, Roth first against a ceiling you set; no tax, penalty or RMD is computed |
| 28 | Earnings Statement Checker | built | `check_statements()`, `tsp check-statements FILE.csv --percent N`: expected = basic pay x percent, half-up cents, flags over or under |
| 29 | Fund History Story Mode | built | `fund_story()`, `fund_story_page()`, `tsp story-mode`: one step per dated event in `events.csv`, each fund's move over 1, 5 and 21 sessions |
| 30 | Model Disagreement Diary | built | `disagreement_diary()`, `append_diary()`, `tsp disagreement-diary --log`: months two rules split and what each fund returned next; logging twice adds nothing |

## Connectors / plugins (9 built, 1 not buildable)

All off unless `--enable` is passed, no keys, cached under `data/cache/connectors`, a failed pull falls back to the last good copy marked stale. Context only, never a model input.

| # | Idea | Status | Where |
|---|---|---|---|
| 31 | NY Fed Weekly Economic Index | built | `nyfed_wei` (FRED graph CSV, series WEI) |
| 32 | Kansas City Fed Labor Market Conditions | built | `kc_lmci` (FRED: FRBKCLMCIM, FRBKCLMCILA) |
| 33 | Richmond Fed manufacturing survey | built | `richmond_mfg` (the Richmond Fed workbook, read by the built-in .xlsx reader; the real file link was taken from the Richmond Fed page) |
| 34 | OFR Financial Stress Index | built | `ofr_fsi` (fsi.csv with category contributions) |
| 35 | Philadelphia Fed ADS index | built | `philly_ads` (the current-vintage workbook) |
| 36 | ECB policy rates | built | `ecb_rates` (ECB Data Portal SDMX csvdata: main refinancing, deposit facility, marginal lending) |
| 37 | Stooq index history | not buildable | a connector stub already exists from Dec 3 (`connectors/dec03.py`, no built-in fetch). On 2026-12-15 an unauthenticated request to `stooq.com/q/d/l/` returned an empty 200 response, not a CSV, so there is nothing to parse or test against and no proxy series is added |
| 38 | Daily Treasury Statement cash balance | built | `dts_cash` (Fiscal Data operating_cash_balance, TGA closing balance) |
| 39 | DuckDB file export | built | `export_run_db()`, `run_tables()`, `tsp export-db FILE`: SQLite (standard library) for .sqlite or .db, DuckDB for .duckdb (optional `pip install tsppredictor[duckdb]`); temp file then rename, refuses to overwrite unless asked |
| 40 | AAII sentiment CSV (manual import) | built | `import_aaii()`, `tsp aaii-import FILE`: you save the member-only table; a row is accepted only if bullish + neutral + bearish = 100%; rejects are listed with the reason. The test file is a format fixture with made-up numbers, not AAII data |

Connector board: `connector_board()` shows the latest reading and change from the cache for each connector (`macro-context-board.html` from `tsp dec15-addons`); it never fetches.
