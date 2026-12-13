# Dec 13, 2026 idea pack: TSP Predictor (section D)

Built on branch `grok/dec13-tsp-idea-pack`, stacked on PR #22 (`grok/dec10-tsp-idea-pack`, itself on #21). Merge #21, then #22, then this.

| What | Where |
|---|---|
| New code | `tsppredictor/dec13_pack.py`, `tsppredictor/connectors/dec13.py`, `scripts/swiftbar_tsp_freshness.5m.py` |
| Changed | `connectors/alfred.py` (retry with backoff + wait notes), `dec10_pack.SCORE_RESULTS` (+ `too_early`) |
| CLI | `tsp paper-trade [FUND]`, `tsp signal-flips`, `tsp assumptions [--out f.md]`, `tsp vintage-at DATE`, `tsp localsend-inbox DIR`, `tsp dec13-addons` |
| Tests | `tests/test_dec13_pack.py` (real snapshot; connector fixtures are trimmed real responses saved 2026-12-13; paper trades are fictional inputs; no network) |

Educational only, not advice. No TSP login, no money, nothing sent. Paper trades are hypothetical and are checked against the repo's own `TransferBook` (two unrestricted transfers a month, noon ET cutoff); rejected moves are logged as rejected.

**Totals: 40 ideas. 25 built, 15 skipped** (11 duplicates, 4 not buildable as specified).

## Improvements (9 built, 1 duplicate)

| # | Idea | Status | Where |
|---|---|---|---|
| I1 | Rule Hit-Rate Footnote | built | `rule_hit_rates()`, `rule_hit_rate_footnote()` (sample size and small-sample flag) |
| I2 | Vintage Date Picker | built | `vintage_as_of()` keeps only first prints published by the chosen date; `tsp vintage-at` |
| I3 | Journal Outcome Tags | built | `too_early` added to the Dec 10 self-score results; `outcome_tag_counts()` |
| I4 | Reliability Strip | built | `reliability_strip_svg()` per model (empty bins skipped, never drawn as zero) |
| I5 | Provenance Hash Tooltip | built | `provenance_span()` + `verify_manifest_hash()` (missing file = None, never "verified") |
| I6 | Window Disclosure Line | built | `window_disclosure()` |
| I7 | Alfred Backoff Note | built | `alfred.get_with_backoff()`: honours Retry-After, 2/4/8 s otherwise, prints a note; key never in the note |
| I8 | Drawdown Overlay | built | `drawdown_overlay_svg()` |
| I9 | Event Shading | built | `event_shading()` Plotly shapes from `events.csv` |
| I10 | History Gap Flagger | duplicate | `dec01.benchmark_gaps()`, `daily_lab.gaps()`, `monthly_history` never bridges gaps |

## Functions (4 built, 6 duplicates)

| # | Idea | Status | Where |
|---|---|---|---|
| F1 | fundCorrelationMatrix | duplicate | PR #21 `dec07_pack.fund_correlation_matrix()` |
| F2 | rollingSharpeView | built | `rolling_sharpe_view()` (excess over G) |
| F3 | drawdownRecoveryDays | duplicate | `dec01.drawdown_recovery_sessions()` |
| F4 | lifecycleGlidepathCompare | duplicate | `dec01.lifecycle_glide_compare()`, PR #21 `l_fund_glide_overlay()` |
| F5 | contributionPaceGauge | duplicate | `dec01.contribution_pace()` |
| F6 | inflationOverlay | duplicate | `dec01.real_return_lens()` |
| F7 | paperTradeLedger | built | `paper_trade()`, `paper_trade_ledger()` (append-only `data/user/paper_trades.jsonl`) |
| F8 | regimeLabelHistory | duplicate | PR #22 `dec10_pack.regime_history()` |
| F9 | signalFlipCounter | built | `signal_flip_counter()`; `tsp signal-flips` |
| F10 | assumptionCardsExport | built | `assumption_cards()` reads each assumption from the code that enforces it |

## Add-on programs (6 built, 4 skipped)

| # | Idea | Status | Where |
|---|---|---|---|
| A1 | Glidepath Visualizer | skipped: needs data | The repo has L fund returns, not allocation glide paths; not inventing allocations |
| A2 | Paper Trade Notebook | built | `paper_trade_notebook()` |
| A3 | Season Review Sheet | duplicate | PR #21 `quarterly_review_pdf()`, Dec 2 review packet |
| A4 | Signal Changelog | built | `signal_changelog()` (rule docstring as the why) |
| A5 | Assumption Cards | built | `assumption_cards_page()` (printable) |
| A6 | Fund Glossary Tips | duplicate | PR #21 `dec08_pack.glossary_page()` |
| A7 | Disagreement Heatmap | built | `disagreement_heatmap()` year x month |
| A8 | Freshness Menubar | built | `scripts/swiftbar_tsp_freshness.5m.py` (SwiftBar/xbar, native on Apple Silicon) |
| A9 | Backtest Replay Reel | built | `replay_reel()` slider page |
| A10 | Withdrawal Options Checklist | duplicate | PR #21 `dec08_pack.loan_withdrawal_page()` |

## Connectors (6 built, 4 skipped). All off unless `enabled=True`.

| # | Idea | Status | Where |
|---|---|---|---|
| C1 | FRED-MD Monthly | built | `fred_md` (no key) |
| C2 | BLS JOLTS | built | `bls_jolts` (optional `BLS_API_KEY`) |
| C3 | TreasuryDirect Auction Results | built | `treasury_auctions` via Treasury Fiscal Data API (no key). Note: results lag; recent rows can show no yield yet, kept as blank |
| C4 | Census Retail Sales | built | `census_marts` needs `CENSUS_API_KEY` (env only); returns "not configured" without it |
| C5 | MOVE Index Archive | skipped: no public source | ICE BofA MOVE is proprietary; no free official feed |
| C6 | Kenneth French Data Library | duplicate | `ingest_macro.fetch_fama_french()` |
| C7 | NY Fed Markets Data | built | `nyfed_rates` (SOFR, EFFR, OBFR, TGCR, BGCR; no key) |
| C8 | FOMC Statement Archive | duplicate | `connectors/dec02` `fomc_statements`, Fed monetary RSS in `reflection` |
| C9 | Atlanta Fed GDPNow | duplicate | `connectors/dec03` GDPNow |
| C10 | LocalSend Receiver | built | `localsend_inbox()`: validates phone CSVs and copies good ones aside; never moves or deletes originals |
