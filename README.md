![TSP Predictor cover](docs/cover.jpg)

# TSP Predictor

TSP Predictor is a local, educational tool that turns Thrift Savings Plan share prices into a walk-forward record of simple allocation rules and two statistical models. It is decision support for learning how those rules would have behaved under the real interfund-transfer limit.

It is not financial advice. It does not log into a TSP account, place trades, or promise an outcome. A signal is shown next to its out-of-sample record against buy-and-hold C, L 2050, always staying in G, and a static 60% C / 40% G mix. When the point estimate is below a baseline, the page says so.

## Quick start

Python 3.12 is required. From a checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
pip install -e .
tsp build
tsp serve
```

Open the address the server prints. It listens on 127.0.0.1 only.

`tsp build` reads `data/snapshot/` and writes `dist/`. It does not need a network. The first build fits the walk-forward models and is the slow step.

## Local dashboard

The **Fund reflection** is the first card on **Today**. It compares keeping an
allocation, using G as a stability reference, and reviewing market exposure. It
reports actual TSP share-price returns over 5 and 21 completed sessions. An
expandable table compares actual monthly index and fund returns published by TSP.
Neither table is an intraday quote feed.
Historical frequencies use consecutive non-overlapping 21-session windows
against G, require at least 40 complete comparisons, and use only comparable
post-benchmark-change history for I. These frequencies are not forecasts or odds
that a transfer will help. The research model details are collapsed separately.

Prices are marked historical if they are more than four Eastern calendar days
old; the screen rechecks that age when opened. For market freshness, refresh
the official TSP data with `tsp update` before building. Official release
headlines are optional:

```bash
tsp reflection-news  # explicit Federal Reserve and BLS RSS fetch, no API key
tsp build            # offline; includes eligible cached headlines on Today
```

Headline topics are mapped to plausible fund exposures, not bullish/bearish
scores. The app names the source and publication date, does not treat headlines
as a market reaction, and never feeds them to the model. Failed fetches retain
the last valid local cache. Retrievals expire after 48 hours and headlines
expire after 21 days; missing or expired news never implies neutral markets.
News is printed as display context only; to reproduce identical HTML, preserve
the input news cache and take account of the build clock. Technical backtests
and purchase/transfer decisions remain separate.

The **History lab** separates factual, bundled TSP.gov monthly fund returns from the experimental model backtests. It opens to the trailing 120 completed calendar months, lets you choose a fund and month range, and can display either the official monthly return or compounded wealth for the selected range. Newer funds retain explicit missing months and their first available month rather than treating absent history as a zero return.

The **Scoreboard** only shows historical out-of-sample backtests. Its daily/monthly and lag selectors switch to the corresponding stored curve and disclose the associated horizon; daily lag is stated in daily sessions, while monthly lag is stated in monthly rows. Those curves are not forecasts or recommendations.

Optional refresh of the TSP.gov files (one download per file, at most once per Eastern calendar day unless `--force`):

```bash
tsp update
tsp update --extras          # Tier B/C files into data/cache/, which is gitignored
tsp update --extras --news   # also the optional GDELT tone file
```

If validation fails, the previous snapshot is left in place.

Optional local check, for cron or Task Scheduler. It only writes `dist/data/alert.json` and `data/user/last_signal.json`:

```bash
# cron, weekdays at 7:00 Eastern is a local choice; this example is 11:00 UTC
0 11 * * 1-5 cd /path/to/TSPPredictor && /path/to/TSPPredictor/.venv/bin/tsp check
```

Windows Task Scheduler: a daily task whose program is the `tsp` executable and whose argument is `check`, starting in the repository directory.

A decision journal on disk:

```bash
tsp journal add --date 2026-10-06 --fund C --reason "held the lifecycle fund" --confidence 0.4
```

That file is `data/user/journal.jsonl`. The dashboard keeps a separate journal in the browser's local storage. Both use the same versioned interchange document:

```bash
tsp journal export --path /tmp/tsp-journal.json
tsp journal preview --path /tmp/tsp-journal.json  # shows new notes, duplicates, and conflicts; writes nothing
tsp journal import --path /tmp/tsp-journal.json   # appends only new notes and saves a timestamped local backup first
```

By default, imports never replace a local note (`--on-conflict keep-local`); pass `--on-conflict prefer-incoming` (or choose **Import and prefer incoming** in the browser) to replace conflicting entries after saving a backup. An identical stable id is a duplicate; an id with different date, fund, reason, confidence, or tags is a conflict. The browser uses the same document, previews its additions/duplicates/conflicts, asks before merging new notes, and retains a browser-local pre-import copy. Journal operations are local notes only: they never access a TSP account or submit a transfer.

## Rules the engine models

Sources: [how to change TSP investments](https://www.tsp.gov/how-to-change-your-tsp-investments/), [5 CFR 1601.32](https://www.ecfr.gov/current/title-5/section-1601.32), [share-price calculation](https://www.tsp.gov/share-price-calculation/), and the [April 24, 2008 Federal Register](https://www.govinfo.gov/content/pkg/FR-2008-04-24/html/E8-8957.htm) notice of the two-per-month limit, effective May 1, 2008. The text snapshots live in `data/snapshot/rules/`.

- Each calendar month, an account gets two unrestricted interfund transfers, counted on the **posting date**. Civilian and uniformed accounts are separate.
- A request before noon Eastern on a TSP business day posts that day. A request at noon or later, or on a closed day, posts the next TSP business day. A request after noon on the last business day of a month posts next month and counts against that next month.
- After two unrestricted transfers, a later request is accepted only when it does not decrease G and does not increase F, C, S, or I. A move to 100% G qualifies. So does a partial move that only raises G. Rejected requests do not count. Extra G-only moves after the limit do not increase the unrestricted counter. The first two transfers count even if they move into G.
- The price applied is the posting-date close. There is no fee for these moves. The Mutual Fund Window is out of scope.
- The initial allocation in a backtest is an investment election. It does not consume a transfer or the execution lag. Later changes do.
- Default execution lag is one TSP session. A signal at the close of day t posts at the close of t+1 and earns its first return on t+2. Lag 2 is the after-noon case. The engine never earns the new mix on the signal day.
- Historical business days are the dates in the share-price file. That file is closed on Columbus Day and Veterans Day, and it also omits some NYSE-only closures. Dates after the last price are a **projected** calendar: weekdays, minus NYSE holidays, plus Columbus Day and Veterans Day.

The limit exists to discourage frequent trading. The app is for looking at a record, not for generating more transfers.

## Data

| Tier | What | Where | License / note |
| --- | --- | --- | --- |
| A | TSP daily share prices (2003–2026), monthly and annual returns (1987–2026), retired L funds, 56 cited events, Fed H.15, BLS CPI and unemployment, Caldara-Iacoviello GPR, NBER dates, rule texts | `data/snapshot/`, committed | TSP.gov public pages; H.15 and BLS public series; GPR is CC BY (Caldara and Iacoviello, 2022, American Economic Review); NBER public dates. See `data/snapshot/SOURCES.md`. |
| B | FRED exploration copies, Fama-French, Shiller, NY Fed recession probabilities | `data/cache/` only, gitignored | FRED's machine-learning terms do not allow training models on FRED. Fetchers save a note and the trainers do not read those files. NY Fed probabilities are forward-dated and, if used, are shifted back 12 months. |
| C | Cboe VIX | `data/cache/` only, gitignored | Local use. If the file is absent, `vol_level` is 20-session realized volatility of the C Fund. |

`MANIFEST.csv` lists Tier B and C paths that are not in the snapshot. Missing paths are expected. A hash mismatch on a file that is present is an error.

BLS CPI and unemployment for 2025-10 are blank in the bundled file (the statistical-agency gap). The pipeline does not interpolate that month. The 2026 annual row is a partial year through 2026-09.

NBER recession dates are an evaluation flag only. They are not model features.

## Methodology

Features at date t use prices through the close of t and macro releases dated as available by t. CPI and unemployment become available on their actual BLS release dates from `data/snapshot/macro/primary/bls_release_calendar.csv` (offline; shutdown-delayed releases stay invisible until they were really published, and months before the calendar's coverage use a conservative fallback day), H.15 on the next weekday, and the daily GPR index one calendar day later. Scalers, calibration, and the small hyperparameter search are fit inside each training fold.

The label is the fund with the highest excess return over G across the next h sessions, starting after the lag. h is 21 sessions on the daily cadence and 1 month on the monthly cadence. A 63-session daily horizon is also scored at lags 1 and 2, so every strategy has a like-for-like lag comparison. G wins when every risky excess is negative. Funds that do not exist yet are ignored.

Models, in the same backtester:

- Buy-and-hold C, L 2050 (only where it has a price), always G, a static 60/40 mix, and a monthly rebalance of that mix.
- Rules: 10-month moving average, dual momentum, yield curve plus trend, a volatility target, and Sell-in-May as a straw man.
- L2 logistic regression, multinomial over G, F, C, S, and I.
- HistGradientBoosting with shallow trees. The 63-session run skips this model to keep the build short; the 21-session and monthly runs include it.
- An ensemble that averages the calibrated logistic probabilities, the boosting probabilities, and the best rule. The rule's probability is its hit rate on the purged past. The best rule is chosen from that same past.

Walk-forward uses an expanding window of at least five years, refit monthly (daily models) or annually (monthly models). Training labels whose price window reaches the test date are purged, and another h+lag decision rows are embargoed. Sigmoid calibration uses the last year of the fold. Every configuration is written to `dist/data/trials.json`. That count enters the deflated Sharpe ratio (Bailey and López de Prado, 2014).

An accepted mixed-allocation interfund transfer resets the allocation at the posting close. It then retains those holdings until the next accepted post, so its weights drift with fund prices; it is not silently rebalanced every session. The output records both lag-1 and lag-2 results and exposes like-for-like lag comparisons in `dist/data/meta.json`. Those comparisons are historical sensitivity evidence, not forecasts or recommendations.

A verdict is **Beat** only when excess compound growth is positive, the 90% block-bootstrap interval lies entirely above zero, and the deflated Sharpe is at least 0.95. **Underperformed** means the point estimate is negative and the interval lies entirely below zero. Everything else is **Inconclusive**. A negative point estimate is still stated in words when the verdict is Inconclusive.

Why timing usually loses: the independent record assembled by Barfield Financial for 2019 did not show the tracked TSP allocation services ahead of simply holding the C Fund, and many advertised records are backtests rather than live results. Morningstar's 2025 Mind the Gap study found that investor timing subtracted about 1.2 percentage points a year from fund returns over the decade through 2024. This project is a way to test an idea against those baselines with the transfer rule enforced.

## Nov 22 additions

See `docs/NOV22_IDEA_PACK.md` for the full checklist. In short:

- `tsp verify` rechecks every SHA-256 in `dist/data/build-manifest.json`; `tsp serve` re-verifies and the page shows a provenance badge. `tsp reproduce` rebuilds into `data/cache/reproduce` and confirms the outputs match (timing fields excluded).
- `tsp journal add --tags`, `journal list [--tag TAG]`, `journal diff --path FILE`, `journal stats --path FILE`, `journal review --month YYYY-MM`, `journal calibration [--html card.html]`, `journal sync --folder DIR`, and `journal import --path FILE --on-conflict prefer-incoming` (always after a backup). Interchange files carry the not-advice notice.
- `tsp ift log --date YYYY-MM-DD --from MIX --to MIX [--g-only]` and `tsp ift summary --month YYYY-MM`: a personal diary of the two monthly transfers (never submits anything).
- `tsp releases` and release-day notes in `tsp check`; `tsp vintage-replay`.
- Optional connectors, all off until installed/configured: ALFRED (`FRED_API_KEY`), BLS ICS, Fed H.15 DDP (`tsp update --h15`), Narwhals, Pointblank, whylogs, MLflow (`MLFLOW_TRACKING_URI`), Obsidian and Evidence.dev exports (`tsp export obsidian|evidence`), and LocalSend (`tsp export localsend --host <private LAN IP>`; loopback/private addresses only, CGNAT, multicast and link-local are refused).
- For a local BLS schedule use `tsp update --ics-file /path/to/bls.ics` (offline); for a calendar-only BLS fetch use `tsp update --skip-tsp --release-calendar`. The validated upcoming schedule is cached locally with source type and SHA-256 and used only by `tsp releases` and the display alerts in `tsp check`. It does not alter the bundled historical calendar, report/model inputs, or verified builds. A local ICS is user-supplied, not proof of publication.
- The personal IFT diary uses the actual posting date. The first two logged postings in each month count even if one only reallocates to G. The `--g-only` classification is supplied by the user. Summaries recalculate legacy logs without rewriting old entries.

Obsidian exports use a stable filename derived from each journal entry ID. Re-export updates the same entry, even after editing its contents; older date-and-reason-named files are left untouched.

## Privacy

Nothing is transmitted. There is no account, no telemetry, and no API key in the repository. A balance and a retirement year, if you type them, stay in the browser's local storage. `tsp journal add`, `tsp ift log`, and `tsp check` write under `data/user/`, which is gitignored, along with `data/cache/` and `.env`. Dollar figures on the page are labeled hypothetical and default to $100,000.

## Limitations

- Macro values are the latest vintage, not the first print that was available on the day, unless ALFRED first prints are cached (`FRED_API_KEY` plus `tsp update --alfred --skip-tsp`). Release *timing* is real either way. `dist/data/meta.json` records the vintage status and a vintage gap report.
- Daily history starts in 2003. Monthly history starts in 1987. S and I start in 2001. L 2050 starts in 2011.
- The I Fund's benchmark change on 2024-10-30 is flagged, and buy-and-hold I is reported before and after that date. Fair-value pricing means a one-day reversal rule on I is not a tradable edge; the diagnostic flags the toy version of that rule.
- Event studies have small samples. Each event is different.
- Regime labels, including the optional Gaussian mixture, describe the past. They are not a forecast.
- Turn-of-month and pre-holiday flags follow a scheduled calendar, so an unscheduled closure can disagree with the price file.
- The cover and the UI reference sheet in `docs/` follow the art direction for this project. The dashboard itself is HTML, CSS, and SVG, not a screenshot.
- Click is pinned to 8.1.8. Typer 0.12.5 treats options that take a value as flags on Click 8.2 and later, which breaks `tsp serve --port` and `tsp journal add`.

## Adding headlines or events

Headlines are optional and currently API-only. Pass a DataFrame with `date` and
`headline` columns to `tsppredictor.features.pipeline.build_features(..., headlines=frame)`.
For example, load this CSV manually with `pandas.read_csv`; `tsp build` does not
automatically read `data/user/headlines.csv`:

```text
data/user/headlines.csv
date,headline
2026-03-02,Markets reopen after a weekend headline
```

The tone features lag one day and are not in the default model matrix.

Events belong in `data/snapshot/events.csv` with a unique `event_id`, a `category`, a `first_reaction_tsp_date` on a real TSP session, and an `https://` `source_url`. Rebuild after editing. Do not add an event whose reaction date you only know with later information if you want the study to stay point-in-time.

## UI reference

The component sheet used for color, badges, the gauge, and the explanation card is `docs/ui-art-reference.jpg`. The transfer meter in the app shows two unrestricted transfers and then G-only. It does not show a six-transfer budget.

## Dec 26 additions

See `docs/DEC26_IDEA_PACK.md`. In short: CLI startup rechecks `data/snapshot/MANIFEST.csv` hashes; backtests still enforce the two-IFT monthly limit and now audit that quota; `tsp dec26-addons` writes the offline desks; `tsp lookahead-leak` poisons future prices and checks that past features do not move. Optional Dec 26 connectors stay off until `enabled=True`.

## Dec 24 additions

See `docs/DEC24_IDEA_PACK.md`. Today shows a noon-ET cutoff countdown and a G-only transfer reminder. The scoreboard adds max months underwater and mutes Sharpe when the active regime bucket has fewer than 30 out-of-sample days. `tsp vintage-replay --delay 1` is the missed-noon stress. `tsp dec24-addons` writes the offline add-on pages.

## Offline research lab

The research lab is separate from the forecast dashboard. It uses selected
local public-source captures or fictional data, never connects to accounts or
data providers, and does not alter the scoring engine or add a trade workflow.

```bash
tsp research-lab tests/fixtures/daily_lab/workbench.json > research.html
tsp research-lab tests/fixtures/daily_lab/workbench.json --item 175
python -m tsppredictor.daily_lab --help
```

Open `research.html` in a browser to see the script-free witness cards and
charts. The fixture covers vintage-safe replay, series lineage, return units,
and isolated provider payload adapters. The educational snapshot store
requires an explicit folder and is not wired to the production dashboard.
The file-selection witness does not enumerate, copy, or export notes.
Arrow and Pandera use optional locally installed libraries. Embedded chart
data and the static Quarto handoff do not require remote scripts; third-party
rendering and credentials are not invoked by the lab.
