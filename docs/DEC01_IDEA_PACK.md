# Dec 1, 2026 idea pack (TSP Predictor)

Educational decision support, not financial advice. Everything below runs offline; connectors stay off until called.
Code: `tsppredictor/dec01_pack.py`, `tsppredictor/connectors/dec01.py`. Tests: `tests/test_dec01_pack.py`. Benchmark: `scripts/bench_dec01.py`.

**I Fund benchmark fix (still open on main before this PR):** the TSP monthly CSV still names the I Fund benchmark column "EAFE". `benchmark_snapshot()` now finds the column by alias (`I Index`, `International Index`, `EAFE`) and labels the row with the period-correct index: MSCI EAFE through Oct 2024, then MSCI ACWI IMI ex USA ex China ex Hong Kong. Months up to the Oct 2024 break are still excluded. Gap months are listed instead of silently dropped.

| # | Item | Status | Where |
|---|---|---|---|
| I1 | Quarter (63-session) window in the reflection | Built | reflection.py `sixty_three`, template column |
| I2 | Per-feed last-good stamp and failures | Built | reflection_news.py `health` block (feed data stays untouched), `feed_health()`, `news_context()` feeds |
| I3 | Bootstrap band on the reflection card | Built | `bootstrap_band()` via daily_lab.bootstrap, shown under each fund |
| I4 | Label lint everywhere | Built (helper) | `lint_rendered()`; add-on pages are linted in tests |
| I5 | Quarter-end countdown | Built | `quarter_close_countdown()`, "N scheduled sessions to quarter close" on the card |
| I6 | Synced-folder warning in `tsp build` | Built | `synced_folder_warning()` called in build.py and `tsp dec01-addons` |
| I7 | Missing-month handling | Built | `benchmark_gaps()`; gap months shown in the table caption |
| I8 | Live ingest guard | Built | `guard_price_pull()` runs in `update_tsp()` before staging |
| I9 | Inventory on About | Built (helper) | `about_inventory()`; About page wiring left for a follow-up |
| I10 | Configurable news topics | Built | `tsppredictor/data/news_topics.json`, `load_topics()` with built-in fallback |
| F1 | `reflection_window_table` | Built | dec01_pack |
| F2 | `g_fund_gap` | Built | dec01_pack |
| F3 | `headline_overlap` | Built | dec01_pack |
| F4 | `quarter_close_countdown` | Built | dec01_pack |
| F5 | `vintage_alert` | Built | dec01_pack |
| F6 | `contribution_pace` (2026 limit $24,500) | Built | dec01_pack |
| F7 | `lifecycle_glide_compare` | Built | dec01_pack |
| F8 | `claim_source_audit` | Built | dec01_pack |
| F9 | `fund_spread_matrix` | Built | dec01_pack |
| F10 | `drawdown_recovery_sessions` | Built | dec01_pack |
| A1 | Quarter Close Notebook | Built | `quarter_close_notebook()`, `tsp dec01-addons` |
| A2 | Reflection Digest Draft (never sent) | Built | `reflection_digest_draft()`, written as a local DRAFT file |
| A3 | Stability vs Growth Viewer | Built | `stability_vs_growth()` |
| A4 | Payday Contribution Planner | Built | `payday_planner()`, `--ytd-cents --paydays-left` |
| A5 | FOMC Calendar Overlay | Built | `fomc_overlay_svg()` + `parse_fomc_ics()` |
| A6 | Real-Return Lens | Built | `real_return_lens()` (CPI levels from bls_preview or BEA) |
| A7 | Revision Heat Strip | Built | `revision_heat_strip()` over `vintage_alert()` |
| A8 | Fund Lineage Poster | Built | `fund_lineage_poster()` over daily_lab.lineage |
| A9 | Lab Fixture Builder | Built | `lab_fixture()` (https source + sha256 required) |
| A10 | Retirement Year Simulator | Built | `retirement_year_simulator()`, labelled illustration |
| C1 | FRASER archive | Built, off by default | parser + `fetch_fraser()` (needs your FRASER_API_KEY) |
| C2 | BEA NIPA tables | Built, off by default | parser + `fetch_bea_pce_price()` (needs BEA_API_KEY) |
| C3 | Fed H.15 context | Built | `h15_context()` on the existing connectors/h15.py frame |
| C4 | FOMC calendar ICS | Built | `parse_fomc_ics()` |
| C5 | DuckDB file plugin | Built | `query_rows()` (DuckDB if installed, SQLite otherwise; SELECT only) |
| C6 | Pandoc CLI | Built (optional tool) | `pandoc_render()`; clear message when Pandoc is missing |
| C7 | Plotly/Kaleido static export | Built | `chartspec_image()` with a plain SVG fallback |
| C8 | Apple Numbers export | Built | `write_xlsx()` (stdlib .xlsx that Numbers opens) |
| C9 | Finance connector (read-only) | Built | `outside_balances()` reads a local Finance export; no bank login |
| C10 | World Bank Indicators | Built | parser + public `fetch_world_bank()` |
