# Ten-census audit 2026-11-29: grummpy/TSPPredictor

- Scanned revision: `2798d68cef4c` (origin/main, 2026-11-29)
- Fix branch: `grok/census-2026-11-29`
- Method: The PAPM plan gate. Exact inventory of every tracked file (91 artifacts), 10 batches of at most 10, one byte-hashed reduction record per batch, and a coverage ledger of 910 artifact x census rows: 460 covered, 450 NOT_APPLICABLE with a reason. 100% coverage.
- Same method and file layout as the Nov 28 ten-census audit (open census PR, `docs/audits/2026-11-28/`).

## Counts

Sites are the places a census detector fired. Each one got a verdict: already correct, fixed on this branch, accepted (kept, with the reason in `sites.csv`), or NOT_APPLICABLE (the match is not the pattern the census is about).

| Census | What it looks for | Found | Already correct | Fixed | Accepted | NOT_APPLICABLE | Files scanned / N/A |
|---|---|---:|---:|---:|---:|---:|---:|
| 12.1 Single-Generation Rotation | a log rotates to a single .1/.previous file (or never rotates), so history is thrown away or grows forever | 3 | 1 | 0 | 0 | 2 | 46 / 45 |
| 12.2 Unkeyed Hash | a plain sha256 of a small, guessable user value, recoverable by hashing guesses | 8 | 1 | 0 | 0 | 7 | 46 / 45 |
| 12.3 Embedded Contact String | a User-Agent, contact address or repo link in outgoing requests that is wrong or set in many places | 10 | 1 | 0 | 2 | 7 | 46 / 45 |
| 12.4 Signal Handler | a SIGINT/SIGTERM/exit handler that forces exit code 0 or breaks cleanup | 1 | 0 | 0 | 1 | 0 | 46 / 45 |
| 12.5 Lock Recovery | a lock file or folder that cannot recover after a crash | 0 | 0 | 0 | 0 | 0 | 46 / 45 |
| 12.6 Outbound Field | a field that leaves the app (ICS, CSV, PDF, API) and its privacy class | 22 | 13 | 0 | 2 | 7 | 46 / 45 |
| 12.7 Startup-Only Watcher | a file watcher attached once at startup that misses folders added later | 0 | 0 | 0 | 0 | 0 | 46 / 45 |
| 12.8 Seed and Draw | a random seed, draw count or sample size not recorded in the output | 23 | 6 | 4 | 12 | 1 | 46 / 45 |
| 12.9 Size-as-Sameness | equal size or mtime treated as 'unchanged' instead of comparing a hash | 0 | 0 | 0 | 0 | 0 | 46 / 45 |
| 12.10 Clear-All Action | a bulk acknowledge, delete or reset with no logged reason and no undo | 12 | 0 | 0 | 0 | 12 | 46 / 45 |
| **Total** | | **79** | **22** | **4** | **17** | **36** | |

## Fixes on this branch

- `cea916b2674b` fix(honesty): record seed and block in the bootstrap result (census 12.8 Seed and Draw)  
  Sites: `tsppredictor/backtest/honesty.py:17`, `tsppredictor/backtest/honesty.py:18`, `tsppredictor/backtest/honesty.py:33`, `tsppredictor/backtest/honesty.py:35`. block_bootstrap_excess_cagr returned n_boot but not seed or block, so its 90% interval could not be reproduced from the result. Both are now returned.

Every fix has a test that fails before the change and passes after it; the full test suite passes on the branch.

## Accepted risks (recommendations, not changed here)

- **12.8 Seed and Draw**, `tsppredictor/build.py` line(s) 226: _compare keeps only excess_cagr/ci90 from the bootstrap, so the published ci90 does not say it came from 400 draws at seed 0. build.py is under open PR #10; pass n_boot/seed/block (now returned by honesty.py) into the row after it merges.
- **12.8 Seed and Draw**, `tsppredictor/studies.py` line(s) 392, 398, 404: fan_chart output gives percentiles but not the draw count, seed or block. studies.py is under open PR #10; add them to the dict after it merges.

Files touched by open PRs (#7, #8, #9, #10) were left alone so the census fixes stay separate; the risks above that name an open PR are deferred until it merges.

## Log history kept (12.1)

| File | Lines | Verdict | What leaves / what is kept |
|---|---|---|---|
| `tsppredictor/connectors/tracking.py` | 31 | ok | append-only run history (keeps all) |

## Outbound fields and privacy class (12.6)

| File | Lines | Verdict | What leaves / what is kept |
|---|---|---|---|
| `tsppredictor/connectors/alfred.py` | 71 | ok | public -> local CSV cache |
| `tsppredictor/connectors/exports.py` | 60 | ok | public-derived -> Evidence CSV |
| `tsppredictor/connectors/h15.py` | 52 | ok | public -> local CSV cache |
| `tsppredictor/connectors/localsend.py` | 59, 65 | accepted | personal -> LAN device (LocalSend) |
| `tsppredictor/data/ingest_macro.py` | 126, 145, 158 | ok | public -> local CSV cache |
| `tsppredictor/data/ingest_tsp.py` | 179, 202, 203, 204, 205 | ok | public -> local CSV cache |
| `tsppredictor/data/release_calendar.py` | 295 | ok | personal (optional email) -> BLS |
| `tsppredictor/report/static/app.js` | 678 | ok | personal -> user-saved JSON |

## Files here

- `inventory.csv`: every tracked file at the scanned revision, with bytes, sha256, class and batch.
- `batches/B###.json` + `reductions.csv`: one canonical-JSON reduction record per batch; `record_sha256` is the sha256 of the exact file bytes.
- `coverage.csv`: one row per artifact x census, `covered` or `NOT_APPLICABLE` with a reason.
- `sites.csv`: every detector hit with its verdict and reason. `findings.csv`: just the fixed and accepted ones.
- `census.json`: the totals above, machine-readable.
- `tool/`: the scanner, verdict table and ledger builder used for this run.

## Re-run

```bash
# Check this ledger as committed: hashes, one record per batch, 100% coverage
python3 docs/audits/2026-11-29/tool/ledger.py --verify docs/audits/2026-11-29

# Rebuild it from scratch at the scanned revision 
cp -r docs/audits/2026-11-29/tool /tmp/census-tool
git worktree add /tmp/census-src 2798d68cef4c
python3 /tmp/census-tool/scan10.py /tmp/census-src TSPPredictor /tmp/scan.json
python3 /tmp/census-tool/ledger.py /tmp/census-src TSPPredictor /tmp/scan.json /tmp/ledger
diff /tmp/ledger/reductions.csv docs/audits/2026-11-29/reductions.csv && echo identical
```
