"""Nov 29 2026 connectors.

Every connector here is optional. Libraries are imported only when the function
is called; when one is missing the function says so (``available: False``) or
uses a small native fallback that is labelled as such. Nothing runs during
``tsp build`` and nothing touches the network.

Status (see docs/NOV29_CONNECTORS.md):
* arch, linearmodels, pingouin: native fallbacks built and tested; the library path runs when installed.
* nbstripout: native notebook stripper built and tested; the library is only needed for the git filter.
* Great Tables, Bokeh: used when installed, otherwise a plain HTML fallback or an "unavailable" result.
* Jupyter Book, Snakemake, DVC, nbQA: config generators only; the tools themselves are not installed here.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor import NOT_ADVICE

OPTIONAL = {"arch": "arch", "linearmodels": "linearmodels", "pingouin": "pingouin", "great_tables": "great_tables",
            "bokeh": "bokeh", "jupyter_book": "jupyter_book", "nbqa": "nbqa", "snakemake": "snakemake",
            "dvc": "dvc", "nbstripout": "nbstripout"}


def available(name: str) -> bool:
    return importlib.util.find_spec(OPTIONAL[name]) is not None


def status() -> dict:
    return {name: available(name) for name in OPTIONAL}


# --- 1 arch: check fan_chart with stationary / circular block bootstraps ----

def _native_stationary_terminals(rets: np.ndarray, horizon: int, n_boot: int, block: int, seed: int) -> np.ndarray:
    """Politis-Romano stationary bootstrap (geometric block lengths, mean ``block``), wrapping around."""
    rng = np.random.default_rng(seed)
    n = len(rets)
    logs = np.log1p(rets)
    p = 1.0 / block
    idx = np.empty((n_boot, horizon), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_boot)
    restart = rng.random((n_boot, horizon)) < p
    fresh = rng.integers(0, n, size=(n_boot, horizon))
    for t in range(1, horizon):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return np.exp(logs[idx].sum(axis=1))


def arch_check(returns: np.ndarray, *, horizon: int = 252, n_boot: int = 1000, block: int = 21, seed: int = 0) -> dict:
    """Terminal-wealth quantiles from a stationary bootstrap next to fan_chart()'s moving-block bootstrap."""
    from tsppredictor.studies import _fan_bands

    rets = np.asarray(returns, dtype=float)
    rets = rets[np.isfinite(rets)]
    qs = (0.1, 0.5, 0.9)
    engine = "native stationary bootstrap"
    if available("arch"):
        from arch.bootstrap import StationaryBootstrap

        bs = StationaryBootstrap(block, rets, seed=seed)
        terminals = []
        for data, _ in bs.bootstrap(n_boot):
            sample = np.asarray(data[0])
            reps = int(np.ceil(horizon / len(sample)))
            terminals.append(float(np.exp(np.log1p(np.tile(sample, reps)[:horizon]).sum())))
        terminals = np.asarray(terminals)
        engine = "arch.bootstrap.StationaryBootstrap"
    else:
        terminals = _native_stationary_terminals(rets, horizon, n_boot, block, seed)
    stationary = {f"p{int(q * 100)}": round(float(np.quantile(terminals, q)), 4) for q in qs}
    name = {252: "1y", 756: "3y", 1260: "5y"}.get(horizon)
    moving = _fan_bands(rets, n_boot, block, seed).get(name) if name else None
    gap = {k: round(stationary[k] - moving[k], 4) for k in stationary} if moving else None
    return {"engine": engine, "horizon": horizon, "stationary": stationary,
            "moving_block": {k: moving[k] for k in stationary} if moving else None, "difference": gap}


# --- 2 linearmodels: event regression with robust errors --------------------

def _ols_hc1(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    resid = y - x @ beta
    n, k = x.shape
    meat = (x * resid[:, None] ** 2).T @ x
    cov = xtx_inv @ meat @ xtx_inv * n / max(n - k, 1)
    return beta, np.sqrt(np.diag(cov))


def event_regression(prices: pd.DataFrame, event_dates: list[str], *, window: int = 20,
                     funds=("C", "S", "I", "F")) -> dict:
    """Daily excess over G regressed on 'inside a post-event window'. HC1 robust errors.

    Uses linearmodels PanelOLS (fund entity effects, clustered by fund) when installed; otherwise a
    pooled native OLS per fund with HC1 errors. Descriptive only.
    """
    index = pd.DatetimeIndex(prices.index)
    inside = np.zeros(len(index), dtype=bool)
    for d in event_dates:
        loc = index.searchsorted(pd.Timestamp(d))
        inside[loc: loc + window] = True
    rets = prices.pct_change()
    rows = []
    for fund in funds:
        if fund not in rets.columns:
            continue
        y = (rets[fund] - rets["G"]).to_numpy(dtype=float)
        ok = np.isfinite(y)
        x = np.column_stack([np.ones(ok.sum()), inside[ok].astype(float)])
        beta, se = _ols_hc1(y[ok], x)
        rows.append({"fund": fund, "event_effect": round(float(beta[1]), 8), "robust_se": round(float(se[1]), 8),
                     "t": round(float(beta[1] / se[1]), 3) if se[1] > 0 else None, "n": int(ok.sum()),
                     "event_sessions": int(inside[ok].sum())})
    out = {"engine": "native OLS, HC1", "rows": rows, "window": window, "n_events": len(event_dates)}
    if available("linearmodels"):
        from linearmodels.panel import PanelOLS

        frames = []
        for fund in funds:
            if fund in rets.columns:
                frames.append(pd.DataFrame({"fund": fund, "date": index, "y": rets[fund] - rets["G"], "event": inside.astype(float)}))
        panel = pd.concat(frames).dropna().set_index(["fund", "date"])
        fit = PanelOLS(panel["y"], panel[["event"]], entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
        out["panel"] = {"engine": "linearmodels PanelOLS", "event_effect": float(fit.params["event"]),
                        "se": float(fit.std_errors["event"])}
    return out


# --- 3 pingouin: readable tests for the seasonality panel -------------------

def seasonality_tests(prices: pd.DataFrame, funds=("C", "S", "I", "F")) -> dict:
    """Nov–Apr versus May–Oct monthly excess over G: Welch t-test and Cohen's d per fund."""
    from scipy import stats

    rets = prices.pct_change()
    period = pd.DatetimeIndex(prices.index).to_period("M")
    rows = []
    for fund in funds:
        if fund not in rets.columns:
            continue
        monthly = (rets[fund] - rets["G"]).groupby(period).sum(min_count=1).dropna()
        winter = monthly[[p.month in (11, 12, 1, 2, 3, 4) for p in monthly.index]].to_numpy()
        summer = monthly[[p.month in (5, 6, 7, 8, 9, 10) for p in monthly.index]].to_numpy()
        if len(winter) < 3 or len(summer) < 3:
            continue
        if available("pingouin"):
            import pingouin as pg

            res = pg.ttest(winter, summer, correction=True).iloc[0]
            t, pval, d, engine = float(res["T"]), float(res["p-val"]), float(res["cohen-d"]), "pingouin.ttest"
        else:
            res = stats.ttest_ind(winter, summer, equal_var=False)
            pooled = np.sqrt((winter.var(ddof=1) + summer.var(ddof=1)) / 2)
            t, pval, d, engine = float(res.statistic), float(res.pvalue), float((winter.mean() - summer.mean()) / pooled) if pooled else 0.0, "scipy Welch t-test"
        rows.append({"fund": fund, "nov_apr_n": int(len(winter)), "may_oct_n": int(len(summer)),
                     "t": round(t, 3), "p": round(pval, 4), "cohen_d": round(d, 3), "engine": engine,
                     "plain": f"{fund}: Nov–Apr minus May–Oct, t={t:.2f}, p={pval:.3f}, effect size d={d:.2f}."})
    return {"rows": rows, "note": "Many tests are run across the panel; a small p here can be chance. " + NOT_ADVICE}


# --- 4 Great Tables ---------------------------------------------------------

def report_table(frame: pd.DataFrame, title: str) -> dict:
    """An HTML table: Great Tables when installed, otherwise pandas' plain HTML (labelled)."""
    if available("great_tables"):
        from great_tables import GT

        return {"engine": "great_tables", "html": GT(frame).tab_header(title=title).as_raw_html()}
    return {"engine": "pandas fallback", "html": f"<h2>{title}</h2>" + frame.to_html(index=False, border=0)}


# --- 5 Bokeh ------------------------------------------------------------------

def bokeh_fan(fan: dict, out: Path) -> dict:
    """Interactive fan chart as a standalone HTML file (needs bokeh; resources inlined, no CDN)."""
    if not available("bokeh"):
        return {"available": False, "reason": "bokeh not installed: pip install bokeh"}
    if not fan.get("available"):
        return {"available": False, "reason": "no fan chart"}
    from bokeh.embed import file_html
    from bokeh.plotting import figure
    from bokeh.resources import INLINE

    names = list(fan["paths"])
    fig = figure(x_range=names, title="Resampled terminal wealth (not a forecast)", height=320)
    for q in ("p10", "p25", "p50", "p75", "p90"):
        fig.line(names, [fan["paths"][h][q] for h in names], legend_label=q)
    Path(out).write_text(file_html(fig, INLINE, "Fan chart"), encoding="utf-8")
    return {"available": True, "path": str(out)}


# --- 6 Jupyter Book -----------------------------------------------------------

def jupyter_book(dist: Path, out: Path) -> dict:
    """Write a Jupyter Book source folder (config, table of contents, one notebook per study).

    Building the printable book needs ``jupyter-book build <out>``; that tool is not installed here.
    """
    from tsppredictor.connectors.notebook import STUDIES, study_notebook

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "_config.yml").write_text("title: TSP Predictor study book\nauthor: TSP Predictor\nexecute:\n  execute_notebooks: 'off'\n", encoding="utf-8")
    written = []
    for study in STUDIES:
        try:
            nb = study_notebook(study, dist)
        except FileNotFoundError:
            continue
        (out / f"{study}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
        written.append(study)
    (out / "intro.md").write_text(f"# TSP Predictor studies\n\n{NOT_ADVICE}\n", encoding="utf-8")
    toc = "format: jb-book\nroot: intro\nchapters:\n" + "".join(f"- file: {s}\n" for s in written)
    (out / "_toc.yml").write_text(toc, encoding="utf-8")
    return {"path": str(out), "chapters": written, "build": "jupyter-book build " + str(out),
            "installed": available("jupyter_book")}


# --- 7 nbQA -------------------------------------------------------------------

def nbqa_commands(folder: str = "notebooks") -> dict:
    return {"installed": available("nbqa"),
            "commands": [f"nbqa ruff {folder}", f"nbqa pytest {folder} --nbval-lax"],
            "pre_commit": ("- repo: https://github.com/nbQA-dev/nbQA\n  rev: 1.9.0\n  hooks:\n"
                           "    - id: nbqa-ruff\n      args: [--fix]\n")}


# --- 8 Snakemake --------------------------------------------------------------

def snakefile(studies=("events", "gpr", "seasonality", "stress", "fan")) -> str:
    """A Snakefile that rebuilds only the studies whose snapshot inputs changed (generator only)."""
    rules = ["# Generated by TSP Predictor (Nov 29). STUB: `tsp lab study` does not exist yet, so these rules",
             "# show the dependency graph only. Until it does, `tsp build` rebuilds everything.",
             "SNAP = 'data/snapshot'", "", "rule all:", "    input: " + ", ".join(f"'dist/data/study-{s}.json'" for s in studies), ""]
    for s in studies:
        rules += [f"rule {s}:", "    input: SNAP + '/prices.parquet'" + (", SNAP + '/events.csv'" if s == "events" else ""),
                  f"    output: 'dist/data/study-{s}.json'", f"    shell: 'tsp lab study {s} --out {{output}}'", ""]
    return "\n".join(rules)


# --- 9 DVC ----------------------------------------------------------------------

def dvc_plan(snapshot: str = "data/snapshot") -> dict:
    """Commands to version the price snapshots with DVC (not run here; needs dvc and a remote)."""
    return {"installed": available("dvc"),
            "commands": ["dvc init", f"dvc add {snapshot}", f"git add {snapshot}.dvc .gitignore",
                         "dvc remote add -d local /path/to/backup  # any remote you control", "dvc push"],
            "note": "The bundled snapshot stays in git today; DVC is a choice for Chris, not set up."}


# --- 10 nbstripout --------------------------------------------------------------

def strip_outputs(notebook: dict) -> dict:
    """Remove outputs, execution counts and volatile metadata from a notebook dict (native nbstripout)."""
    nb = json.loads(json.dumps(notebook))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        meta = cell.get("metadata") or {}
        for key in ("execution", "collapsed", "scrolled", "ExecuteTime"):
            meta.pop(key, None)
        cell["metadata"] = meta
    for key in ("widgets", "signature"):
        nb.get("metadata", {}).pop(key, None)
    return nb


def strip_folder(folder: Path) -> list[str]:
    changed = []
    for path in sorted(Path(folder).rglob("*.ipynb")):
        before = json.loads(path.read_text(encoding="utf-8"))
        after = strip_outputs(before)
        if after != before:
            path.write_text(json.dumps(after, indent=1) + "\n", encoding="utf-8")
            changed.append(str(path))
    return changed
