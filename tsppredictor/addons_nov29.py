"""Nov 29 2026 add-on pages.

Same rules as the Nov 27 add-ons: local files only, pages under ``dist/addons/``,
bundled Plotly from ``dist/vendor``. Descriptive tools, not investment advice.
The two buttons (baseline refresh and per-flag accept/keep) only work when the
dashboard is served by ``tsp serve``; they POST to loopback with the
``X-TSP-Local`` header, and every press is written to the acknowledgment log
with its reason.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tsppredictor.addons import _json_for_script, _page
from tsppredictor.studies import FAN_BLOCK, FAN_SEED, _fan_bands, sample_badge, study_sample_sizes

_POST = """async function tspPost(path, payload){
  const r = await fetch(path,{method:'POST',headers:{'X-TSP-Local':'1','Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(!r.ok){throw new Error('HTTP '+r.status+' (start the dashboard with tsp serve)');}
  return r.json();
}
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
"""


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape('' if c is None else str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table class='addon-table'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# --- 1 Baseline Manager -----------------------------------------------------

def baseline_manager(store: Path | None = None, *, data_as_of: str | None = None) -> dict:
    from tsppredictor.connectors.profiling import acknowledge_log, baseline_age, profile_history

    history = profile_history(store=store) if store else profile_history()
    return {"age": baseline_age(store, data_as_of=data_as_of) if store else baseline_age(data_as_of=data_as_of),
            "acks": acknowledge_log(store) if store else acknowledge_log(),
            "history": [{"data_as_of": r.get("data_as_of"), "flags": len(r.get("flags", [])), "file": r.get("_file")} for r in history]}


def baseline_manager_page(data: dict) -> str:
    body = """<section id='age'></section>
<h2>Refresh the baseline</h2>
<p>Refreshing makes the latest saved profile the baseline, so every current flag clears. Write down why.</p>
<label>Reason <input id='reason' size='60' maxlength='500' placeholder='e.g. checked the March gap against tsp.gov'></label>
<button id='refresh' type='button'>Refresh baseline</button> <span id='status' role='status'></span>
<h2>Acknowledgment log</h2><div id='acks'></div><h2>Saved profiles</h2><div id='hist'></div>"""
    script = _POST + f"""const d={_json_for_script(data)};
const a=d.age||{{}};
document.getElementById('age').innerHTML = a.exists ? `<p>Baseline set ${{esc(a.set_at)}} (${{esc(a.set_at_source)}}), <b>${{esc(a.days)}} days ago</b>; data as of ${{esc(a.baseline_data_as_of)}}${{a.data_days!=null?` (${{a.data_days}} data days behind)`:''}}.</p>`+(a.stale?`<p class='banner'>${{esc(a.hint)}}</p>`:'') : '<p>No baseline yet. Run tsp build.</p>';
document.getElementById('acks').innerHTML = d.acks.length ? '<ul>'+d.acks.map(x=>`<li>${{esc(x.at)}} · ${{esc(x.scope)}} · ${{esc((x.cleared||[]).join(', ')||'none')}} · ${{esc(x.reason||'(no reason)')}}</li>`).join('')+'</ul>' : '<p>No acknowledgments yet.</p>';
document.getElementById('hist').innerHTML = '<ul>'+d.history.map(h=>`<li>${{esc(h.data_as_of)}} · ${{h.flags}} flag(s)</li>`).join('')+'</ul>';
document.getElementById('refresh').onclick = async ()=>{{
  const reason=document.getElementById('reason').value.trim();
  const s=document.getElementById('status');
  if(!reason){{s.textContent='A reason is required.';return;}}
  try{{const r=await tspPost('/api/profile/acknowledge',{{reason}}); s.textContent=r.acknowledged?`Done: ${{r.cleared}} flag(s) cleared. Rebuild to see it.`:r.reason;}}catch(e){{s.textContent=e.message;}}
}};"""
    return _page("Baseline Manager", body, script, plotly=False)


# --- 2 Flag Review Queue ----------------------------------------------------

def flag_queue(store: Path | None = None) -> dict:
    from tsppredictor.connectors.profiling import acknowledge_log, explain_flag, profile_history

    latest = (profile_history(1, store) if store else profile_history(1)) or [{}]
    flags = latest[-1].get("flags", [])
    log = acknowledge_log(store) if store else acknowledge_log()
    decided = {}
    for entry in log:
        for item in entry.get("cleared", []) + ([entry["kept"]] if entry.get("kept") else []):
            decided[item] = {"scope": entry.get("scope"), "reason": entry.get("reason"), "at": entry.get("at")}
    return {"flags": [{**f, "text": explain_flag(f), "decision": decided.get(f"{f.get('fund')}:{f.get('flag')}")} for f in flags]}


def flag_queue_page(data: dict) -> str:
    body = "<p>Accept moves only that fund's baseline. Keep leaves the flag in place and saves your note.</p><div id='q'></div>"
    script = _POST + f"""const d={_json_for_script(data)};
const q=document.getElementById('q');
if(!d.flags.length){{q.innerHTML='<p>No current flags.</p>';}}
d.flags.forEach((f,i)=>{{
  const row=document.createElement('div'); row.className='card';
  row.innerHTML=`<p><b>${{esc(f.fund)}}</b> · ${{esc(f.flag)}}<br>${{esc(f.text)}}</p>`+(f.decision?`<p>Last decision: ${{esc(f.decision.scope)}} (${{esc(f.decision.reason)}})</p>`:'')+
   `<input id='n${{i}}' size='50' maxlength='500' placeholder='note (required)'> <button data-a='accept'>Accept</button> <button data-a='keep'>Keep</button> <span role='status'></span>`;
  row.querySelectorAll('button').forEach(b=>b.onclick=async()=>{{
    const reason=document.getElementById('n'+i).value.trim(); const s=row.querySelector('[role=status]');
    if(!reason){{s.textContent='Add a note first.';return;}}
    try{{const r=await tspPost(b.dataset.a==='accept'?'/api/profile/accept-one':'/api/profile/keep',{{fund:f.fund,flag:f.flag,reason}}); s.textContent=JSON.stringify(r);}}catch(e){{s.textContent=e.message;}}
  }});
  q.appendChild(row);
}});"""
    return _page("Flag Review Queue", body, script, plotly=False)


# --- 3 Fan Chart Lab --------------------------------------------------------

LAB_DRAWS = (300, 1000, 2000)
LAB_BLOCKS = (5, 21, 63)
LAB_SEEDS = (0, 1, 2)


def fan_lab(returns: np.ndarray, fund: str) -> dict:
    rets = np.asarray(returns, dtype=float)
    rets = rets[np.isfinite(rets)]
    grid = {}
    for n in LAB_DRAWS:
        for b in LAB_BLOCKS:
            for s in LAB_SEEDS:
                if len(rets) >= b + 5:
                    grid[f"{n}|{b}|{s}"] = _fan_bands(rets, n, b, s)
    return {"fund": fund, "draws": list(LAB_DRAWS), "blocks": list(LAB_BLOCKS), "seeds": list(LAB_SEEDS), "grid": grid}


def fan_lab_page(lab: dict) -> str:
    def sel(name, values, default):
        opts = "".join(f"<option{' selected' if v == default else ''}>{v}</option>" for v in values)
        return f"<label>{name} <select id='{name}'>{opts}</select></label> "
    body = (f"<p>Fund {html.escape(lab['fund'])}. Precomputed at build time; pick draws, block length and seed.</p>"
            + sel("draws", lab["draws"], 2000) + sel("block", lab["blocks"], FAN_BLOCK) + sel("seed", lab["seeds"], FAN_SEED)
            + "<div id='chart' class='chart' role='img' aria-label='Fan chart bands'></div>"
            + "<p>Resampled history, not a forecast. Rebuild any setting exactly with <code>tsp lab fan --n-boot N --block B --seed S</code>.</p>")
    script = f"""const L={_json_for_script(lab)};
function draw(){{
  const k=[draws.value,block.value,seed.value].join('|'); const g=L.grid[k]; if(!g)return;
  const h=Object.keys(g); const tr=q=>({{x:h,y:h.map(x=>g[x][q]),name:q,mode:'lines+markers'}});
  Plotly.react('chart',['p10','p25','p50','p75','p90'].map(tr),{{yaxis:{{title:'Terminal wealth per $1'}}}},{{displayModeBar:false}});
}}
['draws','block','seed'].forEach(id=>document.getElementById(id).onchange=draw); draw();"""
    return _page("Fan Chart Lab", body, script)


# --- 4 Best Days Explorer ---------------------------------------------------

def best_days_page(best: dict | None) -> str:
    if not best:
        return _page("Best Days Explorer", "<p>No policy path in this build.</p>", plotly=False)
    rows = lambda items: [[r["date"], f"{r['c_return'] * 100:.2f}%", f"{r['g_share'] * 100:.0f}%"] for r in items]  # noqa: E731
    body = ("<p>The best and worst C Fund sessions in the out-of-sample period, with the G share the ensemble held on each.</p>"
            "<h2>Best sessions</h2>" + _table(["Date", "C return", "G share"], rows(best["best"]))
            + "<h2>Worst sessions</h2>" + _table(["Date", "C return", "G share"], rows(best["worst"])))
    return _page("Best Days Explorer", body, plotly=False)


# --- 5 Data Gap Calendar ----------------------------------------------------

ODD_MOVE = 0.10


def data_gap_calendar(prices: pd.DataFrame, funds=("G", "F", "C", "S", "I")) -> dict:
    """Per fund and month: missing days inside the history, non-positive prices, and moves over 10%."""
    out = {"months": [], "funds": {}, "odd_move": ODD_MOVE}
    period = pd.DatetimeIndex(prices.index).to_period("M")
    months = sorted(set(period))
    out["months"] = [str(m) for m in months]
    for fund in funds:
        if fund not in prices.columns:
            continue
        raw = pd.to_numeric(prices[fund], errors="coerce")
        started = raw.notna().cummax()
        missing = raw.isna() & started
        nonpos = raw.notna() & (raw <= 0)
        moves = raw.ffill().pct_change().abs() > ODD_MOVE
        frame = pd.DataFrame({"missing": missing, "nonpositive": nonpos, "odd": moves}, index=prices.index)
        counts = frame.groupby(period).sum()
        total = counts.sum(axis=1).reindex(months, fill_value=0)
        out["funds"][fund] = {"total": [int(v) for v in total],
                              "missing": int(missing.sum()), "nonpositive": int(nonpos.sum()), "odd": int(moves.sum())}
    return out


def data_gap_page(cal: dict) -> str:
    body = ("<p>Each cell counts missing days inside the history, zero or negative prices, and one-day moves over "
            f"{int(cal['odd_move'] * 100)}%. Blank means nothing odd.</p><div id='chart' class='chart' role='img' aria-label='Data gap heatmap'></div>"
            + _table(["Fund", "Missing", "Non-positive", "Moves over 10%"],
                     [[f, v["missing"], v["nonpositive"], v["odd"]] for f, v in cal["funds"].items()]))
    script = f"""const c={_json_for_script(cal)};
const f=Object.keys(c.funds);
Plotly.newPlot('chart',[{{type:'heatmap',x:c.months,y:f,z:f.map(k=>c.funds[k].total.map(v=>v||null)),colorscale:'Reds'}}],{{margin:{{l:40}}}},{{displayModeBar:false}});"""
    return _page("Data Gap Calendar", body, script)


# --- 6 Study Confidence Badges ----------------------------------------------

def confidence_badges(report: dict) -> dict:
    rows = study_sample_sizes(report)
    return {"rows": rows, "counts": {s: sum(1 for r in rows if r["size"] == s) for s in ("small", "medium", "large")}}


def confidence_page(data: dict) -> str:
    rows = [[r["path"], r["label"], r["n"], r["size"] + (" (below minimum, greyed out)" if r["below_minimum"] else "")]
            for r in data["rows"]]
    body = ("<p>Every study with the count behind it. Small is under 20, large is 60 or more; under 5 the study is greyed out "
            "and should not be read at all.</p>" + _table(["Study", "Group", "n", "Sample"], rows))
    return _page("Study Confidence Badges", body, plotly=False)


# --- 7 Profile History Chart ------------------------------------------------

def profile_history_chart(history: list[dict], acks: list[dict]) -> dict:
    """Extends the Nov 27 Profile Timeline: same std series, plus acknowledgment markers and the last diff."""
    from tsppredictor.addons import profile_timeline
    from tsppredictor.connectors.profiling import profile_diff

    timeline = profile_timeline(history)
    diff = profile_diff(history[-2], history[-1]) if len(history) >= 2 else []
    return {**timeline, "acks": [{"at": a.get("at"), "baseline_data_as_of": a.get("baseline_data_as_of"),
                                  "scope": a.get("scope")} for a in acks], "last_diff": diff}


def profile_history_page(data: dict) -> str:
    rows = [[r["fund"], r.get("change") or "", (r.get("ret_std") or {}).get("a"), (r.get("ret_std") or {}).get("b"),
             r.get("std_ratio")] for r in data["last_diff"]]
    body = ("<div id='chart' class='chart' role='img' aria-label='Return std per fund across saved profiles'></div>"
            "<h2>Last two profiles</h2>" + _table(["Fund", "Change", "Std before", "Std now", "Ratio"], rows))
    script = f"""const t={_json_for_script(data)};
const shapes=t.acks.filter(a=>a.baseline_data_as_of&&t.labels.includes(a.baseline_data_as_of)).map(a=>({{type:'line',xref:'x',yref:'paper',x0:a.baseline_data_as_of,x1:a.baseline_data_as_of,y0:0,y1:1,line:{{dash:'dot'}}}}));
Plotly.newPlot('chart',Object.entries(t.series).map(([k,v])=>({{x:t.labels,y:v,name:k,mode:'lines+markers'}})),
{{shapes,yaxis:{{title:'Std of daily returns'}},xaxis:{{title:'Saved profile (dotted = baseline acknowledged)'}}}},{{displayModeBar:false}});"""
    return _page("Profile History Chart", body, script)


# --- 8 Seasonality Month Card -----------------------------------------------

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def seasonality_card(seasons: dict) -> dict:
    table = {}
    for cell in seasons.get("months", seasons.get("cells", [])):
        table.setdefault(cell["month"], {})[cell["fund"]] = {"mean": cell.get("mean_excess"), "n": cell.get("n"),
                                                             "sample": cell.get("sample") or sample_badge(cell.get("n"))}
    return {"rows": [{"month": MONTHS[m - 1], "funds": table[m]} for m in sorted(table)], "note": seasons.get("note")}


def seasonality_card_page(card: dict) -> str:
    funds = ("F", "C", "S", "I")
    rows = []
    for r in card["rows"]:
        cells = []
        for f in funds:
            c = r["funds"].get(f) or {}
            mean = "" if c.get("mean") is None else f"{c['mean'] * 100:+.2f}%"
            cells.append(f"{mean} (n={c.get('n', 0)}, {c.get('sample', {}).get('size', '')})")
        rows.append([r["month"], *cells])
    body = ("<p>Average monthly return over G for each calendar month, with how many years sit behind it. "
            "Many cells are tested at once, so some will look strong by chance.</p>"
            + _table(["Month", *[f"{f} minus G" for f in funds]], rows)
            + (f"<p>{html.escape(card['note'])}</p>" if card.get("note") else ""))
    return _page("Seasonality Month Card", body, plotly=False)


# --- 9 G vs F Side by Side --------------------------------------------------

def g_vs_f_plain(harbor: dict) -> dict:
    rows = []
    for r in harbor.get("f_drawdown_by_window") or []:
        f_dd, g_dd = r.get("f_max_drawdown"), r.get("g_max_drawdown")
        sentence = None
        if f_dd is not None and g_dd is not None:
            sentence = (f"From {r.get('start')} to {r.get('end')}, F fell as much as {abs(f_dd) * 100:.1f}% from a high; "
                        f"G's worst drop was {abs(g_dd) * 100:.1f}%.")
        rows.append({**r, "sentence": sentence})
    return {"rows": rows, "note": harbor.get("note")}


def g_vs_f_page(data: dict) -> str:
    pct = lambda v: "" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    table = _table(["Window", "Dates", "F total", "F worst drop", "G total", "G worst drop"],
                   [[r["id"], f"{r.get('start')} to {r.get('end')}", pct(r.get("f_total_return")), pct(r.get("f_max_drawdown")),
                     pct(r.get("g_total_return")), pct(r.get("g_max_drawdown"))] for r in data["rows"]])
    sentences = "".join(f"<li>{html.escape(r['sentence'])}</li>" for r in data["rows"] if r.get("sentence"))
    body = (f"<p>{html.escape(data.get('note') or '')}</p><ul>{sentences}</ul>" + table
            + "<p>The Rate-Rise Window Atlas has the charts; this page is the plain-language version.</p>")
    return _page("G vs F Side by Side", body, plotly=False)


# --- 10 Reproduce This Chart -----------------------------------------------

def reproduce_fan(prices: pd.DataFrame, fund: str, settings: dict) -> dict:
    """Rebuild a fan chart from saved settings and say whether it matches."""
    from tsppredictor.studies import fan_chart

    rets = prices[fund].pct_change().to_numpy(dtype=float)
    return fan_chart(rets, pd.DatetimeIndex(prices.index), n_boot=int(settings["n_boot"]), seed=int(settings["seed"]),
                     block=int(settings["block"]))


def reproduce_check(prices: pd.DataFrame, today: dict) -> dict:
    fan = today.get("fan") or {}
    if not fan.get("available"):
        return {"checked": False, "reason": "no fan chart in today.json"}
    again = reproduce_fan(prices, today["fund"], fan["settings"])
    return {"checked": True, "fund": today["fund"], "settings": fan["settings"], "matches": again["paths"] == fan["paths"]}


def reproduce_page(check: dict) -> str:
    if not check.get("checked"):
        return _page("Reproduce This Chart", f"<p>{html.escape(check.get('reason', ''))}</p>", plotly=False)
    s = check["settings"]
    cmd = f"tsp lab fan --fund {check['fund']} --n-boot {s['n_boot']} --block {s['block']} --seed {s['seed']}"
    body = (f"<p>Today's fan chart for {html.escape(check['fund'])} was rebuilt from its saved settings at build time: "
            f"<b>{'identical' if check['matches'] else 'DIFFERENT'}</b>.</p>"
            f"<p>Rebuild it yourself:</p><pre>{html.escape(cmd)}</pre>"
            + _table(["Setting", "Value"], [[k, v] for k, v in s.items()]))
    return _page("Reproduce This Chart", body, plotly=False)


# --- build hook -------------------------------------------------------------

def write_nov29_pages(dist: Path, *, prices: pd.DataFrame, today: dict, report: dict, seasons: dict, harbor: dict,
                      history: list[dict], store: Path | None = None) -> list[str]:
    from tsppredictor.connectors.profiling import acknowledge_log

    dist = Path(dist)
    folder = dist / "addons"
    folder.mkdir(parents=True, exist_ok=True)
    fund = today.get("fund") or "C"
    payloads = {
        "baseline-manager": baseline_manager(store, data_as_of=today.get("data_as_of")),
        "flag-queue": flag_queue(store),
        "fan-lab": fan_lab(prices[fund].pct_change().to_numpy(dtype=float), fund),
        "data-gaps": data_gap_calendar(prices),
        "confidence-badges": confidence_badges(report),
        "profile-history": profile_history_chart(history, acknowledge_log(store) if store else acknowledge_log()),
        "seasonality-card": seasonality_card(seasons),
        "g-vs-f": g_vs_f_plain(harbor),
        "reproduce": reproduce_check(prices, today),
    }
    pages = {
        "baseline-manager.html": baseline_manager_page(payloads["baseline-manager"]),
        "flag-queue.html": flag_queue_page(payloads["flag-queue"]),
        "fan-lab.html": fan_lab_page(payloads["fan-lab"]),
        "best-days.html": best_days_page(today.get("best_days")),
        "data-gaps.html": data_gap_page(payloads["data-gaps"]),
        "confidence-badges.html": confidence_page(payloads["confidence-badges"]),
        "profile-history.html": profile_history_page(payloads["profile-history"]),
        "seasonality-card.html": seasonality_card_page(payloads["seasonality-card"]),
        "g-vs-f.html": g_vs_f_page(payloads["g-vs-f"]),
        "reproduce.html": reproduce_page(payloads["reproduce"]),
    }
    for name, body in pages.items():
        (folder / name).write_text(body, encoding="utf-8")
    data = dist / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name, payload in payloads.items():
        (data / f"nov29-{name}.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return sorted(pages)
