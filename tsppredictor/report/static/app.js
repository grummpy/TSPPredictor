(function () {
  const pages = document.querySelectorAll(".page");
  const navButtons = document.querySelectorAll(".nav button[data-page]");

  function show(id) {
    pages.forEach((page) => page.classList.toggle("active", page.id === id));
    navButtons.forEach((button) => {
      const on = button.getAttribute("data-page") === id;
      button.setAttribute("aria-current", on ? "page" : "false");
    });
  }

  navButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const id = button.getAttribute("data-page");
      show(id);
      if (window.history && window.history.replaceState) window.history.replaceState(null, "", "#" + id);
    });
  });

  // Deep links: a #section hash in the page address opens that section. Unknown hashes are ignored.
  function showFromHash() {
    const id = (window.location.hash || "").replace(/^#/, "");
    if (id && Array.from(navButtons).some((button) => button.getAttribute("data-page") === id)) show(id);
  }
  window.addEventListener("hashchange", showFromHash);
  showFromHash();

  // Report search: every word must appear in a card's heading or text. Heading hits rank first. Plain text only.
  function matchCards(cards, query) {
    const words = String(query || "").toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) return [];
    const hits = [];
    cards.forEach((card) => {
      const title = String(card.title || "").toLowerCase();
      const text = String(card.text || "").toLowerCase();
      if (!words.every((w) => title.indexOf(w) >= 0 || text.indexOf(w) >= 0)) return;
      const score = words.reduce((n, w) => n + (title.indexOf(w) >= 0 ? 50 : 0) + text.split(w).length - 1, 0);
      hits.push({ page: card.page, id: card.id, title: card.title, score: score });
    });
    return hits.sort((a, b) => b.score - a.score || String(a.title).localeCompare(String(b.title)));
  }
  window.tspSearchCards = matchCards;

  (function wireSearch() {
    const box = document.getElementById("card-search-input");
    const list = document.getElementById("card-search-results");
    if (!box || !list) return;
    const cards = Array.from(document.querySelectorAll(".page article.card")).map((el, i) => {
      if (!el.id) el.id = "card-" + (i + 1);
      const heading = el.querySelector("h2");
      const page = el.closest(".page");
      return { page: page ? page.id : "", id: el.id, title: heading ? heading.textContent.trim() : "", text: el.textContent.replace(/\s+/g, " ").trim() };
    });
    box.addEventListener("input", () => {
      const hits = matchCards(cards, box.value).slice(0, 12);
      list.textContent = "";
      if (box.value.trim() && !hits.length) {
        const li = document.createElement("li");
        li.textContent = "No card matches.";
        list.appendChild(li);
      }
      hits.forEach((hit) => {
        const li = document.createElement("li");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = hit.title + " (" + hit.page + ")";
        btn.addEventListener("click", () => {
          show(hit.page);
          const target = document.getElementById(hit.id);
          if (target && target.scrollIntoView) target.scrollIntoView();
          if (window.history && window.history.replaceState) window.history.replaceState(null, "", "#" + hit.page);
        });
        li.appendChild(btn);
        list.appendChild(li);
      });
    });
  })();

  // A static build can outlive its prices and headline cache. Recheck on open.
  function refreshReflectionClock() {
    const state = document.getElementById("reflection-freshness");
    const now = Date.now();
    if (state && state.dataset.marketDate) {
      const parts = new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric",
        month: "2-digit", day: "2-digit" }).formatToParts(new Date(now));
      const tagged = Object.fromEntries(parts.map((part) => [part.type, part.value]));
      const easternDay = Date.parse(tagged.year + "-" + tagged.month + "-" + tagged.day);
      const age = (easternDay - Date.parse(state.dataset.marketDate)) / 86400000;
      const stale = age > Number(state.dataset.maxAge);
      const unexpected = !Number.isFinite(age) || age < 0;
      state.classList.toggle("recent", !stale && !unexpected);
      state.textContent = (unexpected ? "Share-price timestamp needs review." :
        stale ? "Historical only: share prices are stale." : "Recent snapshot, not live.")
        + " Prices through " + state.dataset.marketDate + ".";
    }
    const expiredFeeds = new Set();
    document.querySelectorAll(".reflection-feed[data-retrieved]").forEach((feed) => {
      if (!feed.dataset.retrieved) return;
      const age = now - Date.parse(feed.dataset.retrieved);
      if (!Number.isFinite(age) || age < 0 || age > 48 * 60 * 60 * 1000) {
        expiredFeeds.add(feed.querySelector("a").textContent);
        feed.querySelector("span").textContent = "expired or future-dated";
      }
    });
    const items = Array.from(document.querySelectorAll(".reflection-news [data-published]"));
    items.forEach((item) => {
      const age = now - Date.parse(item.dataset.published);
      item.hidden = expiredFeeds.has(item.dataset.publisher) || !Number.isFinite(age) || age < 0 || age > 21 * 86400000;
    });
    const expired = document.getElementById("reflection-news-expired");
    if (expired) expired.hidden = !items.length || items.some((item) => !item.hidden);
  }
  refreshReflectionClock();
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshReflectionClock(); });

  document.querySelectorAll("[data-toggle-table]").forEach((button) => {
    button.addEventListener("click", () => {
      const table = document.getElementById(button.getAttribute("data-toggle-table"));
      if (!table) return;
      table.classList.toggle("open");
      button.textContent = table.classList.contains("open") ? "Hide table" : "Show table";
    });
  });

  function load(name) {
    return fetch("data/" + name).then((response) => {
      if (!response.ok) throw new Error(name);
      return response.json();
    });
  }

  const plotConfig = { displaylogo: false, responsive: true };
  let curvesPayload = null;
  let activeCadence = "daily";
  let activeLag = "1";

  function lagDescription(cadence, lag) {
    const amount = Number(lag);
    if (cadence === "monthly") return amount === 1 ? "one monthly row" : amount + " monthly rows";
    return amount === 1 ? "one daily session" : amount + " daily sessions";
  }

  function drawCurves(payload, cadence, lag) {
    const node = document.getElementById("equity-chart");
    const note = document.getElementById("equity-chart-note");
    const body = document.querySelector("#equity-table tbody");
    const caption = document.querySelector("#equity-table caption");
    if (!node || !window.Plotly) return;
    const key = cadence + "-lag-" + lag;
    const view = payload && payload.views ? payload.views[key] : null;
    if (!view || !view.series) {
      window.Plotly.purge(node);
      node.textContent = "No historical backtest curve was produced for this cadence and lag.";
      if (note) note.textContent = "The scoreboard remains available, but this curve has no matching historical series.";
      if (body) body.replaceChildren();
      return;
    }
    const traces = [];
    const tableRows = [];
    Object.keys(view.series).forEach((seriesKey) => {
      const series = view.series[seriesKey];
      traces.push({
        type: "scatter",
        mode: "lines",
        name: seriesKey,
        x: series.dates,
        y: series.wealth,
      });
      series.dates.forEach((date, i) => {
        tableRows.push([seriesKey, date, series.wealth[i]]);
      });
    });
    window.Plotly.react(node, traces, {
      title: "Month-end backtest wealth: " + view.cadence + ", " + lagDescription(view.cadence, view.lag),
      paper_bgcolor: "#0b1528",
      plot_bgcolor: "#0b1528",
      font: { color: "#e7eef8" },
      xaxis: { title: "Date" },
      yaxis: { title: "Wealth (start = 1)" },
      legend: { orientation: "h" },
      margin: { t: 48 },
    }, plotConfig);
    node.setAttribute("aria-label", "Month-end wealth curves for the selected " + view.cadence + " backtest with " + lagDescription(view.cadence, view.lag));
    if (note) {
      note.textContent = "Historical out-of-sample backtest wealth, rebased to 1. " + view.cadence + " cadence with " + lagDescription(view.cadence, view.lag) + "; " + view.horizon + "-" + (view.cadence === "monthly" ? "month" : "session") + " horizon. This is not a forecast.";
    }
    if (caption) caption.textContent = "Month-end backtest wealth: " + view.cadence + ", " + lagDescription(view.cadence, view.lag);
    if (body) {
      body.replaceChildren();
      tableRows.forEach((row) => {
        const tr = document.createElement("tr");
        row.forEach((cell) => {
          const td = document.createElement("td");
          td.textContent = String(cell);
          tr.appendChild(td);
        });
        body.appendChild(tr);
      });
    }
  }

  function drawReliability(payload) {
    const node = document.getElementById("reliability-chart");
    if (!node || !window.Plotly || !payload || !payload.reliability) return;
    const bins = payload.reliability.bins.filter((row) => row.n);
    window.Plotly.newPlot(node, [
      {
        type: "scatter",
        mode: "markers",
        name: "Empirical rate",
        x: bins.map((row) => row.mean_predicted),
        y: bins.map((row) => row.empirical_rate),
        text: bins.map((row) => "n=" + row.n),
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Diagonal",
        x: [0, 1],
        y: [0, 1],
      },
    ], {
      title: "Reliability of the chosen-class probability",
      paper_bgcolor: "#0b1528",
      plot_bgcolor: "#0b1528",
      font: { color: "#e7eef8" },
      xaxis: { title: "Mean predicted probability", range: [0, 1] },
      yaxis: { title: "Share that were right", range: [0, 1] },
      margin: { t: 48 },
    }, plotConfig);
  }

  const filterButtons = document.querySelectorAll(".filters button");
  function applyFilter(cadence, lag) {
    activeCadence = cadence;
    activeLag = String(lag);
    document.querySelectorAll("#score-table tbody tr").forEach((row) => {
      const ok = row.getAttribute("data-cadence") === cadence && row.getAttribute("data-lag") === String(lag);
      row.hidden = !ok;
    });
    filterButtons.forEach((button) => {
      const on = button.getAttribute("data-cadence") === cadence && button.getAttribute("data-lag") === String(lag);
      button.setAttribute("aria-pressed", on ? "true" : "false");
    });
    if (curvesPayload) drawCurves(curvesPayload, cadence, lag);
  }
  filterButtons.forEach((button) => {
    button.addEventListener("click", () => applyFilter(button.getAttribute("data-cadence"), button.getAttribute("data-lag")));
  });
  applyFilter("daily", "1");

  const business = new Set();

  function etParts(date) {
    const fmt = new Intl.DateTimeFormat("en-US", {
      timeZone: "America/New_York",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hourCycle: "h23",
    });
    const bag = {};
    fmt.formatToParts(date).forEach((part) => { bag[part.type] = part.value; });
    return bag;
  }

  function isoFromParts(parts) {
    return parts.year + "-" + parts.month + "-" + parts.day;
  }

  function nextBusiness(iso) {
    const cursor = new Date(iso + "T12:00:00Z");
    for (let i = 0; i < 14; i += 1) {
      cursor.setUTCDate(cursor.getUTCDate() + 1);
      const day = cursor.toISOString().slice(0, 10);
      if (business.has(day)) return day;
    }
    return iso;
  }

  function postingOf(when) {
    const parts = etParts(when);
    const iso = isoFromParts(parts);
    const afterNoon = Number(parts.hour) > 12 || (Number(parts.hour) === 12 && (Number(parts.minute) > 0 || Number(parts.second) > 0));
    const atNoon = Number(parts.hour) === 12 && Number(parts.minute) === 0 && Number(parts.second) === 0;
    if (business.has(iso) && !afterNoon && !atNoon) return iso;
    return nextBusiness(iso);
  }

  function lastBusinessOfMonth(year, month) {
    const days = [];
    business.forEach((iso) => {
      if (iso.startsWith(year + "-" + month)) days.push(iso);
    });
    days.sort();
    return days.length ? days[days.length - 1] : null;
  }

  const IFT_KEY = "tsp-ift-log";

  function readLog() {
    try { return JSON.parse(localStorage.getItem(IFT_KEY) || "[]"); }
    catch (err) { return []; }
  }

  function writeLog(rows) {
    localStorage.setItem(IFT_KEY, JSON.stringify(rows));
  }

  function renderIft() {
    const count = document.getElementById("ift-count");
    if (!count) return;
    const now = new Date();
    const parts = etParts(now);
    const posted = postingOf(now);
    const month = posted.slice(0, 7);
    const account = (document.getElementById("ift-account") || {}).value || "civilian";
    const used = readLog().filter((row) => row.accepted && row.counted && row.account === account && row.month === month).length;
    const capped = Math.min(used, 2);
    count.textContent = capped + " of 2 unrestricted transfers used in " + month + " (" + account + ", by posting date).";
    const state = document.getElementById("ift-state");
    if (state) {
      state.textContent = used >= 2
        ? "Unrestricted transfers are used up. Further requests this month are accepted only when they do not decrease G and do not increase F, C, S, or I."
        : (2 - used) + " unrestricted transfer" + (used === 1 ? "" : "s") + " still available this month.";
    }
    document.querySelectorAll("#ift-meter .pip").forEach((pip) => {
      const which = pip.getAttribute("data-pip");
      if (which === "g") pip.classList.toggle("on", used >= 2);
      else pip.classList.toggle("used", Number(which) <= capped);
    });
    const cutoff = document.getElementById("cutoff");
    if (cutoff) {
      const noon = new Date(now);
      const hour = Number(parts.hour);
      cutoff.textContent = hour < 12
        ? "Before noon Eastern. A request on a TSP business day posts today (" + posted + ")."
        : "Noon Eastern has passed. A request now posts on " + posted + ".";
    }
    const chip = document.getElementById("noon-countdown");
    if (chip) {
      const todayIso = isoFromParts(parts);
      const beforeNoon = Number(parts.hour) < 12;
      let cutoffDay = todayIso;
      let remain = 0;
      if (business.has(todayIso) && beforeNoon) {
        remain = ((12 - Number(parts.hour)) * 3600) - (Number(parts.minute) * 60) - Number(parts.second);
      } else {
        cutoffDay = nextBusiness(todayIso);
        const secondsToday = (Number(parts.hour) * 3600) + (Number(parts.minute) * 60) + Number(parts.second);
        remain = (24 * 3600 - secondsToday) + 12 * 3600;
        const cursor = new Date(todayIso + "T12:00:00Z");
        for (let i = 0; i < 14; i += 1) {
          cursor.setUTCDate(cursor.getUTCDate() + 1);
          const day = cursor.toISOString().slice(0, 10);
          if (day === cutoffDay) break;
          remain += 24 * 3600;
        }
      }
      remain = Math.max(0, remain);
      const hours = Math.floor(remain / 3600);
      const minutes = Math.floor((remain % 3600) / 60);
      const seconds = Math.floor(remain % 60);
      chip.textContent = hours + "h " + minutes + "m " + seconds + "s until the " + cutoffDay + " noon ET cutoff.";
    }
    const reminder = document.getElementById("g-only-reminder");
    if (reminder) {
      reminder.textContent = used >= 2
        ? "Unrestricted transfers are used. Later G-only safety moves stay available and do not consume the two-transfer budget."
        : (2 - used) + " unrestricted transfer" + (used === 1 ? "" : "s") + " remain. G-only safety moves after the limit are a separate, unlimited path.";
    }
    const trap = document.getElementById("trap");
    if (trap) {
      const last = lastBusinessOfMonth(parts.year, parts.month);
      const today = isoFromParts(parts);
      const after = Number(parts.hour) >= 12;
      if (last && today === last && after) {
        trap.textContent = "Month-end trap: a request now posts on " + posted + " and counts against that month, not " + month.slice(0, 7) + ".";
      } else {
        trap.textContent = last
          ? "Last TSP business day this month in the loaded calendar: " + last + "."
          : "Calendar not loaded yet.";
      }
    }
    const list = document.getElementById("ift-log");
    if (list) {
      list.replaceChildren();
      readLog().slice().reverse().forEach((row) => {
        const li = document.createElement("li");
        li.textContent = row.account + " " + row.requested + " posts " + row.posting + " " + row.target + " " + (row.accepted ? "accepted" : "rejected") + " (" + row.reason + ")";
        list.appendChild(li);
      });
    }
  }

  const iftForm = document.getElementById("ift-form");
  if (iftForm) {
    iftForm.addEventListener("submit", (event) => {
      event.preventDefault();
      const whenValue = document.getElementById("ift-when").value;
      const when = whenValue ? new Date(whenValue) : new Date();
      const account = document.getElementById("ift-account").value;
      const target = document.getElementById("ift-fund").value;
      const posted = postingOf(when);
      const month = posted.slice(0, 7);
      const rows = readLog();
      const used = rows.filter((row) => row.accepted && row.counted && row.account === account && row.month === month).length;
      const current = rows.filter((row) => row.accepted && row.account === account).slice(-1)[0];
      const held = current ? current.target : "G";
      let accepted = true;
      let counted = used < 2;
      let reason = "posted";
      if (held === target) {
        accepted = false;
        counted = false;
        reason = "no allocation change";
      } else if (used >= 2 && target !== "G") {
        accepted = false;
        counted = false;
        reason = "after two unrestricted transfers, only a move into G is accepted by this log";
      } else if (!counted) {
        reason = "posted as a move into G after the monthly limit";
      }
      rows.push({
        account: account,
        requested: when.toISOString(),
        posting: posted,
        month: month,
        target: target,
        accepted: accepted,
        counted: accepted && counted,
        reason: reason,
      });
      writeLog(rows);
      renderIft();
    });
  }

  function displayMonth(value) {
    const bits = String(value || "").split("-");
    const month = Number(bits[1]);
    const names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    return names[month - 1] ? names[month - 1] + " " + bits[0] : String(value || "unknown month");
  }

  function compoundMonthlyReturns(values) {
    let wealth = 1;
    let started = false;
    let interrupted = false;
    return values.map((value) => {
      if (value === null || value === undefined || !Number.isFinite(Number(value))) {
        if (started) interrupted = true;
        return null;
      }
      if (interrupted) return null;
      wealth *= 1 + (Number(value) / 100);
      started = true;
      return wealth;
    });
  }

  function renderMonthlyHistory(payload) {
    const fundSelect = document.getElementById("monthly-history-fund");
    const startSelect = document.getElementById("monthly-history-start");
    const endSelect = document.getElementById("monthly-history-end");
    const modeSelect = document.getElementById("monthly-history-mode");
    const status = document.getElementById("monthly-history-status");
    const chart = document.getElementById("monthly-history-chart");
    const body = document.querySelector("#monthly-history-table tbody");
    if (!fundSelect || !startSelect || !endSelect || !modeSelect || !status || !chart || !body || !payload || !payload.months || !payload.funds) return;

    const months = payload.months;
    const fundIds = Object.keys(payload.funds);
    function option(value, label) {
      const node = document.createElement("option");
      node.value = value;
      node.textContent = label;
      return node;
    }
    fundIds.forEach((fundId) => fundSelect.appendChild(option(fundId, payload.funds[fundId].label)));
    months.forEach((month) => {
      startSelect.appendChild(option(month, displayMonth(month)));
      endSelect.appendChild(option(month, displayMonth(month)));
    });
    fundSelect.value = payload.funds.C ? "C" : fundIds[0];
    startSelect.value = payload.window_start || months[0];
    endSelect.value = payload.window_end || months[months.length - 1];

    function paint() {
      const start = Math.max(0, months.indexOf(startSelect.value));
      const end = Math.max(start, months.indexOf(endSelect.value));
      const selectedMonths = months.slice(start, end + 1);
      const fund = payload.funds[fundSelect.value];
      const returns = fund.return_pct.slice(start, end + 1);
      const wealth = compoundMonthlyReturns(returns);
      const isWealth = modeSelect.value === "wealth";
      const values = isWealth ? wealth : returns;
      const missing = selectedMonths.filter((month, index) => returns[index] === null || returns[index] === undefined);
      const firstInRange = selectedMonths.find((month, index) => returns[index] !== null && returns[index] !== undefined);
      let message = fund.label + " official monthly returns from " + payload.source + ". " + displayMonth(selectedMonths[0]) + " through " + displayMonth(selectedMonths[selectedMonths.length - 1]) + ". Data as of " + payload.data_as_of + "; completed monthly returns through " + displayMonth(payload.monthly_returns_through) + ".";
      if (fund.first_available) message += " TSP's first bundled return for this fund is " + displayMonth(fund.first_available) + ".";
      if (!firstInRange) message += " No published returns are available for this fund in the selected range.";
      else if (firstInRange !== selectedMonths[0]) message += " Values before " + displayMonth(firstInRange) + " are unavailable and shown as dashes.";
      if (missing.length) message += " Missing published months are shown as dashes; cumulative wealth does not bridge an internal gap.";
      if (isWealth) message += " Compounded wealth multiplies each actual monthly return and is not a forecast.";
      status.textContent = message;

      window.Plotly.react(chart, [{
        type: "scatter",
        mode: "lines+markers",
        name: fund.label,
        x: selectedMonths,
        y: values,
        connectgaps: false,
      }], {
        title: isWealth ? fund.label + " compounded monthly wealth" : fund.label + " official monthly return",
        paper_bgcolor: "#0b1528",
        plot_bgcolor: "#0b1528",
        font: { color: "#e7eef8" },
        xaxis: { title: "Completed calendar month" },
        yaxis: { title: isWealth ? "Wealth (selected start = 1)" : "Return (%)", ticksuffix: isWealth ? "" : "%" },
        margin: { t: 48 },
      }, plotConfig);
      chart.setAttribute("aria-label", fund.label + " official monthly history from " + selectedMonths[0] + " to " + selectedMonths[selectedMonths.length - 1]);

      body.replaceChildren();
      selectedMonths.forEach((month, index) => {
        const row = document.createElement("tr");
        [displayMonth(month), returns[index] === null || returns[index] === undefined ? "—" : Number(returns[index]).toFixed(2) + "%", wealth[index] === null || wealth[index] === undefined ? "—" : Number(wealth[index]).toFixed(4)].forEach((value) => {
          const cell = document.createElement("td");
          cell.textContent = value;
          row.appendChild(cell);
        });
        body.appendChild(row);
      });
    }

    startSelect.addEventListener("change", () => {
      if (months.indexOf(startSelect.value) > months.indexOf(endSelect.value)) endSelect.value = startSelect.value;
      paint();
    });
    endSelect.addEventListener("change", () => {
      if (months.indexOf(endSelect.value) < months.indexOf(startSelect.value)) startSelect.value = endSelect.value;
      paint();
    });
    fundSelect.addEventListener("change", paint);
    modeSelect.addEventListener("change", paint);
    paint();
  }

  function renderReplay(history) {
    const slider = document.getElementById("replay");
    const readout = document.getElementById("replay-readout");
    const reveal = document.getElementById("reveal");
    const box = document.getElementById("reveal-box");
    if (!slider || !history || !history.replay) return;
    const replay = history.replay;
    slider.max = String(Math.max(replay.dates.length - 1, 0));
    slider.value = slider.max;
    function paint() {
      const i = Number(slider.value);
      const fund = replay.fund[i];
      const drivers = (replay.drivers[i] || []).map((item) => item.feature + " " + item.contribution + " (" + item.direction + ")").join("; ");
      readout.textContent = replay.dates[i] + ": " + fund + " at probability " + replay.probability[i] + (drivers ? ". Drivers: " + drivers : ".");
      if (box) box.hidden = true;
    }
    slider.addEventListener("input", paint);
    paint();
    if (reveal && box) {
      reveal.addEventListener("click", () => {
        const i = Number(slider.value);
        const item = replay.reveal[i] || {};
        box.hidden = false;
        box.textContent = "From the execution lag, C returned " + item.h21 + " over 21 sessions, " + item.h63 + " over 63, " + item.h126 + " over 126, and " + item.h252 + " over 252. The selected fund returned " + item.fund21 + " over 21 sessions. G returned " + item.g21 + " over 21 sessions. Empty values mean the window runs past the sample.";
      });
    }
  }

  const JOURNAL_KEY = "tsp-journal";
  const JOURNAL_BACKUP_KEY = "tsp-journal-last-import-backup";
  const JOURNAL_KIND = "tsp_decision_journal";
  const JOURNAL_SCHEMA_VERSION = 1;

  function browserJournalId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") return "journal-" + window.crypto.randomUUID();
    return "journal-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2);
  }

  function normalizeJournalEntry(row) {
    if (!row || typeof row !== "object") throw new Error("Journal entry must be an object.");
    const date = String(row.date || "");
    const fund = String(row.fund || "").toUpperCase();
    const confidence = Number(row.confidence);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) throw new Error("Journal dates must use YYYY-MM-DD.");
    if (!["G", "F", "C", "S", "I"].includes(fund)) throw new Error("Journal funds must be G, F, C, S, or I.");
    if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
      throw new Error("Journal confidence must be from 0 to 1.");
    }
    const id = row.id ? String(row.id) : browserJournalId();
    if (!id || id.length > 160) throw new Error("Journal id is invalid.");
    const entry = { id, date, fund, reason: String(row.reason || ""), confidence };
    const tags = normalizeTags(row.tags);
    if (tags.length) entry.tags = tags;
    return entry;
  }

  function normalizeTags(raw) {
    const list = Array.isArray(raw) ? raw : String(raw || "").split(",");
    const seen = [];
    list.forEach((item) => {
      const tag = String(item || "").trim().toLowerCase().replace(/\s+/g, "-").slice(0, 40);
      if (tag && !seen.includes(tag)) seen.push(tag);
    });
    return seen.slice(0, 20);
  }

  function readJournal() {
    try {
      const stored = JSON.parse(localStorage.getItem(JOURNAL_KEY) || "[]");
      const rows = Array.isArray(stored) ? stored : (stored && stored.entries);
      if (!Array.isArray(rows)) return [];
      return rows.map(normalizeJournalEntry);
    } catch (err) {
      return [];
    }
  }

  function writeJournal(rows) {
    localStorage.setItem(JOURNAL_KEY, JSON.stringify(rows));
  }

  const NOT_ADVICE_TEXT = (document.querySelector(".advice") || {}).textContent || "Educational decision support. Not financial advice.";

  function journalDocument(rows) {
    return { schema_version: JOURNAL_SCHEMA_VERSION, kind: JOURNAL_KIND, not_advice: NOT_ADVICE_TEXT.trim(), entries: rows };
  }

  function canonicalJournalEntry(row) {
    const payload = { date: row.date, fund: row.fund, reason: row.reason, confidence: row.confidence };
    if (row.tags && row.tags.length) payload.tags = row.tags;
    return JSON.stringify(payload);
  }

  function previewJournalImport(localRows, incomingRows) {
    const localById = new Map(localRows.map((row) => [row.id, row]));
    const incomingIds = new Set();
    const additions = [];
    const duplicates = [];
    const conflicts = [];
    incomingRows.forEach((row) => {
      if (incomingIds.has(row.id)) throw new Error("Import contains duplicate journal ids.");
      incomingIds.add(row.id);
      const local = localById.get(row.id);
      if (!local) additions.push(row);
      else if (canonicalJournalEntry(local) === canonicalJournalEntry(row)) duplicates.push(row.id);
      else conflicts.push({ id: row.id, local, incoming: row });
    });
    return { additions, duplicates, conflicts };
  }

  function journalStatus(message) {
    const node = document.getElementById("j-status");
    if (node) node.textContent = message;
  }

  let returnsPayload = null;

  function entryOutcome(entry, days, fundKey) {
    // Mirrors journal_insights.entry_outcome: last close at or before the decision to `days` sessions later.
    if (!returnsPayload) return null;
    const dates = returnsPayload.dates;
    const start = dates.findIndex((d) => d > entry.date);
    if (start <= 0) return null;
    const base = start - 1;
    const end = base + days;
    if (end >= dates.length) return null;
    const series = returnsPayload[fundKey || entry.fund];
    if (!series) return null;
    let wealth = 1;
    for (let i = base + 1; i <= end; i += 1) {
      const r = series[i];
      if (r === null || r === undefined) return null;
      wealth *= 1 + r;
    }
    return wealth - 1;
  }

  function pct(value) {
    return value === null || value === undefined ? "pending" : (value >= 0 ? "+" : "") + (value * 100).toFixed(2) + "%";
  }

  function paintOutcomes(rows) {
    const body = document.querySelector("#j-outcomes tbody");
    if (!body) return;
    const filterNode = document.getElementById("j-filter");
    const tag = filterNode ? filterNode.value.trim().toLowerCase().replace(/\s+/g, "-") : "";
    body.textContent = "";
    rows.filter((row) => !tag || (row.tags || []).includes(tag)).forEach((row) => {
      const tr = document.createElement("tr");
      [row.date, row.fund, row.confidence.toFixed(2), (row.tags || []).join(", "),
        pct(entryOutcome(row, 21)), pct(entryOutcome(row, 63)), pct(entryOutcome(row, 21, "G"))].forEach((text) => {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
  }

  function paintJournal() {
    const node = document.getElementById("j-list");
    if (!node) return;
    const rows = readJournal();
    node.textContent = rows.length ? JSON.stringify(journalDocument(rows), null, 2) : "No journal entries in this browser.";
    paintOutcomes(rows);
  }
  const filterInput = document.getElementById("j-filter");
  if (filterInput) filterInput.addEventListener("input", () => paintOutcomes(readJournal()));

  function describeEntry(row) {
    return row.date + " " + row.fund + " conf " + Number(row.confidence).toFixed(2) +
      (row.tags && row.tags.length ? " [" + row.tags.join(", ") + "]" : "") + (row.reason ? " - " + row.reason : "");
  }

  function showConflicts(conflicts) {
    const box = document.getElementById("j-conflicts");
    const body = document.querySelector("#j-conflict-table tbody");
    if (!box || !body) return;
    body.textContent = "";
    conflicts.forEach((item) => {
      const tr = document.createElement("tr");
      [item.id, describeEntry(item.local), describeEntry(item.incoming)].forEach((text) => {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    box.hidden = conflicts.length === 0;
  }

  let pendingImport = null;

  function applyImport(preferIncoming) {
    if (!pendingImport) return;
    const { localRows, preview, summary } = pendingImport;
    localStorage.setItem(JOURNAL_BACKUP_KEY, JSON.stringify({ at: new Date().toISOString(), entries: localRows }));
    let merged = localRows.slice();
    if (preferIncoming) {
      const replacements = new Map(preview.conflicts.map((item) => [item.id, item.incoming]));
      merged = merged.map((row) => replacements.get(row.id) || row);
    }
    merged = merged.concat(preview.additions);
    writeJournal(merged);
    const replaced = preferIncoming ? preview.conflicts.length : 0;
    journalStatus(summary + " Imported " + preview.additions.length + " new and replaced " + replaced + " conflicting entries; a browser-local backup was saved first.");
    pendingImport = null;
    showConflicts([]);
    paintJournal();
  }
  [["j-import-new", false], ["j-import-prefer", true]].forEach(([id, prefer]) => {
    const button = document.getElementById(id);
    if (button) button.addEventListener("click", () => applyImport(prefer));
  });
  const cancelButton = document.getElementById("j-import-cancel");
  if (cancelButton) {
    cancelButton.addEventListener("click", () => {
      pendingImport = null;
      showConflicts([]);
      journalStatus("Import cancelled; no browser journal changes were made.");
    });
  }

  const journalForm = document.getElementById("journal-form");
  if (journalForm) {
    journalForm.addEventListener("submit", (event) => {
      event.preventDefault();
      try {
        const rows = readJournal();
        rows.push(normalizeJournalEntry({
          id: browserJournalId(),
          date: document.getElementById("j-date").value,
          fund: document.getElementById("j-fund").value,
          reason: document.getElementById("j-reason").value,
          confidence: Number(document.getElementById("j-conf").value),
          tags: (document.getElementById("j-tags") || {}).value || "",
        }));
        writeJournal(rows);
        journalStatus("Saved in this browser. Export it to move it to the command-line journal.");
        paintJournal();
      } catch (err) {
        journalStatus(err.message || "Could not save this journal entry.");
      }
    });
  }
  const exportButton = document.getElementById("j-export");
  if (exportButton) {
    exportButton.addEventListener("click", () => {
      const rows = readJournal();
      // Persist ids assigned while migrating an older browser-only journal so
      // subsequent exports can identify duplicates and conflicts consistently.
      writeJournal(rows);
      const blob = new Blob([JSON.stringify(journalDocument(rows), null, 2)], { type: "application/json" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "tsp-journal.json";
      link.click();
      URL.revokeObjectURL(link.href);
      journalStatus("Exported the versioned journal format. No account or transfer request was made.");
    });
  }
  const importInput = document.getElementById("j-import");
  if (importInput) {
    importInput.addEventListener("change", () => {
      const file = importInput.files && importInput.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const documentPayload = JSON.parse(String(reader.result));
          if (!documentPayload || documentPayload.kind !== JOURNAL_KIND || documentPayload.schema_version !== JOURNAL_SCHEMA_VERSION) {
            throw new Error("Select a versioned TSP journal export.");
          }
          if (!Array.isArray(documentPayload.entries)) throw new Error("Journal export entries must be an array.");
          if (documentPayload.entries.some((row) => !row || typeof row !== "object" || !row.id)) {
            throw new Error("Journal exports must include stable entry ids.");
          }
          const localRows = readJournal();
          const incomingRows = documentPayload.entries.map(normalizeJournalEntry);
          const preview = previewJournalImport(localRows, incomingRows);
          const summary = "Preview: " + preview.additions.length + " new, " + preview.duplicates.length + " duplicate, " + preview.conflicts.length + " conflict.";
          if (preview.conflicts.length) {
            pendingImport = { localRows, preview, summary };
            showConflicts(preview.conflicts);
            journalStatus(summary + " Review the conflicts side by side, then choose how to import.");
            return;
          }
          journalStatus(summary + " Local conflicts will be retained.");
          if (!preview.additions.length) return;
          const accepted = window.confirm(summary + " Import only the new entries? Existing entries and conflicts will not be overwritten.");
          if (!accepted) {
            journalStatus(summary + " Import cancelled; no browser journal changes were made.");
            return;
          }
          localStorage.setItem(JOURNAL_BACKUP_KEY, JSON.stringify({ at: new Date().toISOString(), entries: localRows }));
          writeJournal(localRows.concat(preview.additions));
          journalStatus(summary + " Imported " + preview.additions.length + " new entries and saved a browser-local backup.");
          paintJournal();
        } catch (err) {
          journalStatus(err.message || "Could not read that journal export.");
        } finally {
          importInput.value = "";
        }
      };
      reader.readAsText(file);
    });
  }
  paintJournal();

  function paintLocalPlan() {
    const balance = document.getElementById("balance");
    const retire = document.getElementById("retire");
    const note = document.getElementById("plan-note");
    if (balance && localStorage.getItem("tsp-balance")) balance.value = localStorage.getItem("tsp-balance");
    if (retire && localStorage.getItem("tsp-retire")) retire.value = localStorage.getItem("tsp-retire");
    function closest() {
      const year = Number(retire && retire.value);
      if (!year) return "L 2050";
      if (year <= 2028) return "L Income";
      const options = [2030, 2035, 2040, 2045, 2050, 2055, 2060, 2065, 2070, 2075];
      let best = options[0];
      options.forEach((option) => {
        if (Math.abs(option - year) < Math.abs(best - year)) best = option;
      });
      return "L " + best;
    }
    function refresh() {
      if (balance) localStorage.setItem("tsp-balance", balance.value);
      if (retire) localStorage.setItem("tsp-retire", retire.value);
      if (note) {
        note.textContent = "Retirement-year choice on this browser: " + closest() + ". The published scoreboard compares strategies with L 2050. Dollar figures use a hypothetical balance of " + (balance ? balance.value : "100000") + ".";
      }
    }
    if (balance) balance.addEventListener("change", refresh);
    if (retire) retire.addEventListener("change", refresh);
    refresh();
  }
  paintLocalPlan();

  load("returns.json").then((payload) => {
    returnsPayload = payload;
    paintOutcomes(readJournal());
  }).catch(() => {});

  load("provenance.json").then((badge) => {
    const node = document.getElementById("provenance-badge");
    if (node) {
      node.textContent = badge.verified
        ? "Verified build: " + badge.checked + " hashes match (data as of " + badge.data_as_of + ")."
        : "Build not verified: " + (badge.problems || []).slice(0, 3).join("; ");
      node.className = "badge " + (badge.verified ? "ok" : "warn");
    }
    const footer = document.getElementById("snapshot-provenance");
    if (footer) {
      footer.textContent = "Snapshot MANIFEST sha256-16 " + (badge.snapshot_manifest_sha256_16 || "missing")
        + ". Last trading date " + (badge.last_trading_date || badge.data_as_of || "unknown") + ".";
    }
  }).catch(() => {
    const node = document.getElementById("provenance-badge");
    if (node) node.textContent = "Build provenance: no verification record. Run tsp verify.";
  });

  load("today.json").then((today) => {
    const node = document.getElementById("fomc-mark");
    if (!node) return;
    const days = today.fomc_days || [];
    node.textContent = days.length
      ? "FOMC decision days on the local calendar: " + days.slice(0, 6).join(", ") + (days.length > 6 ? "…" : "") + "."
      : "No FOMC decision days loaded.";
  }).catch(() => {});

  load("allocation-drift.json").then((payload) => {
    const select = document.getElementById("drift-rule");
    const view = document.getElementById("drift-view");
    if (!select || !view) return;
    const rules = Object.keys(payload.rules || {});
    rules.forEach((rule) => {
      const option = document.createElement("option");
      option.value = rule;
      option.textContent = rule;
      select.appendChild(option);
    });
    function paint() {
      const data = payload.rules[select.value];
      if (!data) { view.textContent = "No drift data."; return; }
      const lines = ["Largest drift from the posted mix in any fund: " + (data.max_drift_any_fund * 100).toFixed(1) + " points."];
      data.segments.slice(-12).forEach((seg) => {
        const worst = Object.entries(seg.max_drift).sort((a, b) => b[1] - a[1])[0];
        lines.push(seg.from + " to " + seg.to + ": biggest drift " + worst[0] + " " + (worst[1] * 100).toFixed(1) + " points");
      });
      view.textContent = lines.join("\n");
      view.style.whiteSpace = "pre-line";
    }
    select.addEventListener("change", paint);
    if (rules.length) paint();
  }).catch(() => {});

  load("alert.json").then((alert) => {
    const node = document.getElementById("alert");
    if (node && alert && alert.message) node.textContent = "Historical model alert: " + alert.message;
  }).catch(() => {});

  // Snapshot Age Badge: projected TSP sessions after the last bundled price, up to today.
  function paintSnapshotAge(calendar) {
    const node = document.getElementById("snapshot-age");
    if (!node) return;
    const asOf = node.dataset.asOf || calendar.data_as_of;
    const now = new Date();
    const todayIso = now.getFullYear() + "-" + String(now.getMonth() + 1).padStart(2, "0") + "-" + String(now.getDate()).padStart(2, "0");
    const sessions = (calendar.projected || []).filter((day) => day > asOf && day <= todayIso).length;
    node.textContent = sessions === 0 ? "Snapshot is current" : "Snapshot is " + sessions + " session" + (sessions === 1 ? "" : "s") + " old (prices through " + asOf + ")";
    node.classList.toggle("muted", sessions < 5);
  }

  load("curves.json").then((payload) => {
    curvesPayload = payload;
    drawCurves(curvesPayload, activeCadence, activeLag);
  }).catch(() => {});
  load("monthly-history.json").then(renderMonthlyHistory).catch(() => {});
  load("calibration.json").then(drawReliability).catch(() => {});
  load("calendar.json").then((calendar) => {
    (calendar.observed || []).forEach((day) => business.add(day));
    (calendar.projected || []).forEach((day) => business.add(day));
    paintSnapshotAge(calendar);
    renderIft();
    setInterval(renderIft, 30000);
  }).catch(() => { renderIft(); });
  load("history.json").then((history) => {
    renderReplay(history);
    const ribbon = document.getElementById("ribbon-chart");
    if (ribbon && window.Plotly && history.ribbon) {
      window.Plotly.newPlot(ribbon, [{
        type: "scatter",
        mode: "lines",
        name: "Regime (categorical codes are in the table)",
        x: history.ribbon.dates,
        y: history.ribbon.label.map((label) => label),
      }], {
        title: "Regime at month-end",
        paper_bgcolor: "#0b1528",
        plot_bgcolor: "#0b1528",
        font: { color: "#e7eef8" },
        xaxis: { title: "Date" },
        yaxis: { title: "Regime label" },
        margin: { t: 48 },
      }, plotConfig);
    }
  }).catch(() => {});

  const account = document.getElementById("ift-account");
  if (account) account.addEventListener("change", renderIft);
})();
