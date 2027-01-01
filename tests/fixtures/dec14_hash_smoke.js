
const fs = require("fs");
const code = fs.readFileSync(process.argv[2], "utf8");
const ids = ["today","scoreboard","confidence","history","plan","methods"];
function run(hash) {
  const pages = ids.map((id) => ({ id, active: id === "today", classList: { toggle(_c, on) { this.owner.active = on; } } }));
  pages.forEach((p) => (p.classList.owner = p));
  const buttons = ids.map((id) => ({ attrs: { "data-page": id }, getAttribute(k) { return this.attrs[k]; }, setAttribute(k, v) { this.attrs[k] = v; }, addEventListener() {} }));
  const listeners = {};
  const win = { location: { hash }, history: { replaceState(_a, _b, h) { win.location.hash = h; } }, addEventListener(t, f) { listeners[t] = f; } };
  const doc = { querySelectorAll(sel) { return sel === ".page" ? pages : sel.startsWith(".nav button") ? buttons : []; }, getElementById() { return null; }, addEventListener() {}, hidden: false };
  try { new Function("window", "document", "Intl", "fetch", code)(win, doc, Intl, () => new Promise(() => {})); } catch (e) { /* later code needs more DOM; routing runs first */ }
  return { active: pages.filter((p) => p.active).map((p) => p.id), listeners: Object.keys(listeners) };
}
console.log(JSON.stringify({ none: run(""), scoreboard: run("#scoreboard"), methods: run("#methods"), bogus: run("#nope"), inject: run("#<img src=x>") }));
