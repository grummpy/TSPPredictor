// Runs the report script against a tiny fake DOM and exercises the card search (window.tspSearchCards).
const fs = require("fs");
const code = fs.readFileSync(process.argv[2], "utf8");
const win = { location: { hash: "" }, history: { replaceState() {} }, addEventListener() {} };
const doc = { querySelectorAll() { return []; }, getElementById() { return null; }, addEventListener() {}, hidden: false };
try { new Function("window", "document", "Intl", "fetch", code)(win, doc, Intl, () => new Promise(() => {})); } catch (e) { /* later code needs more DOM; the search helper is defined first */ }
const cards = [
  { page: "history", id: "c1", title: "Seasonality", text: "Average excess return by calendar month. Small samples." },
  { page: "methods", id: "c2", title: "Feature dictionary", text: "Features, sources, and publication lags. Seasonality inputs: month_sin." },
  { page: "plan", id: "c3", title: "Decision journal", text: "Your notes stay in this browser." },
];
const f = win.tspSearchCards;
console.log(JSON.stringify({
  defined: typeof f,
  one: f(cards, "seasonality").map((c) => c.id),
  heading_first: f(cards, "seasonality")[0].id,
  both_words: f(cards, "feature lags").map((c) => c.id),
  case: f(cards, "JOURNAL").map((c) => c.id),
  none: f(cards, "nonexistent").length,
  blank: f(cards, "   ").length,
  html_is_text: f([{ page: "p", id: "x", title: "<b>t</b>", text: "<img src=x>" }], "img").length,
}));
