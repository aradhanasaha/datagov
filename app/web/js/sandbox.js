/* The sandbox: drive the deterministic engine by hand.
 *
 * Three steps, each revealed by the one before it. Nothing here computes
 * anything - every number on the page came from the API, which ran the same
 * validators and the same pandas path the chat answers use. That is the whole
 * point of the page, so this file deliberately contains no arithmetic.
 *
 * Two things it shows that the chat cannot:
 *   - WHICH WORDS RETRIEVAL USED. terms_used and terms_dropped are printed
 *     after a search, so "why did it find that?" has a visible answer.
 *   - WHICH COLUMNS ARE LEGAL. A `keyword` column holds text even when it
 *     looks numeric, so only numeric columns are offered for sum/mean/min/max.
 *     The server would reject the rest anyway; offering them would just mean
 *     a round trip to be told no.
 */

import { ApiError, aggregate, datasetDetail, searchDatasets } from "./api.js";
import { attachTips, esc, fmt, renderChart, renderTable } from "./charts.js";

const $ = (sel) => document.querySelector(sel);

const els = {
  find: $("#find"),
  q: $("#q"),
  findOut: $("#find-out"),
  stepBuild: $("#step-build"),
  build: $("#build"),
  stepResult: $("#step-result"),
  result: $("#result"),
  tip: $("#tip"),
};

/** Everything the page knows. One object, so a reset cannot half-happen. */
const state = {
  hits: [],
  selected: null, // resource_id
  detail: null, // the schema
  filters: [{ column: "", value: "" }],
};

const OPS = [
  ["none", "no calculation — just the rows"],
  ["mean", "mean"],
  ["sum", "sum"],
  ["min", "min"],
  ["max", "max"],
  ["count", "count"],
];

const spinner = (label) => `<p class="muted small"><span class="spinner"></span>${esc(label)}</p>`;

function failure(error) {
  const id = error.requestId
    ? `<div class="small muted" style="margin-top:6px">request ${esc(error.requestId)}</div>`
    : "";
  // The API's messages name the columns that would have worked, so they are
  // shown verbatim rather than replaced with something friendlier and emptier.
  return `<div class="card"><span class="flag error">${esc(error.code || "error")}</span>
    <div style="white-space:pre-wrap">${esc(error.message)}</div>${id}</div>`;
}

// ---------- 1. find ----------

els.find.addEventListener("submit", async (event) => {
  event.preventDefault();
  const q = els.q.value.trim();
  if (!q) return;

  els.findOut.innerHTML = spinner("searching the catalog…");
  els.stepBuild.hidden = true;
  els.stepResult.hidden = true;

  try {
    const data = await searchDatasets(q, { limit: 10 });
    state.hits = data.datasets;
    els.findOut.innerHTML = renderHits(data);
    wireHits();
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    els.findOut.innerHTML = failure(error);
  }
});

function renderHits(data) {
  // The words retrieval actually used. This is the honest view the chat does
  // not give you: if the right dataset is not in this list, the planner never
  // had a chance, and the struck-through terms usually say why.
  const used = data.terms_used.map((t) => `<code>${esc(t)}</code>`).join("");
  const dropped = data.terms_dropped
    .map((t) => `<code class="dropped">${esc(t)}</code>`).join("");
  const terms = `<p class="terms small muted">matched on ${used}${dropped}
    ${data.terms_dropped.length ? " · struck-through words were dropped to find matches" : ""}
    · ${data.total_matches.toLocaleString()} dataset${data.total_matches === 1 ? "" : "s"} matched</p>`;

  if (!data.datasets.length) {
    return terms + `<p class="empty">Nothing matched. Try fewer or more common words.</p>`;
  }

  const items = data.datasets.map((d) => `
    <li><button type="button" data-rid="${esc(d.resource_id)}" aria-pressed="false">
      <span class="score" title="BM25 score plus any confirmation and state boost">${d.score.toFixed(2)}</span>
      <span class="title">${esc(d.title)}</span>
      <span class="meta">${esc([d.org[0], d.sector[0], d.coverage].filter(Boolean).join(" · "))}</span>
    </button></li>`).join("");
  return terms + `<ul class="hits">${items}</ul>`;
}

function wireHits() {
  els.findOut.querySelectorAll(".hits button").forEach((button) => {
    button.addEventListener("click", () => selectDataset(button.dataset.rid));
  });
}

// ---------- 2. build ----------

async function selectDataset(resourceId) {
  state.selected = resourceId;
  state.filters = [{ column: "", value: "" }];
  els.findOut.querySelectorAll(".hits button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.rid === resourceId));
  });

  els.stepBuild.hidden = false;
  els.stepResult.hidden = true;
  els.build.innerHTML = spinner("reading the schema…");

  try {
    state.detail = await datasetDetail(resourceId);
    renderBuild();
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    els.build.innerHTML = failure(error);
  }
}

function renderBuild() {
  const d = state.detail;
  const numeric = d.columns.filter((c) => c.numeric && c.suggestable);
  const groupable = d.columns.filter((c) => !c.numeric && c.suggestable);

  const opOptions = OPS
    .filter(([op]) => op === "none" || op === "count" || numeric.length)
    .map(([op, label]) => `<option value="${op}">${esc(label)}</option>`).join("");

  // Only numeric columns are offered: a `keyword` column holds text even when
  // every value looks like a number, and the server rejects it.
  const columnOptions = numeric
    .map((c) => `<option value="${esc(c.id)}">${esc(c.label)}</option>`).join("");
  const groupOptions = `<option value="">(no breakdown)</option>` + groupable
    .map((c) => `<option value="${esc(c.id)}">${esc(c.label)}</option>`).join("");
  const filterOptions = `<option value="">column…</option>` + d.columns
    .filter((c) => c.suggestable)
    .map((c) => `<option value="${esc(c.id)}">${esc(c.label)}</option>`).join("");

  els.build.innerHTML = `
    <div>
      <div style="font-weight:600">${esc(d.title)}</div>
      <div class="small muted" style="margin-top:2px">
        ${d.columns.length} columns${d.coverage ? ` · covers ${esc(d.coverage)}` : ""} ·
        <a href="${esc(d.source_url)}" target="_blank" rel="noopener">source</a>
      </div>
    </div>

    <div class="line">
      <label for="op">Calculate</label>
      <select id="op">${opOptions}</select>
      <select id="column" ${numeric.length ? "" : "hidden"}>${columnOptions}</select>
    </div>

    <div class="line">
      <label for="group">Split by</label>
      <select id="group">${groupOptions}</select>
    </div>

    <div class="line" style="align-items:flex-start">
      <label>Filter</label>
      <div class="filters" id="filters"></div>
    </div>

    <div class="line">
      <label for="maxrows">Row cap</label>
      <select id="maxrows">
        <option value="1000">1,000</option>
        <option value="5000" selected>5,000</option>
        <option value="20000">20,000</option>
      </select>
      <span class="small muted">how many matching rows to fetch before computing</span>
    </div>

    <div class="line">
      <button class="primary" id="run" type="button">Run</button>
      <span class="small muted">fetches from data.gov.in, then computes in pandas</span>
    </div>`;

  els.build.dataset.filterOptions = filterOptions;
  renderFilters();
  syncColumnVisibility();

  $("#op").addEventListener("change", syncColumnVisibility);
  $("#run").addEventListener("click", run);
}

/** `count` and `none` take no column; the others require a numeric one. */
function syncColumnVisibility() {
  const op = $("#op").value;
  const column = $("#column");
  if (column) column.hidden = op === "none" || op === "count";
  $("#group").closest(".line").hidden = op === "none";
}

function renderFilters() {
  const container = $("#filters");
  const options = els.build.dataset.filterOptions;
  container.innerHTML = state.filters.map((f, i) => `
    <div class="pair" data-i="${i}">
      <select aria-label="Filter column">${options}</select>
      <input placeholder="exact value" aria-label="Filter value" value="${esc(f.value)}">
      <button type="button" data-act="${i === state.filters.length - 1 ? "add" : "remove"}"
              aria-label="${i === state.filters.length - 1 ? "Add another filter" : "Remove this filter"}"
      >${i === state.filters.length - 1 ? "+" : "−"}</button>
    </div>`).join("")
    + `<p class="small muted" style="margin:2px 0 0">
         Matches one exact value, case-insensitively. There is no range syntax.
       </p>`;

  container.querySelectorAll(".pair").forEach((pair) => {
    const i = Number(pair.dataset.i);
    const [select, input, button] = pair.querySelectorAll("select, input, button");
    select.value = state.filters[i].column;
    select.addEventListener("change", () => { state.filters[i].column = select.value; });
    input.addEventListener("input", () => { state.filters[i].value = input.value; });
    button.addEventListener("click", () => {
      if (button.dataset.act === "add") state.filters.push({ column: "", value: "" });
      else state.filters.splice(i, 1);
      if (!state.filters.length) state.filters.push({ column: "", value: "" });
      renderFilters();
    });
  });
}

// ---------- 3. run ----------

async function run() {
  const op = $("#op").value;
  const columnEl = $("#column");
  const group = $("#group").value;

  const filters = {};
  state.filters.forEach((f) => {
    if (f.column && f.value.trim()) filters[f.column] = f.value.trim();
  });

  const body = {
    op,
    column: op === "none" || op === "count" ? null : (columnEl ? columnEl.value : null),
    group_by: op === "none" || !group ? [] : [group],
    filters,
    max_rows: Number($("#maxrows").value),
  };

  els.stepResult.hidden = false;
  els.result.innerHTML = spinner("fetching rows from data.gov.in…");
  $("#run").disabled = true;
  els.stepResult.scrollIntoView({ behavior: "smooth", block: "nearest" });

  try {
    renderResult(await aggregate(state.selected, body));
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    els.result.innerHTML = failure(error);
  } finally {
    const button = $("#run");
    if (button) button.disabled = false;
  }
}

function renderResult(r) {
  const data = { columns: r.columns, rows: r.rows, truncated: r.truncated };
  const chart = renderChart(data, r.figures);

  // Coverage is part of the result, not a diagnostic: a mean over 23 of 29
  // states is a different claim from a mean over 29.
  const meta = [
    r.coverage && `computed from <strong>${esc(r.coverage)}</strong>`,
    r.rows_excluded > 0 && `${r.rows_excluded.toLocaleString()} excluded as unusable`,
    `${r.rows_fetched.toLocaleString()} of ${r.rows_available.toLocaleString()} rows fetched`,
    r.cache_hit ? "from cache" : "live from data.gov.in",
    `${r.latency_ms.toLocaleString()} ms`,
  ].filter(Boolean).map((m) => `<span>${m}</span>`).join("");

  const notes = (r.notes || [])
    .map((n) => `<p class="note">${esc(n)}</p>`).join("");
  const excluded = r.excluded_values && r.excluded_values.length
    ? `<p class="small muted" style="margin:10px 0 0">Excluded values look like:
       ${r.excluded_values.slice(0, 5).map((v) => `<code>${esc(v)}</code>`).join(" ")}</p>`
    : "";

  els.result.innerHTML = `<div class="card">
    <p class="result-meta">${meta}</p>
    ${chart}
    ${renderTable(data, { open: !chart })}
    ${notes}
    ${excluded}
    <p class="small muted" style="margin:14px 0 0">
      ${esc(describe(r))} ·
      <a href="${esc(r.source_url)}" target="_blank" rel="noopener">${esc(r.title)}</a>
    </p>
  </div>`;
  attachTips(els.result, els.tip);
}

/** The request, in words, so the result says what produced it. */
function describe(r) {
  const parts = [];
  if (r.op === "none") parts.push("rows, no calculation");
  else parts.push(r.column ? `${r.op} of ${r.column}` : r.op);
  if (r.group_by.length) parts.push(`split by ${r.group_by.join(", ")}`);
  const filters = Object.entries(r.filters || {});
  if (filters.length) parts.push(`where ${filters.map(([k, v]) => `${k} = ${v}`).join(" and ")}`);
  return parts.join(", ");
}

// A question typed into the chat can be handed straight here:
// /sandbox?q=rainfall
const initial = new URLSearchParams(location.search).get("q");
if (initial) {
  els.q.value = initial;
  els.find.dispatchEvent(new Event("submit"));
}
