/* Charts and the number formatting they share.
 *
 * Lifted VERBATIM out of the chat page, not rewritten. The mark specs here
 * were built against the visualization guidance and checked once; copying
 * them into a second page would mean two chart implementations drifting
 * apart, which is the same mistake as writing the sandbox a second compute
 * path instead of reusing the engine.
 *
 * What the specs are, so an edit does not quietly undo them:
 *   - the DATA'S JOB picks the form. One number is a hero figure, never a
 *     one-bar bar chart; year labels across the board mean a line.
 *   - bars <=24px with a 4px rounded data-end, square at the baseline, a
 *     2px surface gap between neighbours.
 *   - hairline solid grid, recessive axis, one series so NO legend.
 *   - selective direct labels: a value at the longest bar's tip and at a
 *     line's end, never a number on every mark.
 *   - the right gutter is MEASURED from the widest label, because a fixed
 *     64px gutter clipped "3,274,520.78".
 *   - a hover tooltip with a hit target larger than the mark.
 *   - text wears text tokens; only the mark carries the series colour.
 */

// ---------- formatting ----------

export const fmt = (n) => {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  if (Number.isInteger(n)) return n.toLocaleString();
  return n.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
};

// Axis ticks: full under 10,000, compact above. One style per axis.
export const tick = (n, max) => (max >= 10000
  ? (Math.abs(n) >= 1e6
    ? (n / 1e6).toFixed(n % 1e6 ? 1 : 0) + "M"
    : (n / 1e3).toFixed(n % 1e3 ? 1 : 0) + "K")
  : fmt(n));

export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
}[c]));

// ~px per character at the 12px system sans. Used to reserve room for a value
// label so it is never clipped by the viewBox edge.
const CHAR_PX = 7.2;
const labelWidth = (text) => String(text).length * CHAR_PX;

// ---------- tooltips ----------

/** Wire one tooltip element to every [data-tip] inside a container. */
export function attachTips(root, tipEl) {
  const show = (evt, html) => {
    tipEl.innerHTML = html;
    tipEl.style.display = "block";
    tipEl.style.left = Math.min(evt.clientX + 12, innerWidth - tipEl.offsetWidth - 8) + "px";
    tipEl.style.top = (evt.clientY - tipEl.offsetHeight - 10) + "px";
  };
  const hide = () => { tipEl.style.display = "none"; };
  root.querySelectorAll("[data-tip]").forEach((node) => {
    node.addEventListener("mousemove", (e) => show(e, node.dataset.tip));
    node.addEventListener("mouseleave", hide);
  });
  root.addEventListener("mouseleave", hide);
}

// ---------- choosing a form ----------

/** The data's job picks the form, and sometimes the right form is not a chart. */
export function chooseForm(data) {
  if (!data || !data.rows || !data.rows.length) return { kind: "none" };
  const cols = data.columns;
  const numericIdx = cols
    .map((c, i) => [c, i])
    .filter(([c, i]) => !["rows_used", "rows_excluded"].includes(c)
      && data.rows.every((r) => r[i] === null || typeof r[i] === "number"));
  const labelIdx = cols.map((c, i) => i).filter((i) => !numericIdx.some(([, ni]) => ni === i));

  // One number is a hero figure, never a one-bar bar chart.
  if (data.rows.length === 1 && numericIdx.length >= 1) {
    const [name, i] = numericIdx[0];
    return { kind: "hero", label: name, value: data.rows[0][i] };
  }
  if (numericIdx.length < 1 || labelIdx.length < 1) return { kind: "none" };

  const li = labelIdx[0];
  const [vname, vi] = numericIdx[0];
  const points = data.rows
    .map((r) => ({ label: String(r[li] ?? ""), value: r[vi] }))
    .filter((p) => typeof p.value === "number");
  if (points.length < 2) return { kind: "none" };

  // A label that is a year across the board means change-over-time.
  if (points.every((p) => /^(19|20)\d{2}$/.test(p.label.trim()))) {
    return { kind: "line", measure: vname, points };
  }

  // Past ~12 classes a chart stops helping; show the top ones and let the
  // table view carry the rest.
  const sorted = [...points].sort((a, b) => b.value - a.value);
  return {
    kind: "bar",
    measure: vname,
    points: sorted.slice(0, 12),
    omitted: Math.max(0, sorted.length - 12),
  };
}

// ---------- marks ----------

export function barChart({ measure, points, omitted }) {
  const BAR = 20; const GAP = 10; const PADL = 170; const PADT = 8; const PADB = 28;
  const max = Math.max(...points.map((p) => p.value), 0) || 1;
  // Reserve room for the value printed at the longest bar's tip. Measured,
  // not guessed: "3,274,520.78" overflows a fixed 64px gutter.
  const PADR = Math.max(64, labelWidth(fmt(max)) + 18);
  const w = 720; const h = PADT + points.length * (BAR + GAP) + PADB;
  const plotW = w - PADL - PADR;
  const peak = Math.max(...points.map((p) => p.value));

  const ticks = [0, max / 2, max].map((v) => {
    const x = PADL + (v / max) * plotW;
    return `<line x1="${x}" y1="${PADT}" x2="${x}" y2="${h - PADB}" stroke="var(--grid)" stroke-width="1"/>
            <text x="${x}" y="${h - PADB + 16}" text-anchor="middle">${esc(tick(v, max))}</text>`;
  }).join("");

  const bars = points.map((p, i) => {
    const y = PADT + i * (BAR + GAP);
    const bw = Math.max(2, (p.value / max) * plotW);
    const name = p.label.length > 26 ? p.label.slice(0, 25) + "…" : p.label;
    // Selective direct labels: only the largest bar gets a value at the tip.
    const lbl = p.value === peak
      ? `<text class="value" x="${PADL + bw + 8}" y="${y + BAR / 2 + 4}">${esc(fmt(p.value))}</text>`
      : "";
    return `<g data-tip="${esc(p.label)}: <b>${esc(fmt(p.value))}</b>">
      <rect x="0" y="${y - GAP / 2}" width="${w}" height="${BAR + GAP}" fill="transparent"/>
      <text x="${PADL - 10}" y="${y + BAR / 2 + 4}" text-anchor="end">${esc(name)}</text>
      <path d="M${PADL},${y} h${Math.max(0, bw - 4)} a4,4 0 0 1 4,4 v${BAR - 8} a4,4 0 0 1 -4,4 H${PADL} z"
            fill="var(--series-1)"/>
      ${lbl}</g>`;
  }).join("");

  const more = omitted
    ? `<p class="small muted" style="margin:6px 0 0">${omitted} more rows in the table below.</p>`
    : "";
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(measure)} by category">
    ${ticks}<line x1="${PADL}" y1="${PADT}" x2="${PADL}" y2="${h - PADB}" stroke="var(--axis)" stroke-width="1"/>
    ${bars}</svg>${more}`;
}

export function lineChart({ measure, points }) {
  const pts = [...points].sort((a, b) => +a.label - +b.label);
  const vals = pts.map((p) => p.value);
  const lo = Math.min(...vals, 0); const hi = Math.max(...vals) || 1;
  // Room for the end label, which rides the last point.
  const PADL = 64; const PADT = 14; const PADB = 30; const w = 720; const h = 260;
  const PADR = Math.max(56, labelWidth(fmt(pts[pts.length - 1].value)) + 20);
  const X = (i) => PADL + (i / Math.max(1, pts.length - 1)) * (w - PADL - PADR);
  const Y = (v) => h - PADB - ((v - lo) / (hi - lo || 1)) * (h - PADT - PADB);

  const grid = [lo, (lo + hi) / 2, hi].map((v) =>
    `<line x1="${PADL}" y1="${Y(v)}" x2="${w - PADR}" y2="${Y(v)}" stroke="var(--grid)" stroke-width="1"/>
     <text x="${PADL - 10}" y="${Y(v) + 4}" text-anchor="end">${esc(tick(v, hi))}</text>`).join("");

  const step = Math.ceil(pts.length / 8);
  const xlab = pts.map((p, i) => (i % step === 0
    ? `<text x="${X(i)}" y="${h - PADB + 18}" text-anchor="middle">${esc(p.label)}</text>`
    : "")).join("");

  const d = pts.map((p, i) => `${i ? "L" : "M"}${X(i)},${Y(p.value)}`).join(" ");
  const last = pts[pts.length - 1];
  const hits = pts.map((p, i) =>
    `<g data-tip="${esc(p.label)}: <b>${esc(fmt(p.value))}</b>">
       <rect x="${X(i) - 14}" y="${PADT}" width="28" height="${h - PADT - PADB}" fill="transparent"/>
       <circle cx="${X(i)}" cy="${Y(p.value)}" r="4" fill="var(--series-1)"
               stroke="var(--surface-1)" stroke-width="2"/></g>`).join("");

  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(measure)} over time">
    ${grid}${xlab}
    <path d="${d}" fill="none" stroke="var(--series-1)" stroke-width="2"
          stroke-linejoin="round" stroke-linecap="round"/>
    ${hits}
    <text class="value" x="${X(pts.length - 1) + 10}" y="${Y(last.value) + 4}">${esc(fmt(last.value))}</text>
  </svg>`;
}

/** One number: a hero figure, with the exact value on hover. */
export function heroFigure(form, figures) {
  const exact = (figures || []).find((f) => f.label === form.label || f.label === "");
  const shown = exact
    ? `<span class="exact" title="exact value from pandas: ${esc(exact.exact)}">${esc(fmt(form.value))}</span>`
    : esc(fmt(form.value));
  return `<div class="hero tabular">${shown}</div>
          <div class="hero-label muted">${esc(form.label)}</div>`;
}

/** Pick a form and render it. Returns "" when no chart is the right answer. */
export function renderChart(data, figures) {
  const form = chooseForm(data);
  if (form.kind === "hero") return heroFigure(form, figures);
  if (form.kind === "bar") return barChart(form);
  if (form.kind === "line") return lineChart(form);
  return "";
}

/** The table view, which must exist whenever a chart does. */
export function renderTable(data, { open = false, summary = null } = {}) {
  if (!data || !data.rows || !data.rows.length) return "";
  const isNum = data.columns.map((_, i) =>
    data.rows.every((r) => r[i] === null || typeof r[i] === "number"));
  const head = data.columns
    .map((c, i) => `<th class="${isNum[i] ? "num" : ""}">${esc(c)}</th>`).join("");
  const body = data.rows.map((r) =>
    `<tr>${r.map((v, i) =>
      `<td class="${isNum[i] ? "num" : ""}">${v === null || v === undefined ? "—" : esc(typeof v === "number" ? fmt(v) : v)}</td>`
    ).join("")}</tr>`).join("");
  const note = data.truncated
    ? `<p class="small muted" style="margin:8px 0 0">Showing the first ${data.rows.length} rows.</p>`
    : "";
  const caption =
    summary || `${data.rows.length} row${data.rows.length === 1 ? "" : "s"} as a table`;
  return `<details class="tableview"${open ? " open" : ""}>
    <summary>${esc(caption)}</summary>
    <div class="scroll"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>
    ${note}
  </details>`;
}
