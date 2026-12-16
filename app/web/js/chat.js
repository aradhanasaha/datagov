/* The chat window.
 *
 * Moved out of index.html unchanged in BEHAVIOUR - only the markup and the
 * chart helpers moved. Everything the test sessions depend on is still here
 * and still works the same way, because sessions are in flight:
 *
 *   - the tester name is sent with every message AND every rating, and is
 *     remembered in localStorage so it is typed once.
 *   - session_id is carried forward, so a follow-up keeps its context.
 *   - clarification options are BUTTONS. Printed as text they dead-end a
 *     session: the tester has to retype their question, which is exactly the
 *     moment we most want to see what they would really do.
 *   - an unverified answer says so. The model's wording failed the number
 *     check and a templated summary is shown instead.
 *   - the pending turn names its stage and counts seconds. A static line for
 *     six seconds reads as a hang. The stages are indicative, not measured.
 */

import { ApiError } from "./api.js";
import { attachTips, esc, fmt, renderChart, renderTable } from "./charts.js";
import { inspect as openInSandbox } from "./sandbox.js";

const $ = (sel, root = document) => root.querySelector(sel);

const els = {
  ask: $("#ask"),
  q: $("#q"),
  log: $("#log"),
  tester: $("#tester"),
  session: $("#session"),
  tip: $("#tip"),
  empty: $("#empty"),
};

let sessionId = null;

const tester = () => (els.tester.value.trim() || null);

// ---------- one turn ----------

function render(turn) {
  const data = turn.data;
  const chart = renderChart(data, turn.figures);

  const flags = [];
  if (turn.type === "error") {
    flags.push(`<span class="flag error">error</span>`);
  } else if (turn.type === "answer" && !turn.answer_verified) {
    flags.push(`<span class="flag unverified">unverified — the model's wording failed
      the number check, so a templated summary is shown</span>`);
  }

  const clarification = turn.clarification
    ? `<p class="answer">${esc(turn.clarification.question)}</p>
       <div class="options">${turn.clarification.options
         .map((o) => `<button type="button" class="option" data-option="${esc(o)}">${esc(o)}</button>`)
         .join("")}</div>`
    : "";

  // The deterministic search found nothing on the words asked, and different
  // words were searched instead. Shown, not hidden: the answer below is about
  // the words that were USED, which is a different question from the one
  // typed, and the person is the only one who can say whether that is fine.
  const rewrite = turn.rewrite
    ? `<p class="small swap">
         <strong>Your words found nothing.</strong>
         Searched for ${turn.rewrite.used.map((t) => `<code>${esc(t)}</code>`).join(" ")}
         instead of ${turn.rewrite.asked.map((t) => `<code>${esc(t)}</code>`).join(" ")}.
       </p>`
    : "";

  const sources = (turn.sources || []).map((s) =>
    `<p class="small source muted">Source:
       <a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a></p>`).join("");

  // Every answer can be rated, and a thumbs up is the only action on this
  // page that teaches the ranking.
  const rate = turn.message_id
    ? `<div class="rate" data-message="${turn.message_id}">
         <span class="small muted">Was this useful?</span>
         <button type="button" class="ghost" data-rating="1" aria-pressed="false">&#128077; Yes</button>
         <button type="button" class="ghost" data-rating="-1" aria-pressed="false">&#128078; No</button>
         <span class="small muted feedback-note"></span>
       </div>`
    : "";

  // A BUTTON, not a link. A link reloads the document, which destroys this
  // log - the very thing the single-document layout exists to prevent. It
  // carries the whole plan, so the sandbox reproduces THIS computation rather
  // than merely opening its dataset: without the filters it would fetch a
  // different set of rows and show a figure the answer never quoted.
  const inspect = turn.plan
    ? `<button type="button" class="inspect" data-inspect="${esc(JSON.stringify(turn.plan))}"
          data-question="${esc(turn.question)}"
          title="Open this computation in the sandbox">inspect in sandbox &rarr;</button>`
    : "";

  const el = document.createElement("article");
  el.className = "turn";
  el.innerHTML = `
    <div class="bubble question">${esc(turn.question)}</div>
    <div class="bubble reply card">
      ${flags.join(" ")}
      ${rewrite}
      ${turn.answer ? `<p class="answer">${esc(turn.answer)}</p>` : ""}
      ${clarification}
      ${chart}
      ${renderTable(data)}
      ${turn.coverage ? `<p class="small muted coverage">${esc(turn.coverage)}</p>` : ""}
      ${sources}
      ${rate}
      <p class="small muted meta">
        ${turn.latency_ms ? turn.latency_ms.toLocaleString() + " ms" : ""} ${inspect}
      </p>
    </div>`;
  attachTips(el, els.tip);
  return el;
}

function pendingTurn(question) {
  const el = document.createElement("article");
  el.className = "turn";
  el.innerHTML = `
    <div class="bubble question">${esc(question)}</div>
    <div class="bubble reply card muted">
      <span class="spinner"></span>
      <span class="stage">Searching the catalog</span>
      <span class="elapsed tabular small"></span>
    </div>`;
  return el;
}

const STAGES = [
  [0, "Searching the catalog"],
  [1200, "Choosing a dataset"],
  [4000, "Fetching rows"],
  [6500, "Writing the answer"],
];

// ---------- asking ----------

els.ask.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = els.q.value.trim();
  if (!question) return;
  els.q.value = "";
  if (els.empty) els.empty.hidden = true;

  const pending = pendingTurn(question);
  els.log.prepend(pending);

  const startedAt = Date.now();
  const ticker = setInterval(() => {
    const ms = Date.now() - startedAt;
    const stage = [...STAGES].reverse().find(([at]) => ms >= at);
    const stageEl = pending.querySelector(".stage");
    if (stageEl && stage) stageEl.textContent = stage[1];
    const elapsed = pending.querySelector(".elapsed");
    if (elapsed) elapsed.textContent = (ms / 1000).toFixed(1) + "s";
  }, 100);

  try {
    const response = await fetch("/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: question, session_id: sessionId, tester: tester() }),
    });
    clearInterval(ticker);
    const body = await response.json();

    if (!response.ok) {
      pending.querySelector(".reply").innerHTML =
        `<span class="flag error">${esc((body.error && body.error.code) || response.status)}</span>
         <p class="answer">${esc((body.error && body.error.message) || "Request failed.")}</p>`;
      return;
    }
    sessionId = body.session_id;
    els.session.textContent = "session " + sessionId.slice(0, 8);
    pending.replaceWith(render({ ...body, question }));
  } catch (error) {
    clearInterval(ticker);
    pending.querySelector(".reply").innerHTML =
      `<span class="flag error">network</span>
       <p class="answer">${esc(error instanceof ApiError ? error.message : String(error))}</p>`;
  }
});

// A clarification option is just the next question, asked for them.
document.addEventListener("click", (event) => {
  const option = event.target.closest(".option");
  if (!option) return;
  els.q.value = option.dataset.option;
  els.ask.requestSubmit();
});

// Hand this answer's own computation to the sandbox and switch view. The log
// stays exactly where it is, because nothing unloads.
document.addEventListener("click", (event) => {
  const button = event.target.closest(".inspect");
  if (!button) return;
  const plan = JSON.parse(button.dataset.inspect);
  openInSandbox({
    resourceId: plan.resource_id,
    question: button.dataset.question,
    op: plan.op,
    column: plan.column,
    group_by: plan.group_by,
    filters: plan.filters,
  });
});

// ---------- rating ----------

document.addEventListener("click", async (event) => {
  const button = event.target.closest(".rate button");
  if (!button) return;
  const box = button.closest(".rate");
  const note = box.querySelector(".feedback-note");
  box.querySelectorAll("button").forEach((b) => {
    b.setAttribute("aria-pressed", String(b === button));
  });
  try {
    const response = await fetch("/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message_id: Number(box.dataset.message),
        rating: Number(button.dataset.rating),
        tester: tester(),
      }),
    });
    const body = await response.json();
    note.textContent = !response.ok
      ? ((body.error && body.error.message) || "could not save")
      : body.confirmation_recorded
        ? `thanks — this dataset now has ${body.confirm_count} confirmation${body.confirm_count === 1 ? "" : "s"}`
        : "thanks — recorded";
  } catch {
    note.textContent = "could not save";
  }
});

// ---------- chrome ----------

$("#newsession").addEventListener("click", () => {
  sessionId = null;
  els.session.textContent = "";
  els.log.innerHTML = "";
  if (els.empty) els.empty.hidden = false;
  els.q.focus();
});

// The tester name is the whole attribution mechanism, so it is remembered.
try { els.tester.value = localStorage.getItem("tester") || ""; } catch { /* private mode */ }
els.tester.addEventListener("change", (event) => {
  try { localStorage.setItem("tester", event.target.value.trim()); } catch { /* private mode */ }
});

// A suggestion chip just fills the box and asks.
document.querySelectorAll("[data-suggest]").forEach((chip) => {
  chip.addEventListener("click", () => {
    els.q.value = chip.dataset.suggest;
    els.ask.requestSubmit();
  });
});

els.q.focus();
