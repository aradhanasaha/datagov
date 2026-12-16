/* The test-session browser.
 *
 * Moved out of sessions.html unchanged in BEHAVIOUR - the page used to carry
 * its own copy of the design tokens and its own theme toggle; both now come
 * from app.css and theme.js.
 *
 * This page is the eval set seen from the outside: every row is a session a
 * tester drove by hand, and the ratings on its answers are what `from_sessions`
 * harvests into eval questions.
 */

const $ = (sel, root = document) => root.querySelector(sel);

const esc = (s) =>
  String(s ?? "").replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

const when = (iso) => {
  if (!iso) return "";
  const d = new Date(iso);
  const mins = Math.round((Date.now() - d) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return mins + "m ago";
  if (mins < 1440) return Math.round(mins / 60) + "h ago";
  return d.toLocaleDateString();
};

async function loadList() {
  const tester = $("#filter").value.trim();
  const url =
    "/v1/sessions?limit=100" +
    (tester ? `&tester=${encodeURIComponent(tester)}` : "");
  const { sessions } = await (await fetch(url)).json();

  const totals = sessions.reduce(
    (a, s) => ({
      sessions: a.sessions + 1,
      turns: a.turns + s.turns,
      liked: a.liked + s.liked,
      disliked: a.disliked + s.disliked,
    }),
    { sessions: 0, turns: 0, liked: 0, disliked: 0 },
  );
  const rated = totals.liked + totals.disliked;

  // Five stat tiles, not a chart: these are five unrelated counts, and a bar
  // chart of unrelated counts invites a comparison that means nothing.
  $("#stats").innerHTML = [
    ["sessions", totals.sessions],
    ["answers", totals.turns],
    [
      "rated",
      rated
        ? `${rated} (${Math.round((rated / (totals.turns || 1)) * 100)}%)`
        : "0",
    ],
    ["liked", totals.liked],
    ["disliked", totals.disliked],
  ]
    .map(
      ([k, v]) => `<div class="tile"><div class="v tabular">${esc(v)}</div>
                   <div class="k">${k}</div></div>`,
    )
    .join("");

  if (!sessions.length) {
    $("#view").innerHTML = `<div class="card empty muted">No sessions yet.
      <a href="/">Ask something</a> and it will appear here.</div>`;
    return;
  }

  $("#view").innerHTML = `<div class="card tablecard"><table><thead><tr>
      <th>first question</th><th class="hide-sm">tester</th>
      <th class="num">turns</th><th class="num">rated</th>
      <th class="hide-sm">last active</th></tr></thead><tbody>
    ${sessions
      .map(
        (s) => `<tr data-id="${esc(s.id)}">
      <td>${esc(s.first_question || "(no question)")}</td>
      <td class="hide-sm muted">${esc(s.tester || "—")}</td>
      <td class="num">${s.turns}</td>
      <td class="num"><span class="up">${s.liked ? "+" + s.liked : ""}</span>
          <span class="down">${s.disliked ? " -" + s.disliked : ""}</span>
          ${!s.liked && !s.disliked ? '<span class="muted">—</span>' : ""}</td>
      <td class="hide-sm muted small">${esc(when(s.last_active_at))}</td>
    </tr>`,
      )
      .join("")}</tbody></table></div>`;
}

async function loadSession(id) {
  const { messages } = await (
    await fetch(`/v1/sessions/${id}/messages`)
  ).json();

  // The API returns a flat message list; a turn is a question plus whatever
  // answer followed it. An answer with no question before it still shows.
  const turns = [];
  for (const m of messages) {
    if (m.role === "user") turns.push({ q: m.content, a: null });
    else if (turns.length) turns[turns.length - 1].a = m;
    else turns.push({ q: "(no question recorded)", a: m });
  }

  $("#stats").innerHTML = "";
  $("#view").innerHTML = `
    <p><button id="back" class="ghost" type="button">&larr; all sessions</button>
       <span class="muted small">&nbsp;session ${esc(id)}</span></p>
    ${turns
      .map(
        (t) => `<div class="turn">
      <div class="q">${esc(t.q)}</div>
      ${
        t.a
          ? `<div class="card a">
        <span class="verdict">${
          t.a.rating === 1
            ? '<span class="up">&#128077; liked</span>'
            : t.a.rating === -1
              ? '<span class="down">&#128078; disliked</span>'
              : '<span class="muted">not rated</span>'
        }</span>
        ${esc(t.a.content)}
        <div class="small muted" style="margin-top:8px">
          ${t.a.resource_id ? "dataset " + esc(t.a.resource_id) : "no dataset"}
          ${t.a.prompt_version ? " · " + esc(t.a.prompt_version) : ""}
        </div></div>`
          : ""
      }
    </div>`,
      )
      .join("")}`;
  $("#back").addEventListener("click", loadList);
}

document.addEventListener("click", (event) => {
  const row = event.target.closest("tbody tr[data-id]");
  if (row) loadSession(row.dataset.id);
});

$("#filter").addEventListener("input", () => loadList());

loadList();
