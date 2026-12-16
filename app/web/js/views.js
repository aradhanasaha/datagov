/* The rail: which view is showing.
 *
 * Switching a view shows one pane and hides the other. It does NOT rebuild
 * anything, and that is the whole point - the chat log and the sandbox's
 * loaded schema are still in the DOM behind a display:none, so coming back
 * to a view finds it exactly as it was left.
 *
 * The URL is kept honest with history.pushState, so /sandbox stays linkable
 * and the back button moves between views instead of leaving the app.
 */

const VIEWS = {
  chat: { pane: "#view-chat", path: "/", title: "data.gov.in — ask" },
  sandbox: { pane: "#view-sandbox", path: "/sandbox", title: "Sandbox · data.gov.in" },
};

/** Listeners that want to know a view became visible. */
const shown = new Map();

let current = null;

/** Run `fn` the next time `name` is shown, and whenever it is shown again. */
export function onShow(name, fn) {
  if (!shown.has(name)) shown.set(name, []);
  shown.get(name).push(fn);
}

export function currentView() {
  return current;
}

export function show(name, { push = true } = {}) {
  const view = VIEWS[name];
  if (!view || name === current) return;

  for (const [key, config] of Object.entries(VIEWS)) {
    document.querySelector(config.pane).hidden = key !== name;
  }
  document.querySelectorAll(".rail .nav[data-view]").forEach((button) => {
    if (button.dataset.view === name) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });

  current = name;
  document.title = view.title;

  if (push && location.pathname !== view.path) {
    history.pushState({ view: name }, "", view.path);
  }

  measureTopbar();
  for (const fn of shown.get(name) || []) fn();
}

document.querySelectorAll(".rail .nav[data-view]").forEach((button) => {
  button.addEventListener("click", () => show(button.dataset.view));
});

// Back and forward move between views rather than out of the app.
addEventListener("popstate", (event) => {
  const name = event.state?.view || fromPath(location.pathname);
  show(name, { push: false });
});

function fromPath(path) {
  const match = Object.entries(VIEWS).find(([, c]) => c.path === path);
  return match ? match[0] : "chat";
}

/* The candidates panel is pinned below the topbar, which is itself sticky.
   The topbar's height depends on whether its controls wrapped, so it is
   measured rather than guessed - a wrong guess hides the top of the panel
   behind the bar. */
function measureTopbar() {
  const bar = document.querySelector(".view:not([hidden]) .topbar");
  if (!bar) return;
  document.documentElement.style.setProperty("--topbar-h", `${bar.offsetHeight}px`);
}

if (typeof ResizeObserver === "function") {
  const observer = new ResizeObserver(measureTopbar);
  document.querySelectorAll(".topbar").forEach((bar) => observer.observe(bar));
}

// The opening view comes from the path, so /sandbox is a real deep link.
show(fromPath(location.pathname), { push: false });
history.replaceState({ view: current }, "", location.pathname + location.search);
