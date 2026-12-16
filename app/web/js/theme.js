// The theme toggle, shared by every page that has a #theme button.
//
// Three states exist, not two: "follow the OS", "light", "dark". A page starts
// in the first and only ever leaves it, because a person who clicks the button
// has said something the OS preference should stop overriding.
//
// The read that restores the choice before first paint is NOT here - it is an
// inline <script> in each page's <head>, because a module is deferred and a
// deferred read repaints the page in the wrong theme first.

const root = document.documentElement;

function current() {
  const set = root.getAttribute("data-theme");
  if (set === "dark" || set === "light") return set;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function toggleTheme() {
  const next = current() === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  try {
    localStorage.setItem("theme", next);
  } catch {
    /* private mode: the choice holds for this page only */
  }
}

const button = document.querySelector("#theme");
if (button) button.addEventListener("click", toggleTheme);
