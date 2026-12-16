/* The app's one entry point.
 *
 * Import order is the dependency order, stated here rather than left to the
 * order of <script> tags in the HTML:
 *
 *   views.js    owns which pane is visible; depends on nothing
 *   sandbox.js  needs views.show, to switch itself into view
 *   chat.js     needs sandbox.inspect, to hand over a computation
 *   theme.js    independent
 *
 * Modules execute once each, so importing views.js from two places does not
 * run it twice - which matters, because it reads the path and sets history
 * state on load.
 */

import "./views.js";
import "./sandbox.js";
import "./chat.js";
import "./theme.js";
