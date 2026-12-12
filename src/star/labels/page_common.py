"""HTML template pieces of the few-shot picker page."""


from PIL import Image

TEMPLATE = r"""<title>Object Few-Shot Picker</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
/* Layout: a long, scannable ledger. One section per task, one row per phase, six candidate pairs per row; a sticky bar carries the
   task index and the save state. Colour carries state only: teal = chosen, amber = suggested. */
:root {
  --bg: #f1f3f5; --surface: #ffffff; --ink: #16212b; --muted: #566473; --line: #d3d9e0;
  --accent: #0b6a85; --accent-soft: #d9ebf1; --suggest: #8a4d00; --suggest-soft: #fbecd2; --ok: #1b6e41;
  --font-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #11171d; --surface: #1a222a; --ink: #e5eaef; --muted: #98a6b4; --line: #2d3843;
  --accent: #5cc2de; --accent-soft: #16313a; --suggest: #f0b25a; --suggest-soft: #3a2b13; --ok: #6fd09a; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #11171d; --surface: #1a222a; --ink: #e5eaef; --muted: #98a6b4; --line: #2d3843;
  --accent: #5cc2de; --accent-soft: #16313a; --suggest: #f0b25a; --suggest-soft: #3a2b13; --ok: #6fd09a; color-scheme: dark; }
body { background: var(--bg); color: var(--ink); font-family: var(--font-body); font-size: 15px; line-height: 1.5; padding-inline: 16px; padding-block: 0 48px; }
.wrap { max-width: 1240px; margin-inline: auto; }
h1 { font-size: 26px; line-height: 1.2; font-weight: 600; margin: 28px 0 8px; text-wrap: balance; }
h2 { font-size: 19px; line-height: 1.3; font-weight: 600; margin: 0; text-wrap: balance; }
.mono { font-family: var(--font-mono); font-size: 12.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.intro { max-width: 68ch; color: var(--muted); margin: 0 0 6px; }
.intro b { color: var(--ink); font-weight: 600; }
.bar { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 5; background: var(--bg); border-bottom: 1px solid var(--line);
  margin-inline: -16px; padding: 10px 16px; display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; min-width: 0; }
.chips a { font-family: var(--font-mono); font-size: 12.5px; color: var(--ink); text-decoration: none; border: 1px solid var(--line);
  background: var(--surface); border-radius: 6px; padding: 3px 9px; }
.chips a:hover, .chips a:focus-visible { border-color: var(--accent); outline: none; }
.chips a.edited { border-color: var(--accent); background: var(--accent-soft); }
.actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-left: auto; }
button { font: inherit; font-weight: 500; color: var(--ink); background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 6px 12px; cursor: pointer; }
button:hover, button:focus-visible { border-color: var(--accent); outline: none; }
button.primary { background: var(--accent); border-color: var(--accent); color: var(--bg); }
#status { font-size: 13px; color: var(--muted); min-width: 0; }
#status.ok { color: var(--ok); }
section.task { margin-top: 34px; scroll-margin-top: 96px; }
.task-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 14px; padding-bottom: 8px; border-bottom: 2px solid var(--ink); }
.row { display: grid; grid-template-columns: minmax(0, 250px) minmax(0, 1fr); gap: 12px 20px; padding: 16px 0; border-bottom: 1px solid var(--line); }
.row h3 { margin: 0 0 4px; font-size: 14px; font-weight: 600; display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
.row p { margin: 0 0 6px; font-size: 13.5px; color: var(--muted); }
.row p b { color: var(--ink); font-weight: 500; }
.strip { display: grid; grid-template-columns: repeat(auto-fill, minmax(268px, 1fr)); gap: 12px; min-width: 0; }
.card { background: var(--surface); border: 2px solid var(--line); border-radius: 8px; padding: 8px; display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.card.on { border-color: var(--accent); background: var(--accent-soft); }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.pair button { padding: 0; border: 0; background: none; border-radius: 4px; position: relative; line-height: 0; display: block; }
.im { display: block; width: 100%; aspect-ratio: 1; border-radius: 4px; background-color: var(--line); background-repeat: no-repeat; }
.pair .cap { position: absolute; left: 4px; bottom: 4px; font: 500 10.5px/1 var(--font-mono); letter-spacing: .04em; text-transform: uppercase;
  background: rgba(10, 16, 22, .72); color: #fff; padding: 3px 5px; border-radius: 3px; }
.pick { display: flex; align-items: center; gap: 8px; cursor: pointer; flex-wrap: wrap; }
.pick input { accent-color: var(--accent); width: 16px; height: 16px; margin: 0; }
.pick:has(input:focus-visible) { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 4px; }
.tag { font-family: var(--font-mono); font-size: 11px; letter-spacing: .03em; color: var(--suggest); background: var(--suggest-soft); border-radius: 4px; padding: 1px 6px; }
.zoom { position: fixed; inset: 0; z-index: 20; background: rgba(8, 12, 16, .88); display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 10px; padding: 16px; overflow: auto; }
.zoom .both { display: flex; flex-wrap: wrap; gap: 12px; justify-content: center; }
.zoom .im { width: min(46vw, 78vh); min-width: 240px; max-width: 100%; border-radius: 6px; }
.zoom p { color: #dfe6ec; margin: 0; font-family: var(--font-mono); font-size: 12.5px; }
details summary { cursor: pointer; font-size: 13px; color: var(--accent); }
@media (max-width: 760px) { .row { grid-template-columns: minmax(0, 1fr); } .actions { margin-left: 0; } }
@media (prefers-reduced-motion: no-preference) { .card { transition: border-color .12s, background-color .12s; } }
</style>
<div class="wrap">
<h1>LIBERO-Object few-shot references</h1>
<p class="intro">For every task and phase, pick the one frame that best shows that phase. The judge sees these five pairs (third-person view,
then wrist view) before each frame it labels. The amber <span class="tag">suggested</span> card is the frame closest to the middle of its
time bin. <b>Time-based progress only chose which frames to show; it is not a label.</b> Look for a clear grasp and a clear destination in
phases 3 to 5, and prefer five different demonstrations within a task. Click a picture to enlarge it.</p>
<p class="intro">Your choices save on this page as you go. A saved pick is a draft; tell Claude when it is final.</p>
<div class="bar" id="bar">
  <nav class="chips" aria-label="Tasks">__CHIPS__</nav>
  <div class="actions"><span id="status" aria-live="polite"></span>
    <button type="button" id="reset">Reset to suggestions</button>
    <button type="button" id="copy">Copy JSON</button>
    <button type="button" class="primary" id="save">Save selection</button></div>
</div>
<textarea id="out" readonly hidden aria-label="Selection JSON" style="width:100%;height:120px;margin-top:10px;font-family:var(--font-mono)"></textarea>
__SECTIONS__
</div>
<div class="zoom" id="zoom" hidden role="dialog" aria-modal="true" aria-label="Enlarged pair"><div class="both" id="zoom-body"></div><p id="zoom-meta"></p></div>
<script>
const DOC = "fewshot/object-selection";
const statusEl = document.getElementById("status");
let db = null, saveTimer = null, writing = false, dirty = false;

function selection() {
  const out = {}; let changed = 0, n = 0;
  document.querySelectorAll("input[type=radio]:checked").forEach(i => {
    const m = i.name.match(/^t(\d+)p(\d+)$/); (out[m[1]] = out[m[1]] || {})[m[2]] = i.value; n++;
    if (i.dataset.suggested !== "1") changed++; });
  return { selection: out, rows: n, changed };
}
function paint() {
  document.querySelectorAll(".card").forEach(c => c.classList.toggle("on", c.querySelector("input").checked));
  const edited = {};
  document.querySelectorAll("input[type=radio]:checked").forEach(i => { if (i.dataset.suggested !== "1") edited[i.name.match(/^t(\d+)/)[1]] = true; });
  document.querySelectorAll(".chips a").forEach(a => a.classList.toggle("edited", !!edited[a.dataset.task]));
}
function say(text, ok) { statusEl.textContent = text; statusEl.className = ok ? "ok" : ""; }
async function save(now) {
  const s = selection();
  if (!db) { say("Storage unavailable here: use Copy JSON and paste it to Claude."); return; }
  if (writing) { dirty = true; return; }
  writing = true; dirty = false;
  try {
    await db.doc(DOC).set({ selection: s.selection, rows: s.rows, changed: s.changed, savedAt: new Date().toISOString(), version: 1 });
    say("Saved " + new Date().toLocaleTimeString() + " · " + s.changed + " of " + s.rows + " rows changed from the suggestion", true);
  } catch (e) { say("Not saved (" + ((e && e.code) || "error") + "). Use Copy JSON."); }
  writing = false; if (dirty) save();
}
function onChange() { paint(); say("Unsaved changes…"); clearTimeout(saveTimer); saveTimer = setTimeout(save, 800); }
document.addEventListener("change", e => { if (e.target.matches("input[type=radio]")) onChange(); });
document.getElementById("save").addEventListener("click", () => { clearTimeout(saveTimer); save(); });
document.getElementById("reset").addEventListener("click", () => {
  document.querySelectorAll("input[data-suggested='1']").forEach(i => i.checked = true); onChange(); });
document.getElementById("copy").addEventListener("click", () => {
  const text = JSON.stringify(selection()), out = document.getElementById("out"); out.value = text; out.hidden = false;
  const fallback = () => { out.focus(); out.select(); say("Selected: copy it with Ctrl/Cmd+C."); };
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(() => say("Copied. Paste it to Claude.", true), fallback); else fallback(); });

const zoom = document.getElementById("zoom");
document.addEventListener("click", e => {
  const b = e.target.closest("button[data-zoom]"); if (!b) return;
  const card = b.closest(".card"), body = document.getElementById("zoom-body"); body.textContent = "";
  card.querySelectorAll(".im").forEach(im => { const c = im.cloneNode(false); c.removeAttribute("aria-label"); body.appendChild(c); });
  document.getElementById("zoom-meta").textContent = card.dataset.meta + " · third-person left, wrist right · click anywhere to close";
  zoom.hidden = false; });
zoom.addEventListener("click", () => { zoom.hidden = true; });
document.addEventListener("keydown", e => { if (e.key === "Escape") zoom.hidden = true; });

(async () => {
  paint();
  try { db = await claude.use("db"); } catch (e) { db = null; }
  if (!db) { say("Storage unavailable here: use Copy JSON."); return; }
  try {
    const snap = await db.doc(DOC).get();
    if (snap.exists) {
      const saved = snap.data().selection || {}; let n = 0;
      for (const t in saved) for (const p in saved[t]) { const el = document.getElementById("c-" + saved[t][p]); if (el) { el.checked = true; n++; } }
      paint(); say("Restored your saved picks (" + n + " rows).", true);
    } else say("Nothing saved yet: the suggestions are preselected.");
  } catch (e) { say("Could not read saved picks (" + ((e && e.code) || "error") + ")."); }
})();
</script>
"""

def sprite(members, path):
    """One JPEG per row: agent views in the top row, wrist views below, one column per candidate (256 px tiles)."""
    n = len(members)
    canvas = Image.new("RGB", (256 * n, 512))
    for k, r in enumerate(members):
        canvas.paste(Image.open(r["agent_image"]).convert("RGB").resize((256, 256)), (256 * k, 0))
        canvas.paste(Image.open(r["wrist_image"]).convert("RGB").resize((256, 256)), (256 * k, 256))
    canvas.save(path, quality=90)
