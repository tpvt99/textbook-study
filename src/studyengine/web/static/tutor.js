// Tutor panel. The page tells it *where* the learner is; the server works out what they've
// attempted (so the "no solutions before an attempt" rule can't be bypassed from the browser).
import { api, esc, md, node, toast } from "./util.js";

let ctx = { book: "convex-optimization" };
let conversationId = null;
let status = null;
let busy = false;

export function setContext(next) {
  const changedQuestion = next.question_id && next.question_id !== ctx.question_id;
  ctx = { ...ctx, ...next };
  if (changedQuestion) renderContext();
}
export function resetContext(base) { ctx = { book: ctx.book, ...base }; renderContext(); }

function el() { return document.getElementById("tutor"); }

function renderContext() {
  const c = el()?.querySelector("[data-ctx]");
  if (!c) return;
  const where = [ctx.topic && `topic ${ctx.topic}`, ctx.question_id && `question ${ctx.question_id}`].filter(Boolean).join(", ");
  c.textContent = where ? `Helping with ${where}.` : "Ask about anything in the book.";
}

function addMsg(text, who) {
  const m = node(`<div class="msg ${who === "me" ? "me" : "tutor-msg"}"></div>`);
  m.innerHTML = who === "me" ? esc(text).replace(/\n/g, "<br>") : md(text, { untrusted: true });
  el().querySelector(".msgs").appendChild(m);
  m.scrollIntoView({ block: "end" });
  return m;
}

async function send(text) {
  if (busy) return;
  busy = true;
  addMsg(text, "me");
  const out = addMsg("…", "tutor");
  let acc = "";
  try {
    const r = await fetch("/api/tutor", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...ctx, message: text, conversation_id: conversationId }),
    });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, i); buf = buf.slice(i + 2);
        const event = (raw.match(/^event: (.*)$/m) || [, "message"])[1];
        const data = JSON.parse((raw.match(/^data: (.*)$/m) || [, "{}"])[1]);
        if (event === "meta") conversationId = data.conversation_id;
        else if (data.text) { acc += data.text; out.innerHTML = md(acc, { untrusted: true }); }
      }
    }
  } catch (e) {
    out.innerHTML = `<span class="error">${esc(e.message)}</span>`;
  } finally {
    busy = false;
  }
}

const WIDE = window.matchMedia("(min-width: 1280px)");

function storedCollapsed() {
  try { return localStorage.getItem("tutor-collapsed") === "1"; } catch { return false; }
}

function setDocked(collapsed) {
  document.body.classList.toggle("tutor-collapsed", collapsed);
  try { localStorage.setItem("tutor-collapsed", collapsed ? "1" : "0"); } catch { /* storage blocked */ }
  syncToggle();
}

function syncToggle() {
  const expanded = WIDE.matches ? !document.body.classList.contains("tutor-collapsed") : document.body.classList.contains("tutor-open");
  document.getElementById("tutor-toggle")?.setAttribute("aria-expanded", String(expanded));
}

export async function initTutor() {
  const aside = el();
  try { status = await api("/api/tutor/status"); } catch { status = { available: false }; }
  const on = status.available;
  aside.classList.toggle("offline", !on);
  aside.innerHTML = `
    <div class="tutor-panel">
      <header>
        <div class="tutor-title"><h3>Tutor</h3>
          <span class="pill ${on ? "online" : "offline"}">${on ? "Online" : "Offline: no API key"}</span></div>
        <button class="btn quiet" type="button" data-collapse aria-label="Hide the tutor">Hide</button>
      </header>
      <p class="tutor-ctx" data-ctx></p>
      <div class="msgs" aria-live="polite">${on ? "" : `
        <div class="offline-note">
          <p>The in-browser tutor needs an Anthropic API key, which is billed per use.</p>
          <p>You can still ask: write your question below and copy it to Claude Code in the terminal. The copy includes
          which lesson and question you're on, and whether you've attempted it.</p>
          <p class="meta">To turn it on, set <code>ANTHROPIC_API_KEY</code> before running <code>uv run study serve</code>.</p>
        </div>`}</div>
      <form>
        <label class="meta" for="tutor-input">${on ? "Ask for a hint, explain your reasoning, or paste your attempt."
          : "Your question"}</label>
        <textarea id="tutor-input" required placeholder="I think the union is convex because…"></textarea>
        <div class="row">
          ${on ? `<button class="btn" type="submit">Send</button>` : ""}
          <button class="btn ${on ? "secondary" : ""}" type="button" data-copy>Copy for terminal</button>
        </div>
      </form>
    </div>
    <button class="tutor-strip" type="button" data-expand aria-label="Show the tutor">
      <span>Tutor</span><i class="dot ${on ? "online" : "offline"}"></i></button>`;
  renderContext();
  const form = aside.querySelector("form");
  const ta = aside.querySelector("textarea");
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const t = ta.value.trim();
    if (t && on) { ta.value = ""; send(t); }
  });
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) form.requestSubmit(); });
  aside.querySelector("[data-copy]").addEventListener("click", async () => {
    const message = ta.value.trim() || "Help me with this.";
    try {
      const { prompt } = await api("/api/tutor/terminal-prompt", { method: "POST", body: { ...ctx, message } });
      await navigator.clipboard.writeText(prompt);
      toast("Copied. Paste it into Claude Code in this repo.");
    } catch (e) { toast(e.message); }
  });

  // Wide screens: a docked column you can collapse to a thin strip. Narrow screens: a drawer.
  document.body.classList.toggle("tutor-collapsed", storedCollapsed());
  const toggle = () => {
    if (WIDE.matches) setDocked(!document.body.classList.contains("tutor-collapsed"));
    else { document.body.classList.toggle("tutor-open"); syncToggle(); }
    if (!document.body.classList.contains("tutor-collapsed") || document.body.classList.contains("tutor-open")) ta.focus();
  };
  document.getElementById("tutor-toggle")?.addEventListener("click", toggle);
  aside.querySelector("[data-collapse]").addEventListener("click", () => {
    if (WIDE.matches) setDocked(true); else { document.body.classList.remove("tutor-open"); syncToggle(); }
  });
  aside.querySelector("[data-expand]").addEventListener("click", () => { setDocked(false); ta.focus(); });
  WIDE.addEventListener("change", () => { document.body.classList.remove("tutor-open"); syncToggle(); });
  syncToggle();
}
