// Shared helpers: API calls, Markdown + KaTeX rendering, escaping, toasts.

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// Learning logic always runs in the browser engine (same code locally and on the public site).
// The network is only used for local-server extras (/api/local/...) and progress sync (/api/sync/...).
let LOCAL = null;   // the local server's status, or null on the public (static) site
export const isLocal = () => LOCAL !== null;
export const localStatus = () => LOCAL;
export async function detectLocal() {
  if (typeof window !== "undefined" && window.STUDY_STATIC) { LOCAL = null; return null; }
  try {
    const r = await fetch("/api/local/status");
    LOCAL = r.ok ? await r.json() : null;
  } catch { LOCAL = null; }
  return LOCAL;
}
let enginePromise = null;
export function engine() {
  if (!enginePromise) {
    enginePromise = (async () => {
      const [{ createEngine }, library] = await Promise.all([
        import("./engine/engine.js"),
        fetch("/data/library.json").then((r) => { if (!r.ok) throw new Error("Couldn't load the course data."); return r.json(); }),
      ]);
      return createEngine({ library });
    })();
  }
  return enginePromise;
}

const NETWORK = ["/api/local/", "/api/sync/"];
export async function api(path, { method = "GET", body } = {}) {
  if (!NETWORK.some((p) => path.startsWith(p))) {
    const e = await engine();
    try { return structuredClone(e.handle(method, path, body)); }
    catch (err) { const x = new Error(err.message); x.status = err.status || 500; throw x; }
  }
  const r = await fetch(path, {
    method, headers: body !== undefined ? { "Content-Type": "application/json" } : {},
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const d = (await r.json()).detail;
      detail = typeof d === "string" ? d : Array.isArray(d) ? d.map((e) => e.msg).join("; ") : JSON.stringify(d);
    } catch { /* not JSON */ }
    const err = new Error(detail);
    err.status = r.status;
    throw err;
  }
  return (r.headers.get("content-type") || "").includes("json") ? r.json() : r.text();
}

// Wait for the CDN scripts (marked, KaTeX). If they never load (offline), fall back to plain text.
let libs = null;
export function ready() {
  if (!libs) {
    libs = new Promise((resolve) => {
      const t0 = Date.now();
      (function poll() {
        if ((window.marked && window.katex) || Date.now() - t0 > 6000) resolve();
        else setTimeout(poll, 30);
      })();
    });
  }
  return libs;
}

function renderMath(tex, display) {
  if (!window.katex) return esc(display ? `$$${tex}$$` : `$${tex}$`);
  try { return window.katex.renderToString(tex, { displayMode: display, throwOnError: false, strict: "ignore" }); }
  catch { return esc(tex); }
}

/** Markdown with $inline$ and $$display$$ math. Set untrusted=true for model output (raw HTML is escaped). */
export function md(src, { inline = false, untrusted = false } = {}) {
  const maths = [];
  let s = String(src ?? "");
  if (untrusted) s = s.replace(/</g, "&lt;");
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => `@@MATH${maths.push([t, true]) - 1}@@`);
  s = s.replace(/(^|[^\\$])\$([^$\n]+?)\$/g, (_, pre, t) => `${pre}@@MATH${maths.push([t, false]) - 1}@@`);
  let html;
  if (window.marked) html = inline ? window.marked.parseInline(s) : window.marked.parse(s);
  else html = inline ? esc(s) : `<p>${esc(s).replace(/\n\n/g, "</p><p>")}</p>`;
  return html.replace(/@@MATH(\d+)@@/g, (_, i) => renderMath(maths[+i][0], maths[+i][1]));
}

let toastTimer;
export function toast(msg) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
}

export function html(strings, ...values) {
  return strings.reduce((acc, s, i) => acc + s + (i < values.length ? values[i] : ""), "");
}

export function node(markup) {
  const t = document.createElement("template");
  t.innerHTML = markup.trim();
  return t.content.firstElementChild;
}

// The PDF is only on your own machine, so the public site links to no PDF.
export const pdfLink = (book, pages, offset) =>
  pages && isLocal() ? `/api/books/${encodeURIComponent(book)}/pdf#page=${pages[0] + offset}` : null;

export function downloadText(filename, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = filename;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
