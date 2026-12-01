// Course outline column: the book's topics top to bottom, with the open lesson's steps nested under it.
import { api, esc } from "./util.js";

const aside = () => document.getElementById("syllabus");
const STATUS_TEXT = { locked: "Locked", available: "Open", learning: "In progress", practising: "Passed once", mastered: "Mastered" };

// a small convex quadrilateral, like the map's nodes; filled according to status
export function glyph(status, size = 18) {
  return `<svg class="glyph" data-status="${status}" viewBox="0 0 20 20" width="${size}" height="${size}" aria-hidden="true">
    <polygon points="3,17 1,5 15,2 19,14"/></svg>`;
}

export function showSyllabus(visible) {
  document.body.classList.toggle("has-syllabus", visible);
  if (!visible) document.body.classList.remove("syllabus-open");
}

/**
 * Render the outline.
 * opts.current: topic id of the open lesson (optional)
 * opts.steps: { items: [{label, done, reachable}], index, onGoto(i), onReset() } for the open lesson (optional)
 */
export async function renderSyllabus(book, opts = {}) {
  const el = aside();
  let g;
  try { g = await api(`/api/books/${encodeURIComponent(book)}/graph`); }
  catch { el.innerHTML = ""; return; }
  const passed = g.topics.filter((t) => t.status === "practising" || t.status === "mastered").length;
  const byChapter = {};
  g.topics.forEach((t) => (byChapter[t.chapter] ||= []).push(t));
  const chapterTitle = (n) => g.book.chapters.find((c) => c.number === n)?.title || `Chapter ${n}`;

  el.innerHTML = `
    <div class="syl-head">
      <a href="/roadmap/${esc(book)}" data-link class="syl-book">${esc(g.book.title)}</a>
      <div class="syl-elev" role="img" aria-label="${passed} of ${g.topics.length} topics passed">
        ${g.topics.map((t) => `<i data-status="${t.status}"></i>`).join("")}</div>
      <p class="meta">${passed} of ${g.topics.length} topics passed</p>
    </div>
    ${Object.entries(byChapter).map(([ch, list]) => `
      <section class="syl-chapter" aria-label="Chapter ${ch}">
        <h2><span>${ch}</span>${esc(chapterTitle(+ch))}</h2>
        <ol class="syl-topics">${list.map((t) => topicItem(book, t, opts)).join("")}</ol>
      </section>`).join("")}`;

  if (opts.steps) {
    el.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => {
      document.body.classList.remove("syllabus-open");
      opts.steps.onGoto(+b.dataset.goto);
    }));
    el.querySelector("[data-reset]")?.addEventListener("click", () => opts.steps.onReset());
  }
  el.querySelector(".syl-current")?.scrollIntoView({ block: "nearest" });
}

function topicItem(book, t, opts) {
  const current = t.id === opts.current;
  const open = t.has_lesson && t.status !== "locked";
  const lv = t.study?.level || "master";
  const right = lv !== "master" && t.has_lesson && t.status !== "locked"
    ? (t.status === "mastered" ? { working: "Done", aware: "Read" }[lv] : { working: "Working", aware: "Aware" }[lv])
    : t.status === "practising" || t.status === "mastered" ? `${t.pass_days}/${t.passes_needed} days`
    : !t.has_lesson ? "Soon" : t.status === "locked" ? "Locked" : t.status === "learning" ? `${t.step + 1}/${t.steps}` : "";
  const title = `${glyph(t.status)}<span class="syl-title">${esc(t.title)}</span><span class="syl-right">${right}</span>`;
  const label = `${t.title}, ${STATUS_TEXT[t.status]}${t.has_lesson ? "" : ", lesson not written yet"}`;
  let steps = "";
  if (current && opts.steps) {
    const s = opts.steps;
    steps = `<ol class="syl-steps" aria-label="Steps in this lesson">${s.items.map((it, i) => `
      <li class="${i === s.index ? "current" : ""} ${it.done ? "done" : ""}">
        ${it.reachable
          ? `<button type="button" data-goto="${i}" ${i === s.index ? 'aria-current="step"' : ""}><span class="n">${it.done ? "✓" : i + 1}</span>${esc(it.label)}${it.optional ? ' <span class="opt-tag">optional</span>' : ""}</button>`
          : `<span class="unreached"><span class="n">${i + 1}</span>${esc(it.label)}${it.optional ? ' <span class="opt-tag">optional</span>' : ""}</span>`}
      </li>`).join("")}</ol>
      <button type="button" class="syl-reset" data-reset>Start this topic over</button>`;
  }
  return `<li class="syl-topic ${current ? "syl-current" : ""}" data-status="${t.status}">
    ${open ? `<a href="/lesson/${esc(book)}/${esc(t.id)}" data-link aria-label="${esc(label)}" ${current ? 'aria-current="page"' : ""}>${title}</a>`
           : `<span class="syl-closed" aria-label="${esc(label)}">${title}</span>`}
    ${steps}</li>`;
}

export function initSyllabusToggle() {
  document.addEventListener("click", (e) => {
    if (e.target.closest("[data-outline-toggle]")) document.body.classList.toggle("syllabus-open");
    else if (e.target.closest("#syllabus a[data-link]")) document.body.classList.remove("syllabus-open");
  });
}

