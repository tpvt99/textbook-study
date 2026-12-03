import { api, detectLocal, downloadText, engine, esc, isLocal, localStatus, md, node, pdfLink, ready, toast } from "./util.js";
import { createSync, formatKey, makeKey } from "./sync.js";
import { pythonLoaded, runInBrowser, runSnippet } from "./runner.js";
import { pythonEditor } from "./editor.js";
import { renderQuestion } from "./questions.js";
import { mountWidget } from "./widgets.js";
import { initTutor, resetContext, setContext, setContextProvider } from "./tutor.js";
import { initSyllabusToggle, renderSyllabus, showSyllabus } from "./syllabus.js";

// The book this page is about. A public site carries one book (built with --book); the local server can carry
// several, and then the menu shows a switcher. Set at boot, and by any /roadmap/<book> or /lesson/<book>/... route.
let BOOK = null;
let BOOKS = [];
const BOOK_KEY = "textbook-study-book";
// Each book has its own look. "atlas" is the original; "typeset" is a math-book look: one reading column with side
// notes in the margin, a top bar instead of the left rail, and the outline and tutor as drawers.
const THEME_ICON = { atlas: "/static/icon.svg", typeset: "/static/icon-typeset.svg" };
const THEME_FONTS = { typeset: "https://fonts.googleapis.com/css2?family=STIX+Two+Text:ital,wght@0,400;0,600;1,400;1,600&family=Source+Sans+3:wght@400;500;600;700&display=swap" };
const ATLAS_BRAND = document.querySelector(".rail .brand")?.innerHTML || "";
const theme = () => document.body.dataset.bookTheme || "atlas";
function applyTheme(b) {
  const t = THEME_ICON[b.theme] ? b.theme : "atlas";
  document.body.dataset.bookTheme = t;
  try { localStorage.setItem("textbook-study-theme", t); } catch { /* storage blocked */ }
  document.querySelector('link[rel="icon"]')?.setAttribute("href", THEME_ICON[t]);
  if (THEME_FONTS[t] && !document.querySelector(`link[data-theme-fonts="${t}"]`)) {
    const l = document.createElement("link");
    l.rel = "stylesheet"; l.href = THEME_FONTS[t]; l.dataset.themeFonts = t;
    document.head.appendChild(l);
  }
  const brand = document.querySelector(".rail .brand");
  if (brand) brand.innerHTML = t === "typeset"
    ? `<img src="${THEME_ICON.typeset}" alt="" width="30" height="30"><span class="brand-name">${esc(b.title)}</span>` : ATLAS_BRAND;
}
function setBook(slug) {
  if (!BOOKS.some((b) => b.slug === slug)) return;
  BOOK = slug;
  try { localStorage.setItem(BOOK_KEY, slug); } catch { /* storage blocked */ }
  const b = BOOKS.find((x) => x.slug === slug);
  applyTheme(b);
  document.title = b.title;
  document.querySelector('[data-nav="map"]')?.setAttribute("href", `/roadmap/${slug}`);
  const sel = document.getElementById("book-switch");
  if (sel) sel.value = slug;
}
async function initBooks() {
  BOOKS = await api("/api/books");
  let stored = null;
  try { stored = localStorage.getItem(BOOK_KEY); } catch { /* storage blocked */ }
  setBook(BOOKS.some((b) => b.slug === stored) ? stored : BOOKS[0].slug);
  if (BOOKS.length > 1) {
    const sel = document.createElement("select");
    sel.id = "book-switch"; sel.className = "book-switch"; sel.setAttribute("aria-label", "Book");
    sel.innerHTML = BOOKS.map((b) => `<option value="${esc(b.slug)}">${esc(b.title)}</option>`).join("");
    sel.value = BOOK;
    sel.addEventListener("change", () => { setBook(sel.value); go("/"); });
    document.querySelector(".rail .brand").after(sel);
  }
}
const main = document.getElementById("main");

// ------------------------------------------------------------------ router
const routes = [
  [/^\/$/, viewToday, "today"],
  [/^\/welcome$/, viewWelcome, "today"],
  [/^\/(?:roadmap|map)\/([^/]+)$/, viewMap, "map"],   // /map/ kept so old links still work
  [/^\/lesson\/([^/]+)\/([^/]+)$/, viewLesson, "map"],
  [/^\/review$/, viewReview, "review"],
  [/^\/plan$/, viewPlan, "plan"],
];

async function route() {
  if (location.pathname === "/" && await firstVisit()) history.replaceState({}, "", "/welcome");
  const path = location.pathname;
  const inBook = path.match(/^\/(?:roadmap|map|lesson)\/([^/]+)/);
  if (inBook) setBook(decodeURIComponent(inBook[1]));
  for (const [re, view, nav] of routes) {
    const m = path.match(re);
    if (!m) continue;
    document.querySelectorAll("[data-nav]").forEach((a) => a.removeAttribute("aria-current"));
    document.querySelector(`[data-nav="${nav}"]`)?.setAttribute("aria-current", "page");
    resetContext({ book: BOOK });
    showSyllabus((nav === "today" && view !== viewWelcome) || view === viewLesson);
    document.body.classList.remove("tutor-open");
    main.innerHTML = `<p class="meta">Loading…</p>`;
    try { await view(...m.slice(1).map(decodeURIComponent)); }
    catch (e) { main.innerHTML = `<div class="page"><h1>Something went wrong</h1><p class="error">${esc(e.message)}</p>
      <p><a href="/" data-link>Back to today</a></p></div>`; }
    main.focus({ preventScroll: true });
    window.scrollTo(0, 0);
    refreshBadge();
    return;
  }
  main.innerHTML = `<div class="page"><h1>Page not found</h1><p><a href="/" data-link>Go to today</a></p></div>`;
}

export function go(path) { history.pushState({}, "", path); route(); }
document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-link]");
  if (a && !e.metaKey && !e.ctrlKey && a.origin === location.origin) { e.preventDefault(); go(a.pathname + a.hash); }
});
window.addEventListener("popstate", route);

async function refreshBadge() {
  try {
    const s = await api("/api/stats");
    const b = document.getElementById("due-badge");
    b.hidden = !s.due_now;
    b.textContent = s.due_now > 99 ? "99+" : s.due_now;           // keeps the label inside the menu
    b.setAttribute("aria-label", `${s.due_now} due`);
  } catch { /* offline */ }
}

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;

// ------------------------------------------------------------------ Welcome (first visit; reopen from Plan)
const WELCOMED = "textbook-study-welcomed";
// Shown once per browser, the first time it opens the home page (existing learners see it once too).
async function firstVisit() {
  try { return !localStorage.getItem(WELCOMED); } catch { return false; }
}

async function viewWelcome() {
  try { localStorage.setItem(WELCOMED, "1"); } catch { /* storage blocked */ }
  const books = await api("/api/books");
  const b = books.find((x) => x.slug === BOOK) || books[0];
  const next = (await api("/api/stats")).next_topic[b.slug];
  main.innerHTML = `<div class="page welcome">
    <h1>Learn ${esc(b.title)}, one topic at a time</h1>
    <p class="lede">A course built from the book by ${esc(b.authors.join(" and "))}. The lessons stand on their own, so you
    don't need the book open. Everything is free, there's no account, and your progress stays in this browser.</p>

    <section class="loop" aria-label="How a topic works">
      <h2>How each topic works</h2>
      <ol>
        <li><b>Guess first.</b> A question before you've learned anything. Getting it wrong is the point: it makes the lesson stick.</li>
        <li><b>Learn.</b> Short readings, worked examples, and figures you can drag.</li>
        <li><b>Practise.</b> Questions with hints and explanations, proofs to write, and code you run right here in your browser.</li>
        <li><b>Exit quiz.</b> No hints, no notes. Passing it opens the next topics.</li>
      </ol>
      <p>After that, <b>Review</b> brings each idea back as a short card just before you'd forget it. A few minutes a day keeps
      everything you've learned.</p>
    </section>

    <section class="sheet goal-panel" id="goal"></section>

    <section class="welcome-more">
      <p><b>Already studying on another device?</b> <a href="/plan#sync" data-link>Enter your sync key</a> to bring your progress here.</p>
      <p><b>Stuck?</b> The tutor panel writes a question for you to paste into Claude, with the lesson and your attempt included,
      so it coaches you rather than giving answers away.</p>
    </section>

    <div class="row">
      ${next ? `<a class="btn" href="/lesson/${b.slug}/${next}" data-link>Start the first lesson</a>` : ""}
      <a class="btn secondary" href="/roadmap/${b.slug}" data-link>See the roadmap</a>
      <a class="btn quiet" href="/" data-link>Go to Today</a>
    </div>
  </div>`;
  renderGoalPanel(main.querySelector("#goal"));
}

// ------------------------------------------------------------------ Today
// a title inside a sentence: lower-case only its first letter, so names and acronyms (Gaussian, ML) survive
const inSentence = (t) => (/^[A-Z][a-z]/.test(t) ? t[0].toLowerCase() + t.slice(1) : t);
async function viewToday() {
  const [stats, graph] = await Promise.all([api("/api/stats"), api(`/api/books/${BOOK}/graph`)]);
  renderSyllabus(BOOK);
  const topics = graph.topics;
  const next = topics.find((t) => t.id === stats.next_topic[BOOK]);
  const counted = topics.filter((t) => !optionalTopic(t) || t.status === "mastered");
  const mastered = counted.filter((t) => t.status === "mastered").length;
  const started = topics.filter((t) => ["learning", "practising", "mastered"].includes(t.status)).length;
  // checkpoints are offered here when they're open, like reviews; or announced while you wait for them
  const checkpoints = topics.filter((t) => t.study?.kind === "checkpoint" && !optionalTopic(t) && t.status !== "mastered");
  const ready = checkpoints.filter((t) => t.status !== "locked" && t.study.checkpoint.retake_open);
  const waiting = checkpoints.filter((t) => checkpointWait(t));
  const headline = stats.due_now
    ? `${plural(stats.due_now, "card")} to review${next ? `, then ${esc(inSentence(next.title))}` : ""}.`
    : next ? `Next up: ${esc(inSentence(next.title))}.` : "Nothing due. Lessons for the next topics are coming.";
  const maxDay = Math.max(1, ...stats.reviews_per_day.map((d) => d.count));
  const cal = stats.calibration.map((c) => `<tr><td>${{ low: "Guessing", medium: "Fairly sure", high: "Certain" }[c.confidence]}</td>
      <td style="width:50%"><div class="bar"><i style="width:${c.accuracy === null ? 0 : Math.round(c.accuracy * 100)}%"></i></div></td>
      <td>${c.accuracy === null ? "–" : Math.round(c.accuracy * 100) + "%"}</td><td class="meta">${c.total}</td></tr>`).join("");

  main.innerHTML = `<div class="page">
    <div class="today-head">
      <svg class="contours" viewBox="0 0 520 300" aria-hidden="true">
        ${[230, 175, 120, 68].map((rx, k) => `<ellipse cx="300" cy="150" rx="${rx}" ry="${rx * 0.55}" transform="rotate(-12 300 150)"/>`).join("")}
      </svg>
      <div><p class="meta">${esc(graph.book.title)}</p><h1>${headline}</h1></div>
      <div class="facts">
        <div><strong>${stats.streak}</strong><span>day streak</span></div>
        <div><strong>${stats.due_today}</strong><span>due today</span></div>
        <div><strong>${mastered}/${counted.length}</strong><span>topics mastered</span></div>
      </div>
      <p class="meta sync-line">${SYNC?.key ? esc(syncStatusText(SYNC.status))
        : `Studying on more than one device? <a href="/plan#sync" data-link>Turn on sync</a> to share your progress.`}</p>
    </div>
    ${ready.map((t) => `<section class="sheet next checkpoint-card" data-checkpoint="${t.id}">
      <div><h2>${esc(t.title)} is ready</h2>
        <p>${t.study.checkpoint.attempts ? "A fresh set of problems with new numbers." : "Mixed problems from the whole chapter, by hand, without notes."}
          About ${t.minutes} minutes. Take it ${stats.due_now ? "after your reviews" : "now"}, while it's due.</p></div>
      <div class="row"><a class="btn ${stats.due_now ? "secondary" : ""}" href="/lesson/${BOOK}/${t.id}" data-link>Start the checkpoint</a></div>
    </section>`).join("")}
    ${waiting.map((t) => `<p class="meta checkpoint-wait" data-checkpoint-wait="${t.id}"><b>${esc(t.title)}:</b> ${esc(checkpointWait(t))}</p>`).join("")}
    <section class="sheet next">
      <div>
        ${stats.due_now
          ? `<h2>Start with your reviews</h2><p>Spaced retrieval first, while your attention is fresh. It takes about ${Math.max(2, Math.round(stats.due_now * 0.5))} minutes.</p>`
          : next ? `<h2>${esc(next.title)}</h2><p>${md(next.summary, { inline: true })}</p>
             <p class="meta">§${next.sections.join(", §")} · book pp. ${next.pages?.join("–")} · about ${next.minutes} min</p>`
          : `<h2>All caught up</h2><p>Come back when cards are due. Spacing is the point.</p>`}
      </div>
      <div class="row">
        ${stats.due_now ? `<a class="btn" href="/review" data-link>Review ${plural(stats.due_now, "card")}</a>` : ""}
        ${next ? `<a class="btn ${stats.due_now ? "secondary" : ""}" href="/lesson/${BOOK}/${next.id}" data-link>${next.status === "learning" ? "Continue" : "Start"} ${next.study?.kind === "lab" ? "the lab" : "lesson"}</a>` : ""}
      </div>
    </section>
    <div class="two">
      <section class="sheet">
        <h3>Last 28 days</h3>
        <div class="heat" role="img" aria-label="Reviews per day for the last 28 days">
          ${stats.reviews_per_day.map((d) => `<i title="${d.date}: ${d.count}" data-l="${d.count ? Math.min(3, Math.ceil((d.count / maxDay) * 3)) : 0}"></i>`).join("")}
        </div>
        <p class="meta" style="margin-top:.75rem">${started ? `${started} of ${topics.length} topics started.` : "Your first lesson starts the map."}
        <a href="/roadmap/${BOOK}" data-link>Open the roadmap</a></p>
      </section>
      <section class="sheet">
        <h3>How sure vs. how right</h3>
        ${stats.calibration.some((c) => c.total) ? `<table class="cal"><tbody>${cal}</tbody></table>
          <p class="meta" style="margin-top:.6rem">Well calibrated means "Certain" is right nearly always and "Guessing" much less often.</p>`
          : `<p class="meta">Every answer asks how sure you are. After a few questions this shows whether your confidence matches your accuracy.</p>`}
      </section>
    </div>
  </div>`;
}

// ------------------------------------------------------------------ Map
function wrapTitle(t, max = 20) {
  const words = t.split(" "), lines = [""];
  for (const w of words) {
    if ((lines.at(-1) + " " + w).trim().length > max && lines.at(-1)) lines.push(w);
    else lines[lines.length - 1] = (lines.at(-1) + " " + w).trim();
  }
  return lines.slice(0, 3);
}

// small label above a map node: days passed (master) or the chosen depth when it isn't master
function badgeOf(t) {
  if (t.study.kind) return t.status === "mastered" ? "Done" : optionalTopic(t) ? `${KIND_NAME[t.study.kind]} · optional` : KIND_NAME[t.study.kind];
  if (t.study.level === "master") return t.status === "practising" || t.status === "mastered" ? `${t.pass_days}/${t.passes_needed} days` : "";
  return t.status === "mastered" ? LEVEL_DONE[t.study.level] : LEVEL_NAME[t.study.level];
}

async function viewMap(book) {
  const g = await api(`/api/books/${encodeURIComponent(book)}/graph`);
  const byId = Object.fromEntries(g.topics.map((t) => [t.id, t]));
  // Layout: chapters stacked top to bottom, each with a heading band; inside a chapter, one row per
  // prerequisite depth counted within that chapter. Later chapters sit lower, so the map grows downward.
  const chapters = [...new Set(g.topics.map((t) => t.chapter))].sort((x, y) => x - y);
  const localDepth = {};
  const depthOf = (t) => {
    if (!(t.id in localDepth)) {
      const inner = t.requires.map((r) => byId[r]).filter((r) => r && r.chapter === t.chapter);
      localDepth[t.id] = inner.length ? 1 + Math.max(...inner.map(depthOf)) : 0;
    }
    return localDepth[t.id];
  };
  const nodeW = 164, nodeH = 60, gapX = 14, rowH = 104, pad = 0, band = 56;
  const rows = [];   // [{ chapter, topics }]
  for (const c of chapters) {
    const inCh = g.topics.filter((t) => t.chapter === c);
    const max = Math.max(...inCh.map(depthOf));
    for (let d = 0; d <= max; d++) rows.push({ chapter: c, first: d === 0, topics: inCh.filter((t) => depthOf(t) === d) });
  }
  const maxCols = Math.max(...rows.map((r) => r.topics.length));
  const W = Math.max(pad * 2 + maxCols * nodeW + (maxCols - 1) * gapX, 460);
  const pos = {}, bands = [];
  let y = 0;
  for (const r of rows) {
    if (r.first) { bands.push({ chapter: r.chapter, y }); y += band; }
    const rowW = r.topics.length * nodeW + (r.topics.length - 1) * gapX;
    r.topics.forEach((t, i) => { pos[t.id] = { x: (W - rowW) / 2 + i * (nodeW + gapX), y }; });
    y += rowH;
  }
  const H = y;
  // transitive reduction: skip r -> t when r is already reachable through another prerequisite of t
  const req = Object.fromEntries(g.topics.map((t) => [t.id, t.requires]));
  const anc = (id, seen = new Set()) => { for (const r of req[id]) if (!seen.has(r)) { seen.add(r); anc(r, seen); } return seen; };
  const direct = (t) => t.requires.filter((r) => !t.requires.some((o) => o !== r && anc(o).has(r)));
  const edges = g.topics.flatMap((t) => direct(t).filter((r) => pos[r]).map((r) => {
    const a = pos[r], b2 = pos[t.id];
    const x1 = a.x + nodeW / 2, y1 = a.y + nodeH, x2 = b2.x + nodeW / 2, y2 = b2.y - 6, my = (y1 + y2) / 2;
    return `<path class="map-edge" d="M${x1},${y1} C${x1},${my} ${x2},${my} ${x2},${y2}" marker-end="url(#arrow)"/>`;
  })).join("");
  const shape = (i) => { const j = (i * 7) % 5; return `${6 + j},${nodeH} 0,${8 + j} ${nodeW - 10 - j},0 ${nodeW},${nodeH - 10 + j}`; };
  const nodes = g.topics.map((t, i) => {
    const { x, y: ny } = pos[t.id];
    const lines = wrapTitle(t.title, 21);
    const label = `${t.title}: ${t.status}${t.has_lesson ? "" : ", no lesson yet"}`;
    const badge = badgeOf(t);
    return `<g class="map-node" data-status="${t.status}" data-id="${t.id}"${t.study.kind ? ` data-kind="${t.study.kind}"` : ""} transform="translate(${x},${ny})" tabindex="0" role="button" aria-label="${esc(label)}">
      <polygon class="shape" points="${shape(i)}"/>
      ${lines.map((l, k) => `<text x="${nodeW / 2}" y="${nodeH / 2 + (k - (lines.length - 1) / 2) * 15 + 4}" text-anchor="middle" font-size="13">${esc(l)}</text>`).join("")}
      <text class="map-badge" x="${nodeW - 4}" y="-6" text-anchor="end">${badge}</text>
    </g>`;
  }).join("");
  const bandSvg = bands.map((bd) => {
    const title = g.book.chapters.find((c) => c.number === bd.chapter)?.title || "";
    const n = g.topics.filter((t) => t.chapter === bd.chapter && (!optionalTopic(t) || t.status === "mastered"));
    const passed = n.filter((t) => t.status === "practising" || t.status === "mastered").length;
    return `<g class="map-band"><line x1="0" x2="${W}" y1="${bd.y + 34}" y2="${bd.y + 34}"/>
      <text x="0" y="${bd.y + 22}" class="map-chapter">Chapter ${bd.chapter} · ${esc(title)}</text>
      <text x="${W}" y="${bd.y + 22}" text-anchor="end" class="map-chapter-count">${passed}/${n.length} passed</text></g>`;
  }).join("");

  main.innerHTML = `<div class="page map-page">
    <h1>${esc(g.book.title)}</h1>
    <p class="meta">Read top to bottom: arrows go from a topic to the topics it opens. A topic opens once the topics before it are
    done: an unaided exit-quiz pass, or read through at Aware depth. Click a topic to see its recommended depth and why, or to change it.</p>
    <div class="map-layout">
      <div class="map-wrap"><svg viewBox="0 -4 ${W} ${H + 8}" role="group" aria-label="Roadmap" style="max-width:${W}px">
        <defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#9aa6b4"/></marker></defs>
        ${bandSvg}${edges}${nodes}</svg></div>
      <aside class="sheet map-detail" id="detail" aria-live="polite"></aside>
    </div>
    <div class="legend"><span class="l-locked">Locked</span><span>Open</span><span class="l-learning">In progress</span>
      <span class="l-practising">Passed once</span><span class="l-mastered">Done at its depth</span></div>
  </div>`;

  const detail = main.querySelector("#detail");
  const show = (id, { scroll = false } = {}) => {
    const t = byId[id];
    main.querySelectorAll(".map-node").forEach((n) => n.classList.toggle("selected", n.dataset.id === id));
    const reqT = t.requires.map((r) => byId[r]);
    const opens = g.topics.filter((x) => x.requires.includes(id));
    const link = pdfLink(book, t.pages, g.book.pdf_page_offset);
    let action;
    if (!t.has_lesson) action = `<p class="meta">This lesson isn't written yet.</p>`;
    else if (t.status === "locked") action = checkpointWait(t) ? `<p class="meta">${esc(checkpointWait(t))}</p>`
      : `<p class="meta">Opens after you pass: ${reqT.filter((r) => !["practising", "mastered"].includes(r.status)).map((r) => esc(r.title)).join(", ")}.</p>`;
    else {
      const noun = t.study.kind === "lab" ? "lab" : t.study.kind === "checkpoint" ? "checkpoint" : "lesson";
      action = (checkpointWait(t) ? `<p class="meta">${esc(checkpointWait(t))}</p>` : "")
        + `<a class="btn" href="/lesson/${book}/${t.id}" data-link>${{ available: `Start ${noun}`, learning: `Continue ${noun}` }[t.status] || `Review ${noun}`}</a>`;
    }
    const statusText = { locked: "Locked", available: "Open", learning: `In progress: step ${t.step + 1} of ${t.steps}`,
      practising: t.pass_days ? `Passed once (${t.pass_days}/${t.passes_needed} days)` : "Exit quiz not passed yet",
      mastered: t.study.kind ? "Done" : LEVEL_DONE[t.study.level] }[t.status];
    detail.innerHTML = `<p class="meta">Chapter ${t.chapter} · §${t.sections.join(", §")}${t.pages ? ` · pp. ${t.pages.join("–")}` : ""}</p>
      <h2>${esc(t.title)}</h2>
      <p class="map-status" data-status="${t.status}">${statusText}${optionalTopic(t) ? ` · optional at ${LEVEL_NAME[t.study.level]} depth` : ""}</p>
      <div data-map-depth></div>
      <p>${md(t.summary, { inline: true })}</p>
      ${t.minutes ? `<p class="meta">About ${t.minutes} minutes</p>` : ""}
      ${action}
      ${reqT.length ? `<h3>Builds on</h3><ul class="map-rel">${reqT.map((r) => `<li><button type="button" data-goto-topic="${r.id}">${esc(r.title)}</button></li>`).join("")}</ul>` : ""}
      ${opens.length ? `<h3>Opens</h3><ul class="map-rel">${opens.map((r) => `<li><button type="button" data-goto-topic="${r.id}">${esc(r.title)}</button></li>`).join("")}</ul>` : ""}
      ${link ? `<p class="meta"><a href="${link}" target="_blank" rel="noopener">Open these pages in the PDF</a></p>` : ""}`;
    depthPicker(detail.querySelector("[data-map-depth]"), book, id, t.study, async () => {
      const fresh = await api(`/api/books/${encodeURIComponent(book)}/graph`);
      fresh.topics.forEach((x) => Object.assign(byId[x.id], x));
      main.querySelectorAll(".map-node").forEach((n) => { n.dataset.status = byId[n.dataset.id].status; });
      main.querySelectorAll(".map-node").forEach((n) => { const b = n.querySelector(".map-badge"); if (b) b.textContent = badgeOf(byId[n.dataset.id]); });
      show(id);
    });
    detail.querySelectorAll("[data-goto-topic]").forEach((bt) => bt.addEventListener("click", () => {
      show(bt.dataset.gotoTopic);
      main.querySelector(`.map-node[data-id="${bt.dataset.gotoTopic}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }));
    if (scroll && window.matchMedia("(max-width: 1100px)").matches) detail.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  main.querySelectorAll(".map-node").forEach((n) => {
    n.addEventListener("click", () => show(n.dataset.id, { scroll: true }));
    n.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(n.dataset.id, { scroll: true }); } });
  });
  // open on the topic to study next (or the first topic)
  const next = (await api("/api/stats")).next_topic[book];
  show(next || g.topics[0].id);
}

// ------------------------------------------------------------------ Study depth (master / working / aware)
const LEVELS = [
  ["master", "Master", "every step; pass the exit quiz on 2 different days; all review cards"],
  ["working", "Working", "core steps; pass the exit quiz once; recall cards only"],
  ["aware", "Aware", "guess, readings and figures; mark as read; no cards"],
];
const LEVEL_NAME = Object.fromEntries(LEVELS.map(([k, n]) => [k, n]));
const LEVEL_DONE = { master: "Mastered", working: "Done (Working)", aware: "Read (Aware)" };
// labs and checkpoints: what each depth asks of them (they never block other topics; one pass completes them)
const KIND_NAME = { lab: "Lab", checkpoint: "Checkpoint" };
const KIND_LEVELS = {
  lab: { master: "part of Master: one pass of the debrief completes it", working: "suggested, not required at Working", aware: "optional at Aware" },
  checkpoint: { master: "required: one pass completes it", working: "required: one pass completes it", aware: "optional at Aware" },
};
const optionalTopic = (t) => t.study?.required === false;
// "Sat 6 Dec" from "YYYY-MM-DD" (a calendar date, so format it in UTC to avoid shifting the day)
const niceDate = (d) => new Date(d + "T00:00:00Z").toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", timeZone: "UTC" });
// one line on a checkpoint's timing, or "" when there's nothing to wait for
function checkpointWait(t) {
  const c = t.study?.checkpoint;
  if (!c) return "";
  if (t.status === "locked" && c.opens_on && !c.open) return `Opens on ${niceDate(c.opens_on)}, a few days after you finished the chapter: the gap is what makes it work.`;
  if (!c.retake_open) return `Not passed yet. A fresh set of problems opens on ${niceDate(c.retake_on)}; until then, do your review cards.`;
  return "";
}
let GOALS = null;
const goalsInfo = async () => (GOALS ||= await api("/api/goals"));

/** The depth picker shown in a lesson and on the map. onChange runs after the choice is saved. */
async function depthPicker(host, book, topicId, study, onChange) {
  const g = await goalsInfo();
  const field = g.fields.find((f) => f.id === study.recommended?.field);
  const rec = study.recommended;
  host.innerHTML = `<div class="depth">
      <div class="depth-row"><span class="depth-label">Depth</span>
        <div class="seg" role="radiogroup" aria-label="Study depth for this topic">${LEVELS.map(([k, n, d]) =>
          `<button type="button" role="radio" aria-checked="${study.level === k}" data-level="${k}" title="${esc(d)}">${n}</button>`).join("")}</div></div>
      <p class="depth-why">${rec
        ? `Recommended for <b>${esc(field?.title || rec.field)}</b>: <b>${LEVEL_NAME[rec.level]}</b>. ${esc(rec.why)}`
          + (study.source === "you" && study.level !== rec.level ? ` <button type="button" class="linklike" data-follow>Use the recommendation</button>` : "")
        : study.kind
        ? `${LEVEL_NAME[study.level]}: ${esc(KIND_LEVELS[study.kind][study.level])}. `
          + (study.source === "chapter" ? "It follows your depth for this chapter's lessons unless you choose here." : "")
          + (study.source === "you" ? ` <button type="button" class="linklike" data-follow>Follow the chapter again</button>` : "")
        : `${LEVEL_NAME[study.level]}: ${esc(LEVELS.find(([k]) => k === study.level)[2])}. `
          + (g.profile.field && g.profile.field !== "general" ? "" : `<a href="/plan#goal" data-link>Set your goal</a> to get a recommendation for each topic.`)}</p>
    </div>`;
  const save = async (level) => {
    try { await api(`/api/books/${book}/topics/${topicId}/level`, { method: "PUT", body: { level } }); onChange(); }
    catch (e) { toast(e.message); }
  };
  host.querySelectorAll("[data-level]").forEach((b) => b.addEventListener("click", () => b.dataset.level !== study.level && save(b.dataset.level)));
  host.querySelector("[data-follow]")?.addEventListener("click", () => save(null));
}

// ------------------------------------------------------------------ Lesson
const RAMP = ["var(--e1)", "var(--e2)", "var(--e3)", "var(--e4)", "var(--e5)"];
function stepBar(idx, n, done, optional = () => false) {
  // one segment per step; finished steps climb the elevation ramp, the current one is outlined, optional ones are faint
  return `<div class="stepbar" role="img" aria-label="Step ${idx + 1} of ${n}">${Array.from({ length: n }, (_, i) =>
    done(i) ? `<i style="background:${RAMP[Math.min(4, Math.floor((i / n) * 5))]}"></i>`
      : `<i class="${[i === idx ? "cur" : "", optional(i) ? "opt" : ""].join(" ").trim()}"></i>`).join("")}</div>`;
}

// Typeset: the steps as a numbered ribbon. Reached steps are buttons; done ones are filled.
function stepRibbon(idx, steps, done, optional, reachable) {
  return `<ol class="ribbon" aria-label="Steps in this lesson">${steps.map((st, i) => {
    const cls = [i === idx ? "cur" : "", done(i) ? "done" : "", optional(i) ? "opt" : ""].join(" ").trim();
    const label = `Step ${i + 1}: ${st.title || STEP_LABEL[st.type]}${done(i) ? ", done" : ""}`;
    return `<li>${reachable(i) && i !== idx
      ? `<button type="button" class="${cls}" data-goto-step="${i}" aria-label="${esc(label)}">${i + 1}</button>`
      : `<span class="${cls}" ${i === idx ? 'aria-current="step"' : ""} aria-label="${esc(label)}">${i + 1}</span>`}</li>`;
  }).join("")}</ol>`;
}

const STEP_LABEL = { prequestion: "Guess first", read: "Read", worked_example: "Worked example", faded_example: "Fill the gaps",
  widget: "Explore", question: "Question", code: "Code", exit_quiz: "Exit quiz" };

function stepQuestionIds(s) {
  const ids = [];
  if (s.question) ids.push(s.question.id);
  (s.lines || []).forEach((l) => l.question && ids.push(l.question.id));
  (s.questions || []).forEach((q) => ids.push(q.id));
  return ids;
}

async function viewLesson(book, topic) {
  const data = await api(`/api/books/${encodeURIComponent(book)}/lessons/${encodeURIComponent(topic)}`);
  const L = data.lesson, steps = L.steps;
  let idx = Math.min(data.progress.step_index, steps.length - 1);
  let furthest = idx;
  const context = { book, topic };
  setContext(context);

  const study = data.study;
  const optional = (i) => !!study.steps[i]?.optional;
  const stepDone = (i) => {
    const s = steps[i];
    if (s.type === "exit_quiz") return data.progress.completed;
    const ids = stepQuestionIds(s);
    return ids.length ? ids.every((id) => data.attempts[id]) : i < furthest;
  };

  const reset = async () => {
    if (!confirm("Start this topic over?\n\nThis erases your answers, hints, exit-quiz results and review cards for this topic. "
      + "Your code in workspace/ is kept, and a backup of your progress is saved first.")) return;
    try {
      const r = await api(`/api/books/${book}/lessons/${topic}/reset`, { method: "POST" });
      toast(`Topic reset. Backup saved to ${r.backup}`);
      route();
    } catch (e) { toast(e.message); }
  };

  const render = () => {
    const s = steps[idx];
    furthest = Math.max(furthest, idx);
    setContextProvider(null);   // only the code step adds live code/output
    setContext({ ...context, step_id: s.id, question_id: null });
    const doneCount = steps.filter((_, i) => stepDone(i)).length;
    const typeset = theme() === "typeset";
    const link = pdfLink(book, s.pages || data.topic.pages, data.pdf_page_offset);
    const pages = s.pages || data.topic.pages;
    const layout = typeset ? (s.type === "widget" ? " spread" : s.type === "code" ? " wide" : "") : "";
    main.innerHTML = `<div class="page lesson-page${layout}">
      <div class="lesson-top">
        <div>
          <p class="meta crumbs"><button type="button" class="outline-btn" data-outline-toggle>${typeset ? "Contents" : "Outline"}</button>
            <a href="/roadmap/${book}" data-link>Roadmap</a> / §${data.topic.sections.join(", §")}</p>
          <h1>${esc(L.title)}</h1>
          ${typeset ? stepRibbon(idx, steps, stepDone, optional, (i) => i <= furthest) : stepBar(idx, steps.length, stepDone, optional)}
          ${typeset ? "" : `<div data-depth></div>`}
        </div>
      </div>

      <p class="step-kicker">Step ${idx + 1} of ${steps.length} · ${STEP_LABEL[s.type]}${optional(idx)
        ? ` · <span class="opt-tag">Optional at ${LEVEL_NAME[study.level]} depth</span>` : ""}</p>
      ${study.level === "aware" && s.type === "exit_quiz" ? `<div class="sheet aware-done" data-aware></div>` : ""}
      <article class="sheet" id="step"></article>
      <div class="nudge" data-nudge hidden role="alert">
        <p><b>You haven't tried this yet.</b> Trying first, even a guess, helps you remember it, and a wrong answer costs nothing here.</p>
        <div class="row"><button class="btn" type="button" data-try>Try it</button><button class="btn quiet" type="button" data-skip>Skip anyway</button></div>
      </div>
      <nav class="step-nav" aria-label="Lesson steps">
        <button class="btn secondary" data-prev ${idx === 0 ? "disabled" : ""}>Back</button>
        <span class="meta">${doneCount} of ${steps.length} steps done</span>
        ${idx < steps.length - 1 ? `<button class="btn" data-next>Next</button>` : `<span></span>`}
      </nav>
      <aside class="margin" aria-label="Side notes">
        ${(s.notes || []).map((n) => `<div class="side-note">${md(n)}</div>`).join("")}
        ${typeset && pages ? `<p class="side-note side-ref">Book §${esc(data.topic.sections.join(", §"))}, pp. ${pages.join("–")}${link ? `. <a href="${link}" target="_blank" rel="noopener">Open in the PDF</a>` : ""}</p>` : ""}
        ${typeset ? `<div data-depth></div>` : ""}
      </aside></div>`;
    depthPicker(main.querySelector("[data-depth]"), book, topic, study, () => route());
    main.querySelectorAll("[data-goto-step]").forEach((b) => b.addEventListener("click", () => { idx = +b.dataset.gotoStep; render(); window.scrollTo(0, 0); }));
    const aw = main.querySelector("[data-aware]");
    if (aw) {
      aw.innerHTML = study.skimmed || data.status === "mastered"
        ? `<p><b>Marked as read.</b> At Aware depth that's all this topic needs. The exit quiz below is optional; passing it also counts.</p>`
        : `<p>At <b>Aware</b> depth the exit quiz is optional. If you've read the lesson and tried the guess, mark the topic as read:
           the topics that build on it will open.</p><div class="row"><button class="btn" type="button" data-skim>Mark this topic as read</button></div>`;
      aw.querySelector("[data-skim]")?.addEventListener("click", async () => {
        try { await api(`/api/books/${book}/lessons/${topic}/skim`, { method: "POST" }); toast("Marked as read."); route(); }
        catch (e) { toast(e.message); }
      });
    }
    const host = main.querySelector("#step");
    const record = (q, res) => { data.attempts[q.id] = { ...res }; outline(); };
    renderStep(host, s, { book, data, context: { ...context, step_id: s.id }, record });
    main.querySelector("[data-prev]")?.addEventListener("click", () => { idx--; render(); window.scrollTo(0, 0); });
    const nudge = main.querySelector("[data-nudge]");
    const untried = () => study.steps[idx]?.nudge && stepQuestionIds(s).some((id) => !data.attempts[id]);
    const advance = async () => {
      idx++;
      try { await api(`/api/books/${book}/lessons/${topic}/progress`, { method: "POST", body: { step_index: idx } }); }
      catch (e) { toast(e.message); }
      render();
      window.scrollTo(0, 0);
    };
    main.querySelector("[data-next]")?.addEventListener("click", () => {
      if (untried() && nudge.hidden) { nudge.hidden = false; nudge.querySelector("[data-try]").focus(); return; }
      advance();
    });
    nudge.querySelector("[data-skip]").addEventListener("click", advance);
    nudge.querySelector("[data-try]").addEventListener("click", () => {
      nudge.hidden = true;
      (host.querySelector("input, textarea, select") || host).scrollIntoView({ block: "center" });
      host.querySelector("input, textarea, select")?.focus({ preventScroll: true });
    });
    outline();
  };
  const outline = () => renderSyllabus(book, {
    current: topic,
    steps: {
      index: idx,
      items: steps.map((st, i) => ({ label: st.title || STEP_LABEL[st.type], done: stepDone(i), reachable: i <= furthest, optional: optional(i) })),
      onGoto: (i) => { idx = i; render(); window.scrollTo(0, 0); },
      onReset: reset,
    },
  });
  render();
}

function renderStep(host, s, { book, data, context, record }) {
  const offset = data.pdf_page_offset;
  const title = s.title ? `<p class="step-title">${esc(s.title)}</p>` : "";
  const prev = (q) => data.attempts[q.id];
  const ask = (h, q, extra = {}) => renderQuestion(h, q, {
    book, previous: prev(q), context, ...extra,
    onChecked: (res) => { record?.(q, res); extra.onChecked?.(res); },
  });
  switch (s.type) {
    case "prequestion": {
      host.innerHTML = `${title}<h2>Make a guess</h2><p class="meta">You aren't expected to know this yet. Guessing first makes the explanation stick (pretesting effect).</p>`;
      ask(host, s.question);
      break;
    }
    case "read": {
      const link = pdfLink(book, s.pages, offset);
      host.innerHTML = `<h2>${esc(s.title)}</h2><div class="prose">${md(s.body)}</div>
        ${s.pages ? `<p class="pages">Book pp. ${s.pages.join("–")}${link ? `: <a href="${link}" target="_blank" rel="noopener">read it in the PDF</a>` : ""}</p>` : ""}`;
      break;
    }
    case "worked_example": {
      host.innerHTML = `<h2>${esc(s.title)}</h2><div class="prose">${md(s.problem)}</div><ol class="proof"></ol>
        <div class="row"><button class="btn secondary" data-more>Show next line</button></div>
        <p class="meta">Before each new line, predict it. Answer the "why" prompts in your head (or out loud).</p>`;
      const ol = host.querySelector(".proof"), more = host.querySelector("[data-more]");
      let shown = 0;
      const step = () => {
        const line = s.lines[shown++];
        ol.appendChild(node(`<li>${md(line.text, { inline: true })}${line.why ? `<span class="why">Why? ${md(line.why, { inline: true })}</span>` : ""}</li>`));
        if (shown >= s.lines.length) { more.remove(); }
      };
      more.addEventListener("click", step);
      step();
      break;
    }
    case "faded_example": {
      host.innerHTML = `<h2>${esc(s.title)}</h2><div class="prose">${md(s.problem)}</div><ol class="proof"></ol>`;
      const ol = host.querySelector(".proof");
      let i = 0;
      const next = () => {
        while (i < s.lines.length) {
          const line = s.lines[i++];
          if (!line.question) {
            ol.appendChild(node(`<li>${md(line.text, { inline: true })}${line.why ? `<span class="why">Why? ${md(line.why, { inline: true })}</span>` : ""}</li>`));
            continue;
          }
          const li = node(`<li class="blank"><p class="meta">Fill in this step: what comes next, and why?</p></li>`);
          ol.appendChild(li);
          const qhost = node(`<div></div>`); li.appendChild(qhost);
          const reveal = () => {
            li.appendChild(node(`<div class="reveal-line">${md(line.text, { inline: true })}</div>`));
            next();
          };
          ask(qhost, line.question, {
            onChecked: () => { if (!li.dataset.revealed) { li.dataset.revealed = "1"; reveal(); } },
          });
          if (prev(line.question)) { li.dataset.revealed = "1"; reveal(); }
          return;
        }
      };
      next();
      break;
    }
    case "widget": {
      host.innerHTML = `<div class="w-text"><h2>${esc(s.title)}</h2><div class="task">${md(s.task)}</div></div><div class="w-figure" data-w></div>`;
      mountWidget(host.querySelector("[data-w]"), s.widget, s.params);
      if (s.question) {
        const text = host.querySelector(".w-text");
        text.appendChild(node(`<h3 style="margin-top:1.5rem">Check yourself</h3>`));
        ask(text, s.question);
      }
      break;
    }
    case "question": {
      host.innerHTML = `${s.title ? `<h2>${esc(s.title)}</h2>` : ""}`;
      ask(host, s.question);
      break;
    }
    case "code": return renderExercise(host, s, book);
    case "exit_quiz": return renderExit(host, s, { book, data, context, record });
    default: host.textContent = `Unknown step type ${s.type}`;
  }
}

async function renderExercise(host, s, book) {
  const ex = await api(`/api/books/${book}/exercises/${s.exercise}`);
  const local = isLocal();
  const base = `/api/local/books/${book}/exercises/${ex.id}`;
  let code = ex.code, solutionPath = null;
  if (local) {
    try { const c = await api(`${base}/code`); code = c.code; solutionPath = c.solution_path; } catch { /* fall back to the browser copy */ }
  }
  const playKey = `textbook-study-play:${book}/${ex.id}`;
  let play = ex.playground;
  try { play = localStorage.getItem(playKey) ?? ex.playground; } catch { /* storage blocked */ }
  host.innerHTML = `<h2>${esc(s.title || ex.title)}</h2><div class="prose">${md(s.intro)}</div>
    <details><summary>Task and how it's tested</summary><div class="prose">${md(ex.readme)}</div></details>
    <div class="ide">
      <div class="ide-head"><span><b>solution.py</b>${solutionPath ? ` <span class="meta">also at <code>${esc(solutionPath)}</code></span>` : ""}</span>
        <span class="meta" data-saved></span></div>
      <textarea id="code" class="code" spellcheck="false" aria-label="solution.py"></textarea>
      ${ex.playground ? `<div class="ide-head"><span><b>Example</b> <span class="meta">edit freely, then Run</span></span>
        <button class="btn quiet" type="button" data-play-reset>Restore example</button></div>
      <textarea id="play" class="code play" spellcheck="false" aria-label="Example code"></textarea>` : ""}
      <div class="row ide-actions">
        ${ex.playground ? `<button class="btn secondary" data-play>Run <kbd>${/Mac/.test(navigator.platform) ? "⌘" : "Ctrl"}+Enter</kbd></button>` : ""}
        <button class="btn" data-run>Submit: run all tests</button>
        <span class="spacer"></span>
        <a class="btn quiet" href="${esc(ex.download_url)}" download>Download zip</a>
        <button class="btn quiet" data-reset>Reset to starter</button>
      </div>
      <div class="console" data-result aria-live="polite"><p class="meta">${local ? "Submit runs the tests with your local Python." :
        "Run and Submit use Python in your browser. The first time loads Python (about 10 s)."}</p></div>
    </div>`;
  host.querySelector("#code").value = code;
  if (host.querySelector("#play")) host.querySelector("#play").value = play;
  const result = host.querySelector("[data-result]"), saved = host.querySelector("[data-saved]");
  const runBtn = host.querySelector("[data-run]"), playBtn = host.querySelector("[data-play]");

  let saveTimer = null;
  const saveCode = async () => {
    await api(`/api/books/${book}/exercises/${ex.id}`, { method: "PUT", body: { code: editor.value } });  // browser copy (synced)
    if (local) await api(`${base}/code`, { method: "PUT", body: { code: editor.value } });                // workspace file
    saved.textContent = "Saved";
  };
  const autosave = () => { saved.textContent = "Editing…"; clearTimeout(saveTimer); saveTimer = setTimeout(() => saveCode().catch((e) => { saved.textContent = e.message; }), 800); };

  const runExample = async () => {
    if (!playBtn || playBtn.disabled) return;
    playBtn.disabled = true;
    result.innerHTML = `<p class="meta">${pythonLoaded() ? "Running…" : "Loading Python…"}</p>`;
    try {
      const r = await runSnippet(editor.value, playEditor.value, { onStage: (st) => {
        result.innerHTML = `<p class="meta">${st === "loading" ? "Loading Python…" : "Running…"}</p>`; } });
      result.innerHTML = `<div class="console-title ${r.ok ? "ok" : "no"}">${r.timed_out ? "Stopped" : r.ok ? "Example ran" : "Error"}</div>
        <pre class="console-out">${esc(r.output || "(no output: add print(...) to see values)")}</pre>`;
    } catch (err) { result.innerHTML = `<p class="error">${esc(err.message)}</p>`; }
    playBtn.disabled = false;
  };

  const submit = async () => {
    if (runBtn.disabled) return;
    runBtn.disabled = true;
    result.innerHTML = `<p class="meta">${local || pythonLoaded() ? "Running all tests…" : "Loading Python…"}</p>`;
    try {
      clearTimeout(saveTimer); await saveCode();
      const r = local
        ? await api(`${base}/run`, { method: "POST", body: { code: editor.value } })
        : await runInBrowser(book, ex.id, editor.value, {
            onStage: (st) => { result.innerHTML = `<p class="meta">${st === "loading" ? "Loading Python…" : "Running all tests…"}</p>`; } });
      result.innerHTML = `<div class="console-title ${r.all_passed ? "ok" : "no"}">${r.timed_out ? "Timed out" : `${r.passed}/${r.total} tests passed`}</div>
        ${r.all_passed ? "<p>All tests pass. Now explain to yourself why each constraint is there.</p>" : ""}
        <ul class="tests">${r.tests.map((t) => `<li class="${t.passed ? "pass" : "fail"}">${esc(t.name)}${t.message ? `<small>${esc(t.message)}</small>` : ""}</li>`).join("")}</ul>
        <details><summary>Full pytest output</summary><pre>${esc(r.output)}</pre></details>`;
    } catch (err) { result.innerHTML = `<p class="error">${esc(err.message)}</p>`; }
    runBtn.disabled = false;
  };

  const editor = await pythonEditor(host.querySelector("#code"), { onRun: () => (playBtn ? runExample() : submit()), onChange: autosave });
  const playEditor = host.querySelector("#play") ? await pythonEditor(host.querySelector("#play"), {
    minLines: 8, onRun: runExample,
    onChange: () => { try { localStorage.setItem(playKey, playEditor.value); } catch { /* storage blocked */ } },
  }) : null;

  playBtn?.addEventListener("click", runExample);
  runBtn.addEventListener("click", submit);
  setContextProvider(() => ({ code: editor.value, example: playEditor?.value || "",
    output: (result.querySelector(".console-title") ? result.innerText : "") }));
  host.querySelector("[data-play-reset]")?.addEventListener("click", () => {
    playEditor.value = ex.playground;
    try { localStorage.removeItem(playKey); } catch { /* storage blocked */ }
  });
  host.querySelector("[data-reset]").addEventListener("click", () => {
    if (confirm("Replace your code with the starter file? Your current code will be lost unless you copy it.")) { editor.value = ex.starter; autosave(); }
  });
}

function renderExit(host, s, { book, data, context, record }) {
  const level = data.study?.level || "master", kind = data.study?.kind, cp = data.study?.checkpoint;
  const rule = kind ? (data.study.required ? `One pass completes the ${kind}.` : `At ${LEVEL_NAME[level]} depth this ${kind} is optional.`)
    : level === "master" ? "Pass on two different days to master the topic."
    : level === "working" ? "At Working depth, one pass completes the topic." : "At Aware depth this quiz is optional.";
  const waitRetake = cp && !cp.retake_open;
  host.innerHTML = `<h2>${esc(s.title || "Exit quiz")}</h2>
    <p>Answer everything, then submit. <b>No hints, no tutor, no notes:</b> this measures what you can do on your own.
    A pass needs ${Math.round(0.8 * 100)}% or more. ${rule}</p>
    ${waitRetake ? `<div class="feedback no" data-retake-wait><p>These are your last attempt's problems, with their answers. A fresh set with new numbers
      opens on <b>${esc(niceDate(cp.retake_on))}</b>. Until then, work through your review cards.</p></div>` : ""}
    <div data-qs></div>${waitRetake ? "" : `<div class="row"><button class="btn" data-submit>Submit ${kind === "checkpoint" ? "answers" : "exit quiz"}</button></div>`}<div data-out></div>`;
  const qs = host.querySelector("[data-qs]");
  const items = s.questions.map((q, i) => {
    const wrap = node(`<section style="padding-top:1rem;border-top:1px solid var(--rule)"><p class="step-title">Question ${i + 1} of ${s.questions.length}</p></section>`);
    qs.appendChild(wrap);
    return [q, renderQuestion(wrap, q, { book, mode: "exit", context })];
  });
  const btn = host.querySelector("[data-submit]");
  if (!btn) {   // a checkpoint between attempts: show the last results, no submitting
    for (const [q, comp] of items) if (data.attempts[q.id]) comp.showResult(data.attempts[q.id]);
    return;
  }
  btn.addEventListener("click", async () => {
    const answers = {};
    for (const [q, comp] of items) {
      const a = comp.getAnswer();
      const empty = a.response === null || (q.kind === "proof" && !a.response.text?.trim()) || (q.kind === "mcq" && !a.response);
      if (empty || !a.confidence) { toast(`Question ${items.findIndex(([x]) => x === q) + 1}: answer it and pick how sure you are.`); comp.el.scrollIntoView({ block: "center" }); return; }
      answers[q.id] = a;
    }
    btn.disabled = true;
    try {
      const r = await api(`/api/books/${book}/lessons/${context.topic}/exit`, { method: "POST", body: { answers } });
      for (const [q, comp] of items) { comp.showResult(r.results[q.id]); record?.(q, r.results[q.id]); }
      data.progress.completed = true;
      btn.remove();
      const pct = Math.round(r.score * 100);
      const ck = r.checkpoint;
      const msg = ck ? (r.passed ? `Passed (${pct}%). The checkpoint is done.`
          : r.hints_used ? `${pct}%, but hints were used, so it doesn't count as a pass. A fresh set opens on ${niceDate(ck.retake_on)}.`
          : `${pct}%. You need ${Math.round(r.threshold * 100)}% to pass. Read the explanations above; a fresh set with new numbers opens on ${niceDate(ck.retake_on)}.`)
        : kind ? (r.passed ? `Passed (${pct}%). The ${kind} is done.` : `${pct}%. You need ${Math.round(r.threshold * 100)}% to pass. Read the explanations above, then try again.`)
        : r.passed
        ? (r.status === "mastered" ? (level === "master" ? `Mastered. Passed on ${r.pass_days} different days.` : `Passed (${pct}%). This topic is done at ${LEVEL_NAME[level]} depth.`)
          : `Passed (${pct}%). Pass again on another day to master this topic.`)
        : r.hints_used ? `${pct}%, but hints were used, so it doesn't count as a pass. Retake it tomorrow without help.`
        : `${pct}%. You need ${Math.round(r.threshold * 100)}% to pass. Review the explanations above, then retake it on another day.`;
      host.querySelector("[data-out]").innerHTML = `<div class="feedback ${r.passed ? "ok" : "no"}" style="margin-top:1.5rem"><h4>${msg}</h4>
        ${r.cards_introduced ? `<p>${plural(r.cards_introduced, "review card")} from this topic are now in your schedule.</p>` : ""}
        ${ck?.revisit.length ? `<p data-revisit>Cards from the topics behind the problems you missed are due now: ${ck.revisit_titles.map(esc).join(", ")}.</p>` : ""}
        ${r.unlocked.length ? `<p>Now open: ${r.unlocked.map(esc).join(", ")}.</p>` : ""}
        <div class="row"><a class="btn" href="/review" data-link>Go to reviews</a><a class="btn secondary" href="/roadmap/${book}" data-link>Roadmap</a></div></div>`;
      refreshBadge();
    } catch (e) { toast(e.message); btn.disabled = false; }
  });
}

// ------------------------------------------------------------------ Review
async function viewReview() {
  const queue = await api("/api/review/queue");
  if (!queue.length) {
    main.innerHTML = `<div class="page"><div class="sheet empty"><h1>Nothing to review</h1>
      <p>Cards come back just before you'd forget them. Finishing a lesson adds its cards.</p>
      <a class="btn" href="/" data-link>Back to today</a></div></div>`;
    return;
  }
  let i = 0, done = 0;
  const show = () => {
    if (i >= queue.length) {
      main.innerHTML = `<div class="page"><div class="sheet empty"><h1>Done: ${plural(done, "card")} reviewed</h1>
        <p>That's today's spacing. Go to the next lesson, or stop here; both are fine.</p>
        <a class="btn" href="/" data-link>Back to today</a></div></div>`;
      refreshBadge();
      return;
    }
    const c = queue[i];
    setContext({ book: c.book, topic: c.topic, question_id: null });
    const t0 = performance.now();
    main.innerHTML = `<div class="page">
      <p class="meta">Card ${i + 1} of ${queue.length}: ${esc(c.topic_title)}${c.flag === "hypercorrect" ? ". You were certain and wrong on this last time." : ""}</p>
      <article class="sheet">
        <p class="step-title">${{ recall: "State it", why: "Explain why", proof: "Prove it (on paper is fine)" }[c.kind]}</p>
        <div class="card-face prose">${md(c.front)}</div>
        <label class="meta" for="attempt">Answer from memory first, here or on paper</label>
        <textarea id="attempt" rows="4"></textarea>
        <div data-conf></div>
        <div class="row" style="margin-top:.75rem"><button class="btn" data-reveal>Show answer</button></div>
        <div data-back></div>
      </article></div>`;
    const confHost = main.querySelector("[data-conf]");
    const seg = node(`<div class="conf row"><span class="meta">How sure are you?</span><div class="seg">
      <button type="button" data-c="low" aria-pressed="false">Guessing</button><button type="button" data-c="medium" aria-pressed="false">Fairly sure</button><button type="button" data-c="high" aria-pressed="false">Certain</button></div></div>`);
    let conf = null;
    seg.addEventListener("click", (e) => { const b = e.target.closest("[data-c]"); if (!b) return; conf = b.dataset.c;
      seg.querySelectorAll("[data-c]").forEach((x) => x.setAttribute("aria-pressed", String(x === b))); });
    confHost.appendChild(seg);
    main.querySelector("#attempt").focus();
    main.querySelector("[data-reveal]").addEventListener("click", async (e) => {
      if (!conf) { toast("Pick how sure you are first."); return; }
      const dur = (performance.now() - t0) / 1000;
      try {
        const { back } = await api(`/api/review/${encodeURIComponent(c.uid)}/reveal`, { method: "POST" });
        e.target.remove();
        const b = main.querySelector("[data-back]");
        b.innerHTML = `<div class="card-back prose">${md(back)}</div>
          <p class="meta">Compare honestly. How did it go?</p>
          <div class="ratings">
            <button class="btn again" data-r="1">Again<small>missed it</small></button>
            <button class="btn secondary" data-r="2">Hard<small>got it, with effort</small></button>
            <button class="btn secondary" data-r="3">Good<small>got it</small></button>
            <button class="btn secondary" data-r="4">Easy<small>instantly</small></button>
          </div><p class="meta">Keys 1–4 work too.</p>`;
        const rate = async (r) => {
          document.removeEventListener("keydown", keys);
          try {
            await api(`/api/review/${encodeURIComponent(c.uid)}`, { method: "POST", body: { rating: r, confidence: conf, duration_s: dur } });
            done++; i++; show();
          } catch (err) { toast(err.message); }
        };
        const keys = (ev) => { if (["1", "2", "3", "4"].includes(ev.key) && ev.target.tagName !== "TEXTAREA") rate(+ev.key); };
        document.addEventListener("keydown", keys);
        b.querySelectorAll("[data-r]").forEach((x) => x.addEventListener("click", () => rate(+x.dataset.r)));
        b.querySelector("[data-r='3']").focus();
      } catch (err) { toast(err.message); }
    });
  };
  show();
}

// ------------------------------------------------------------------ Plan
const DAYS = [["MO", "Mon"], ["TU", "Tue"], ["WE", "Wed"], ["TH", "Thu"], ["FR", "Fri"], ["SA", "Sat"], ["SU", "Sun"]];

async function viewPlan() {
  let view = await api("/api/plan");
  const browserTz = Intl.DateTimeFormat().resolvedOptions().timeZone;
  const render = () => {
    const p = view.plan, pr = view.projection;
    const tz = p.timezone === "UTC" && browserTz ? browserTz : p.timezone;
    const fmt = new Intl.DateTimeFormat(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: p.timezone });
    main.innerHTML = `<div class="page">
      <h1>Your study plan</h1>
      <section class="sheet goal-panel" id="goal" tabindex="-1"></section>
      <p class="meta">A fixed time is the strongest habit cue. Each session starts with about 15 minutes of reviews, then lessons.</p>
      <form class="sheet" id="plan-form">
        <div class="form-grid">
          <div><span class="meta">Days</span><div class="days">${DAYS.map(([v, l]) => `<label><input type="checkbox" name="days" value="${v}" ${p.days.includes(v) ? "checked" : ""}> ${l}</label>`).join("")}</div></div>
          <div><label for="start">Start time</label><input id="start" name="start" type="time" value="${p.start}" required></div>
          <div><label for="len">Session length (minutes)</label><input id="len" name="session_minutes" type="number" min="20" max="240" step="5" value="${p.session_minutes}"></div>
          <div><label for="tz">Time zone</label><input id="tz" name="timezone" type="text" value="${esc(tz)}" required></div>
          <div><label for="target">Finish by (optional)</label><input id="target" name="target_date" type="date" value="${p.target_date || ""}"></div>
          <div><label for="lim">Max reviews per day</label><input id="lim" name="daily_review_limit" type="number" min="5" max="500" value="${p.daily_review_limit}"></div>
          <div><label for="ret">Target recall</label><select id="ret" name="desired_retention">
            ${[0.85, 0.9, 0.95].map((r) => `<option value="${r}" ${Math.abs(p.desired_retention - r) < 1e-9 ? "selected" : ""}>${Math.round(r * 100)}% (${{ 0.85: "fewer reviews", 0.9: "recommended", 0.95: "more reviews" }[r]})</option>`).join("")}</select></div>
        </div>
        <div class="row" style="margin-top:1.25rem"><button class="btn" type="submit">Save plan</button>
          ${p.timezone === "UTC" && browserTz && browserTz !== "UTC" ? `<span class="meta">Time zone filled in from your browser. Save to keep it.</span>` : ""}</div>
      </form>
      <div class="two">
        <section class="sheet"><h3>Projection</h3>
          ${pr.lessons_remaining ? `<p>${plural(pr.lessons_remaining, "written lesson")} left (about ${Math.round(pr.lesson_minutes_remaining / 60 * 10) / 10} h of lesson time) at ${pr.lesson_minutes_per_week} lesson-minutes a week:
            <b>${pr.projected_finish ? `finished around ${new Date(pr.projected_finish).toLocaleDateString(undefined, { day: "numeric", month: "long" })}` : "add study time to get a projection"}</b>.</p>
            ${pr.on_track === false ? `<p class="error">That's after your target date. You'd need about ${pr.required_minutes_per_week} minutes a week.</p>` : pr.on_track ? `<p>On track for your target date.</p>` : ""}`
          : `<p>Every written lesson is done. New lessons will add to this.</p>`}
          <p class="meta">Next sessions: ${view.next_sessions.map((d) => fmt.format(new Date(d))).join(", ")}</p>
        </section>
        <section class="sheet"><h3>Reminders</h3>
          <p>Add the plan to your calendar as a repeating event with a ${p.alarm_minutes}-minute alert.</p>
          <div class="row"><button class="btn" type="button" data-ics>Download .ics</button>
            <a class="btn secondary" href="${esc(view.google_calendar_link)}" target="_blank" rel="noopener">Add to Google Calendar</a></div>
          <p class="meta" style="margin-top:.75rem">TickTick and Apple Calendar can both import the .ics file.${isLocal() ? " You can also ask Claude Code in the terminal to create the events in your connected TickTick or Google Calendar." : ""}</p>
        </section>
      </div>
      <section class="sheet" style="margin-top:1.25rem" id="sync-panel" tabindex="-1"></section>
      <section class="sheet" style="margin-top:1.25rem">
        <h3>Backup</h3>
        <p>Your progress is saved in this browser${SYNC && SYNC.key ? " and synced with your key" : ""}. Export a file to keep a backup you control.</p>
        <div class="row"><button class="btn secondary" type="button" data-export>Export progress</button>
          <label class="btn quiet" for="import-file">Import progress</label>
          <input id="import-file" type="file" accept="application/json,.json" hidden></div>
      </section>
      <p class="meta" style="margin-top:1.25rem"><a href="/welcome" data-link>How this site works</a></p>
      <section class="sheet danger" style="margin-top:1.25rem">
        <h3>Erase all progress</h3>
        <p>Deletes every answer, review and exit-quiz result for the books on this site, in this browser and on every device synced with your key.
        Your plan and saved code are kept. Export first if you might want it back.</p>
        <form class="row" id="erase-form"><label>Type ERASE to confirm <input type="text" name="confirm" autocomplete="off"></label>
          <button class="btn secondary" type="submit">Erase all progress</button></form>
      </section></div>`;
    main.querySelector("#erase-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const r = await api("/api/reset-all", { method: "POST", body: { confirm: new FormData(e.target).get("confirm") } });
        toast(r.backup ? `All progress erased. Backup: ${r.backup}` : "All progress erased.");
        refreshBadge();
        e.target.reset();
      } catch (err) { toast(err.message); }
    });
    renderGoalPanel(main.querySelector("#goal")).then(() => {
      if (location.hash === "#goal") main.querySelector("#goal")?.scrollIntoView({ block: "start" });
    });
    renderSyncPanel(main.querySelector("#sync-panel")).then(() => {
      if (location.hash === "#sync") main.querySelector("#sync-panel")?.scrollIntoView({ block: "start" });
    });
    main.querySelector("[data-ics]").addEventListener("click", async () => {
      try { downloadText("study-plan.ics", await api("/api/plan.ics"), "text/calendar"); }
      catch (err) { toast(err.message); }
    });
    main.querySelector("[data-export]")?.addEventListener("click", async () => {
      const e = await engine();
      downloadText(`study-progress-${new Date().toISOString().slice(0, 10)}.json`, e.exportProgress(), "application/json");
    });
    main.querySelector("#import-file")?.addEventListener("change", async (ev) => {
      const file = ev.target.files[0];
      if (!file) return;
      if (!confirm("Replace the progress in this browser with the file's progress?")) { ev.target.value = ""; return; }
      try {
        const e = await engine();
        const r = e.importProgress(await file.text());
        toast(`Progress imported: ${r.attempts} answers, ${r.cards} review cards.`);
        render(); refreshBadge();
      } catch (err) { toast(err.message); }
      ev.target.value = "";
    });
    main.querySelector("#plan-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = new FormData(e.target);
      const body = {
        days: f.getAll("days"), start: f.get("start"), session_minutes: +f.get("session_minutes"),
        timezone: f.get("timezone").trim(), target_date: f.get("target_date") || null,
        daily_review_limit: +f.get("daily_review_limit"), desired_retention: +f.get("desired_retention"),
        alarm_minutes: p.alarm_minutes,
      };
      if (!body.days.length) { toast("Pick at least one day."); return; }
      try { view = await api("/api/plan", { method: "PUT", body }); toast("Plan saved"); render(); }
      catch (err) { toast(err.message); }
    });
  };
  render();
}

// ------------------------------------------------------------------ sync across devices
let SYNC = null;
async function renderGoalPanel(el) {
  const g = await goalsInfo();
  el.innerHTML = `<h3>Your goal</h3>
    <p>Every lesson stays complete. Your goal sets a <b>recommended depth</b> for each topic, with the reason: <b>Master</b>
    (every step, exit quiz passed on 2 different days), <b>Working</b> (core steps, one pass) or <b>Aware</b> (guess, readings and
    figures, no quiz needed). You can change any topic's depth on the roadmap or in the lesson.</p>
    <form class="form-grid" id="goal-form">
      <div><label for="goal-field">I'm studying for</label><select id="goal-field" name="field">
        <option value="">Not set (master everything)</option>
        ${g.fields.map((f) => `<option value="${f.id}" ${g.profile.field === f.id ? "selected" : ""}>${esc(f.title)}</option>`).join("")}</select>
        <p class="meta" data-field-blurb></p></div>
      <div><label for="goal-path">My path</label><select id="goal-path" name="path">
        <option value="">Not set (proofs and coding both required)</option>
        ${g.paths.map((f) => `<option value="${f.id}" ${g.profile.path === f.id ? "selected" : ""}>${esc(f.title)}</option>`).join("")}</select>
        <p class="meta" data-path-blurb></p></div>
    </form>`;
  const form = el.querySelector("#goal-form");
  const blurbs = () => {
    el.querySelector("[data-field-blurb]").textContent = g.fields.find((f) => f.id === form.field.value)?.blurb || "";
    el.querySelector("[data-path-blurb]").textContent = g.paths.find((f) => f.id === form.path.value)?.blurb || "";
  };
  blurbs();
  form.addEventListener("change", async () => {
    blurbs();
    try {
      GOALS = await api("/api/profile", { method: "PUT", body: { field: form.field.value || null, path: form.path.value || null } });
      toast("Goal saved. Recommended depths are updated on the roadmap.");
    } catch (e) { toast(e.message); }
  });
}

async function startSync() {
  const base = isLocal() ? (localStatus().sync_url || "") : "";
  SYNC = createSync({ engine: await engine(), base });
  SYNC.onRemoteChange(() => {
    refreshBadge();
    // Re-draw pages that only show progress; never pull a lesson or review out from under you mid-answer.
    if (/^\/($|map\/|roadmap\/|plan$)/.test(location.pathname)) route();
    else toast("Progress from your other device was merged.");
  });
  if (SYNC.key) SYNC.syncNow();
  window.addEventListener("focus", () => SYNC.key && SYNC.syncNow());
  window.addEventListener("online", () => SYNC.key && SYNC.syncNow());
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "hidden") SYNC.flush(); });
}

function syncStatusText(s) {
  if (s.state === "syncing") return "Syncing…";
  if (s.state === "error") return s.message;
  if (s.state === "ok" && s.at) return `Synced ${new Date(s.at).toLocaleString(undefined, { hour: "2-digit", minute: "2-digit", day: "numeric", month: "short" })}.`;
  return "Not synced yet.";
}

async function renderSyncPanel(el) {
  if (!el || !SYNC) return;
  const available = await SYNC.health();
  if (!SYNC.key) {
    el.innerHTML = `<h3>Sync across devices</h3>
      <p>Study on your laptop and your phone with the same progress. No account: this device gets a private <b>sync key</b>.
      Enter the same key on your other devices. Anyone with the key can see and change this progress, so keep it like a password.</p>
      ${available ? `<div class="row"><button class="btn" type="button" data-sync-new>Turn on sync</button></div>
      <form class="row" data-sync-use style="margin-top:.9rem"><label for="sync-key-in">Have a key from another device?</label>
        <input id="sync-key-in" type="text" autocomplete="off" spellcheck="false" placeholder="ABCDE-FGHIJ-…" style="min-width:16rem">
        <button class="btn secondary" type="submit">Use this key</button></form>`
      : `<p class="meta">Sync isn't available on this site right now.</p>`}`;
    el.querySelector("[data-sync-new]")?.addEventListener("click", async () => {
      await SYNC.useKey(makeKey()); renderSyncPanel(el);
    });
    el.querySelector("[data-sync-use]")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      try { await SYNC.useKey(el.querySelector("#sync-key-in").value); toast("Sync is on. Progress merged."); renderSyncPanel(el); }
      catch (err) { toast(err.message); }
    });
    return;
  }
  const s = SYNC.status;
  el.innerHTML = `<h3>Sync across devices</h3>
    <p>On. Enter this key on your other devices to share progress. Keep it private.</p>
    <div class="row"><code class="sync-key" data-key hidden>${formatKey(SYNC.key)}</code>
      <button class="btn secondary" type="button" data-show>Show key</button>
      <button class="btn quiet" type="button" data-copy-key>Copy key</button></div>
    <p class="meta" data-sync-status style="margin-top:.75rem">${esc(syncStatusText(s))}</p>
    <div class="row"><button class="btn quiet" type="button" data-sync-now>Sync now</button>
      <button class="btn quiet" type="button" data-sync-off>Turn off on this device</button></div>`;
  el.querySelector("[data-show]").addEventListener("click", (e) => {
    const k = el.querySelector("[data-key]"); k.hidden = !k.hidden; e.target.textContent = k.hidden ? "Show key" : "Hide key";
  });
  el.querySelector("[data-copy-key]").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(formatKey(SYNC.key)); toast("Key copied."); }
    catch { const k = el.querySelector("[data-key]"); k.hidden = false; toast("Copy the key shown above."); }
  });
  el.querySelector("[data-sync-now]").addEventListener("click", () => SYNC.syncNow());
  el.querySelector("[data-sync-off]").addEventListener("click", () => {
    if (confirm("Stop syncing on this device? Your progress stays here, and the key keeps working on other devices.")) { SYNC.turnOff(); renderSyncPanel(el); }
  });
  const off = SYNC.onStatus((st) => {
    const p = el.querySelector("[data-sync-status]");
    if (!p) { off(); return; }
    p.textContent = syncStatusText(st);
  });
}

// ------------------------------------------------------------------ boot
await ready();
await detectLocal();
await startSync();
await initBooks();
initTutor();
initSyllabusToggle();
document.querySelector("[data-scrim]").addEventListener("click", () => document.body.classList.remove("syllabus-open", "tutor-open"));
document.addEventListener("keydown", (e) => { if (e.key === "Escape") document.body.classList.remove("syllabus-open", "tutor-open"); });
route();
