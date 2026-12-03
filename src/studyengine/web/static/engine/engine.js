// Browser-only study engine for the static site. It answers the same /api/... requests as the Python
// server (src/studyengine/service.py + web/app.py), with the same JSON, so the frontend is shared.
// Progress lives in browser storage. Behaviour is checked against the Python service by
// tests/test_static_parity.py, which runs the same request sequence through both.
import { Rating, Scheduler, newCard } from "./fsrs.js";

const MIN = 60 * 1000, HOUR = 60 * MIN, DAY = 24 * HOUR;
const SECRET_FIELDS = new Set(["answer", "explanation", "rubric", "model_answer", "tolerance"]);
const CONFIDENCE = ["low", "medium", "high"];
const DAYS = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"];
const REVIEW_MINUTES_PER_SESSION = 15;
const STORAGE_KEY = "textbook-study-progress-v1";
const STATUS = { LOCKED: "locked", AVAILABLE: "available", LEARNING: "learning", PRACTISING: "practising", MASTERED: "mastered" };

export class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
const notFound = (m) => new ApiError(404, m);
const forbidden = (m) => new ApiError(403, m);
const invalid = (m) => new ApiError(422, m);

// ---------------------------------------------------------------- storage

function emptyState() {
  // records carry ids so two devices' histories can be merged; resets are kept as tombstones
  // profile: the learner's study goal; levels: depth chosen per topic ("book|topic" -> {level, ts}), overriding the goal
  return { v: 1, attempts: [], hints: [], lessons: {}, exits: [], cards: {}, reviews: [], code: {}, runs: {}, plan: {},
           plan_updated: 0, resets: [], profile: { field: null, path: null, ts: 0 }, levels: {} };
}

export function rid() {
  const a = new Uint8Array(9);
  globalThis.crypto.getRandomValues(a);
  return Array.from(a, (x) => x.toString(36).padStart(2, "0")).join("").slice(0, 14);
}

// Older saved states (before sync) get ids and the newer fields.
function upgrade(s) {
  const st = { ...emptyState(), ...s };
  for (const k of ["attempts", "hints", "exits", "reviews", "resets"]) {
    st[k] = (st[k] || []).map((r, i) => (r.id ? r : { ...r, id: `${k}-${r.ts}-${i}` }));
  }
  st.code = { ...(st.code || {}) };
  for (const [k, v] of Object.entries(st.code)) if (typeof v === "string") st.code[k] = { text: v, ts: 0 };
  return st;
}

const byTs = (a, b) => a.ts - b.ts || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
const matches = (r, x) => x.book == null || (r.book === x.book && (x.topic == null || r.topic === x.topic));

// Remove everything a reset (tombstone) erased: records of its book/topic made at or before the reset.
function applyResets(s, resets) {
  if (!resets.length) return s;
  const gone = (r) => resets.some((x) => matches(r, x) && r.ts <= x.ts);
  const out = { ...s };
  for (const k of ["attempts", "hints", "exits", "reviews"]) out[k] = s[k].filter((r) => !gone(r));
  out.lessons = Object.fromEntries(Object.entries(s.lessons).filter(([k, l]) => {
    const [book, topic] = k.split("|");
    return !resets.some((x) => matches({ book, topic }, x) && l.started <= x.ts);
  }));
  out.cards = Object.fromEntries(Object.entries(s.cards).filter(([, c]) =>
    !resets.some((x) => matches(c, x) && c.introduced <= x.ts)));
  return out;
}

/** Merge two progress states (e.g. this device and the synced copy). Deterministic and order-independent. */
export function mergeStates(a0, b0) {
  const a = upgrade(a0), b = upgrade(b0);
  const unionById = (x, y) => { const m = new Map(); for (const r of [...x, ...y]) if (!m.has(r.id)) m.set(r.id, r); return [...m.values()].sort(byTs); };
  const resets = unionById(a.resets, b.resets);
  const A = applyResets(a, resets), B = applyResets(b, resets);
  const out = emptyState();
  out.resets = resets;
  for (const k of ["attempts", "hints", "exits", "reviews"]) out[k] = unionById(A[k], B[k]);
  for (const key of new Set([...Object.keys(A.lessons), ...Object.keys(B.lessons)].sort())) {
    const x = A.lessons[key], y = B.lessons[key];
    if (!x || !y) { out.lessons[key] = { ...(x || y) }; continue; }
    const done = [x.completed, y.completed].filter((t) => t != null);
    const skim = [x.skimmed, y.skimmed].filter((t) => t != null);
    out.lessons[key] = { step_index: Math.max(x.step_index, y.step_index), started: Math.min(x.started, y.started),
                         completed: done.length ? Math.min(...done) : null };
    if (skim.length) out.lessons[key].skimmed = Math.min(...skim);
  }
  const newer = (x, y) => { // the card state from the device that reviewed it last
    const kx = [x.card.last_review ?? -1, x.card.due], ky = [y.card.last_review ?? -1, y.card.due];
    return kx[0] !== ky[0] ? (kx[0] > ky[0] ? x : y) : kx[1] >= ky[1] ? x : y;
  };
  for (const uid of new Set([...Object.keys(A.cards), ...Object.keys(B.cards)].sort())) {
    const x = A.cards[uid], y = B.cards[uid];
    out.cards[uid] = x && y ? { ...newer(x, y), introduced: Math.min(x.introduced, y.introduced) } : { ...(x || y) };
  }
  for (const key of new Set([...Object.keys(A.code), ...Object.keys(B.code)].sort())) {
    const x = A.code[key], y = B.code[key];
    out.code[key] = !x ? y : !y ? x : (y.ts > x.ts ? y : x);
  }
  for (const key of new Set([...Object.keys(A.runs), ...Object.keys(B.runs)].sort())) {
    const x = A.runs[key], y = B.runs[key];
    out.runs[key] = !x ? y : !y ? x : ((y.ts || 0) > (x.ts || 0) ? y : x);
  }
  out.profile = (B.profile?.ts || 0) > (A.profile?.ts || 0) ? B.profile : A.profile;
  for (const key of new Set([...Object.keys(A.levels), ...Object.keys(B.levels)].sort())) {
    const x = A.levels[key], y = B.levels[key];
    out.levels[key] = !x ? y : !y ? x : (y.ts > x.ts ? y : x);
  }
  const planFromB = (B.plan_updated || 0) > (A.plan_updated || 0);
  out.plan = planFromB ? B.plan : A.plan;
  out.plan_updated = Math.max(A.plan_updated || 0, B.plan_updated || 0);
  return out;
}

export function browserStorage(key = STORAGE_KEY) {
  return {
    load() {
      try { const raw = localStorage.getItem(key); return raw ? JSON.parse(raw) : null; } catch { return null; }
    },
    save(state) {
      try { localStorage.setItem(key, JSON.stringify(state)); return true; } catch { return false; }
    },
  };
}

export function memoryStorage() {
  let data = null;
  return { load: () => (data ? JSON.parse(data) : null), save: (s) => { data = JSON.stringify(s); return true; } };
}

// ---------------------------------------------------------------- graph helpers (port of graph.py)

function topoOrder(requires) {
  const order = [], done = new Set();
  const visit = (n) => {
    if (done.has(n)) return;
    done.add(n);
    for (const m of requires[n] || []) visit(m);
    order.push(n);
  };
  for (const n of Object.keys(requires)) visit(n);
  return order;
}

function ancestors(requires, node) {
  const seen = new Set(), todo = [...(requires[node] || [])];
  while (todo.length) {
    const n = todo.pop();
    if (!seen.has(n)) { seen.add(n); todo.push(...(requires[n] || [])); }
  }
  return seen;
}

function depth(requires) {
  const memo = {};
  const d = (n) => {
    if (!(n in memo)) {
      const p = requires[n] || [];
      memo[n] = p.length === 0 ? 0 : 1 + Math.max(...p.map(d));
    }
    return memo[n];
  };
  const out = {};
  for (const n of Object.keys(requires)) out[n] = d(n);
  return out;
}

// ---------------------------------------------------------------- content helpers (port of content.py)

function* iterQuestions(lesson) {
  for (const step of lesson.steps) {
    if (step.type === "prequestion" || step.type === "question") yield step.question;
    else if (step.type === "widget" && step.question) yield step.question;
    else if (step.type === "worked_example" || step.type === "faded_example") {
      for (const line of step.lines) if (line.question) yield line.question;
    } else if (step.type === "exit_quiz") { yield* step.questions; yield* (step.retake_questions || []); }
  }
}

function publicLesson(lesson) {
  const redact = (node) => {
    if (Array.isArray(node)) return node.map(redact);
    if (node && typeof node === "object") {
      if ("kind" in node && "prompt" in node && "id" in node) {
        const out = {};
        for (const [k, v] of Object.entries(node)) if (!SECRET_FIELDS.has(k) && k !== "hints") out[k] = v;
        out.hint_count = (node.hints || []).length;
        return out;
      }
      const out = {};
      for (const [k, v] of Object.entries(node)) out[k] = redact(v);
      return out;
    }
    return node;
  };
  return redact(lesson);
}

// ---------------------------------------------------------------- grading (port of grading.py)

const NUM = /^\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|[+-]?\.\d+(?:[eE][+-]?\d+)?)\s*$/;
const FRAC = /^\s*([+-]?\d+)\s*\/\s*(\d+)\s*$/;

export function parseNumber(raw) {
  let value;
  if (typeof raw === "boolean") throw invalid("expected a number");
  if (typeof raw === "number") value = raw;
  else if (typeof raw === "string" && NUM.test(raw)) value = parseFloat(raw);
  else if (typeof raw === "string" && FRAC.test(raw)) {
    const m = raw.match(FRAC);
    if (parseInt(m[2], 10) === 0) throw invalid("division by zero");
    value = parseInt(m[1], 10) / parseInt(m[2], 10);
  } else {
    throw invalid(`could not read ${JSON.stringify(raw)} as a number (use e.g. 0.25 or 1/4)`);
  }
  if (!Number.isFinite(value)) throw invalid("number must be finite");
  return value;
}

export function grade(q, response) {
  if (q.kind === "mcq") {
    if (typeof response !== "string") throw invalid("expected one option id");
    if (!q.options.some((o) => o.id === response)) throw invalid(`unknown option ${JSON.stringify(response)}`);
    const ok = response === q.answer;
    return { correct: ok, score: ok ? 1 : 0, feedback: "" };
  }
  if (q.kind === "multi") {
    if (!Array.isArray(response) || !response.every((x) => typeof x === "string")) throw invalid("expected a list of option ids");
    const ids = q.options.map((o) => o.id), chosen = new Set(response), truth = new Set(q.answer);
    const unknown = [...chosen].filter((c) => !ids.includes(c)).sort();
    if (unknown.length) throw invalid(`unknown options ${JSON.stringify(unknown)}`);
    const right = ids.filter((o) => chosen.has(o) === truth.has(o)).length;
    const ok = chosen.size === truth.size && [...truth].every((t) => chosen.has(t));
    return { correct: ok, score: right / ids.length, feedback: ok ? "" : `${right}/${ids.length} options judged correctly` };
  }
  if (q.kind === "numeric") {
    const value = parseNumber(response);
    const ok = Math.abs(value - q.answer) <= q.tolerance;
    return { correct: ok, score: ok ? 1 : 0, feedback: "" };
  }
  if (q.kind === "proof") {
    if (!response || typeof response !== "object" || Array.isArray(response)) throw invalid("expected {'checked': [...], 'text': ...}");
    const checked = response.checked ?? [], text = response.text ?? "";
    if (typeof text !== "string" || !text.trim()) throw invalid("write your proof before grading it");
    if (!Array.isArray(checked) || !checked.every((i) => Number.isInteger(i))) throw invalid("'checked' must be a list of rubric indices");
    const n = q.rubric.length, idx = new Set(checked);
    if ([...idx].some((i) => i < 0 || i >= n)) throw invalid("rubric index out of range");
    const score = idx.size / n;
    return { correct: score >= q.pass_fraction - 1e-12, score, feedback: "" };
  }
  throw new Error(`unsupported question type ${q.kind}`);
}

// ---------------------------------------------------------------- time zones and dates

function tzParts(ms, tz) {
  const f = new Intl.DateTimeFormat("en-US", { timeZone: tz, hourCycle: "h23", year: "numeric", month: "2-digit",
    day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const o = {};
  for (const p of f.formatToParts(new Date(ms))) o[p.type] = p.value;
  return { y: +o.year, m: +o.month, d: +o.day, h: +o.hour % 24, mi: +o.minute, s: +o.second };
}
const pad = (n, w = 2) => String(n).padStart(w, "0");
const localDate = (ms, tz) => { const p = tzParts(ms, tz); return `${p.y}-${pad(p.m)}-${pad(p.d)}`; };
function tzOffset(ms, tz) {
  const p = tzParts(ms, tz);
  return Date.UTC(p.y, p.m - 1, p.d, p.h, p.mi, p.s) - Math.floor(ms / 1000) * 1000;
}
function zonedToUtc(y, m, d, h, mi, tz) {
  const guess = Date.UTC(y, m - 1, d, h, mi);
  const off = tzOffset(guess, tz);
  let t = guess - off;
  const off2 = tzOffset(t, tz);
  if (off2 !== off) t = guess - off2;
  return t;
}
const parseDate = (s) => { const [y, m, d] = s.split("-").map(Number); return { y, m, d }; };
function addDays(dateStr, n) {
  const { y, m, d } = parseDate(dateStr);
  const t = new Date(Date.UTC(y, m - 1, d) + n * DAY);
  return `${t.getUTCFullYear()}-${pad(t.getUTCMonth() + 1)}-${pad(t.getUTCDate())}`;
}
const dayDiff = (a, b) => { const A = parseDate(a), B = parseDate(b); return (Date.UTC(A.y, A.m - 1, A.d) - Date.UTC(B.y, B.m - 1, B.d)) / DAY; };
const weekdayCode = (dateStr) => { const { y, m, d } = parseDate(dateStr); return DAYS[(new Date(Date.UTC(y, m - 1, d)).getUTCDay() + 6) % 7]; };
const iso = (ms) => new Date(ms).toISOString();

function validTimezone(tz) {
  try { new Intl.DateTimeFormat("en-US", { timeZone: tz }); return true; } catch { return false; }
}
const browserTimezone = () => { try { return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"; } catch { return "UTC"; } };

// ---------------------------------------------------------------- plan (port of planner.py)

function validatePlan(data, defaults) {
  const p = { days: ["MO", "WE", "FR", "SA"], start: "19:00", session_minutes: 60, timezone: defaults.timezone,
    target_date: null, daily_review_limit: 40, desired_retention: 0.9, alarm_minutes: 10 };
  const known = new Set(Object.keys(p));
  for (const k of Object.keys(data || {})) if (!known.has(k)) throw invalid(`unknown plan field ${k}`);
  Object.assign(p, data || {});
  if (!Array.isArray(p.days) || p.days.length < 1) throw invalid("days: pick at least one day");
  const days = p.days.map((d) => String(d).toUpperCase());
  const bad = days.filter((d) => !DAYS.includes(d));
  if (bad.length) throw invalid(`unknown days ${JSON.stringify(bad)}`);
  p.days = [...new Set(days)].sort((a, b) => DAYS.indexOf(a) - DAYS.indexOf(b));
  if (typeof p.start !== "string" || !/^([01]\d|2[0-3]):[0-5]\d$/.test(p.start)) throw invalid("start must be HH:MM");
  const intIn = (v, lo, hi, name) => { if (!Number.isInteger(v) || v < lo || v > hi) throw invalid(`${name} must be a whole number from ${lo} to ${hi}`); };
  intIn(p.session_minutes, 20, 240, "session_minutes");
  intIn(p.daily_review_limit, 5, 500, "daily_review_limit");
  intIn(p.alarm_minutes, 0, 120, "alarm_minutes");
  if (typeof p.desired_retention !== "number" || p.desired_retention < 0.7 || p.desired_retention > 0.97) throw invalid("desired_retention must be between 0.7 and 0.97");
  if (typeof p.timezone !== "string" || !validTimezone(p.timezone)) throw invalid(`unknown timezone ${JSON.stringify(p.timezone)}`);
  if (p.target_date != null && (typeof p.target_date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(p.target_date))) throw invalid("target_date must be YYYY-MM-DD");
  return p;
}

function project(plan, lessonMinutes, today) {
  const perSession = Math.max(plan.session_minutes - REVIEW_MINUTES_PER_SESSION, 0);
  const perWeek = perSession * plan.days.length;
  const remaining = lessonMinutes.reduce((a, b) => a + b, 0);
  const weeks = perWeek === 0 ? null : remaining / perWeek;
  const finish = weeks == null ? null : addDays(today, Math.ceil(weeks * 7));
  let onTrack = null, required = null;
  if (plan.target_date != null) {
    const weeksLeft = Math.max(dayDiff(plan.target_date, today) / 7, 1 / 7);
    required = Math.ceil(remaining / weeksLeft + REVIEW_MINUTES_PER_SESSION * plan.days.length);
    onTrack = finish != null && finish <= plan.target_date;
  }
  return { lessons_remaining: lessonMinutes.length, lesson_minutes_remaining: remaining, lesson_minutes_per_week: perWeek,
    weeks_needed: weeks, projected_finish: finish, on_track: onTrack, required_minutes_per_week: required };
}

function nextSessions(plan, now, count) {
  const tz = plan.timezone;
  const [h, mi] = plan.start.split(":").map(Number);
  const out = [];
  let day = localDate(now, tz);
  while (out.length < count) {
    if (plan.days.includes(weekdayCode(day))) {
      const { y, m, d } = parseDate(day);
      const t = zonedToUtc(y, m, d, h, mi, tz);
      if (t > now) out.push(t);
    }
    day = addDays(day, 1);
  }
  return out;
}

const icsEscape = (s) => s.replace(/\\/g, "\\\\").replace(/;/g, "\\;").replace(/,/g, "\\,").replace(/\n/g, "\\n");
function icsFold(line) {
  const enc = new TextEncoder();
  if (enc.encode(line).length <= 75) return line;
  const parts = [];
  let cur = "", curLen = 0;
  for (const ch of line) {
    const b = enc.encode(ch).length;
    if (curLen + b > (parts.length ? 74 : 75)) { parts.push(cur); cur = ""; curLen = 0; }
    cur += ch; curLen += b;
  }
  parts.push(cur);
  return parts.join("\r\n ");
}
function fmtLocal(ms, tz) { const p = tzParts(ms, tz); return `${p.y}${pad(p.m)}${pad(p.d)}T${pad(p.h)}${pad(p.mi)}${pad(p.s)}`; }

function toIcs(plan, now, url, title = "Study session", uidDomain = "textbook-study.local") {
  const first = nextSessions(plan, now, 1)[0];
  const end = first + plan.session_minutes * MIN;
  const description = `Open ${url} and start with your reviews.\nPlan: reviews (15 min) -> lesson -> exit quiz. Short on energy? Do reviews only - it still counts.`;
  const lines = [
    "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//textbook-study//planner//EN", "CALSCALE:GREGORIAN", "METHOD:PUBLISH",
    "BEGIN:VEVENT", `UID:study-plan@${uidDomain}`, `DTSTAMP:${fmtLocal(now, "UTC")}Z`,
    `DTSTART;TZID=${plan.timezone}:${fmtLocal(first, plan.timezone)}`, `DTEND;TZID=${plan.timezone}:${fmtLocal(end, plan.timezone)}`,
    `RRULE:FREQ=WEEKLY;BYDAY=${plan.days.join(",")}` + (plan.target_date ? `;UNTIL=${plan.target_date.replace(/-/g, "")}T235959Z` : ""),
    `SUMMARY:${icsEscape(title)}`, `DESCRIPTION:${icsEscape(description)}`, `URL:${url}`,
  ];
  if (plan.alarm_minutes) lines.push("BEGIN:VALARM", "ACTION:DISPLAY", `DESCRIPTION:${icsEscape(title)}`, `TRIGGER:-PT${plan.alarm_minutes}M`, "END:VALARM");
  lines.push("END:VEVENT", "END:VCALENDAR");
  return lines.map(icsFold).join("\r\n") + "\r\n";
}

function googleLink(plan, now, url, title = "Study session") {
  const first = nextSessions(plan, now, 1)[0];
  const end = first + plan.session_minutes * MIN;
  const params = new URLSearchParams({ action: "TEMPLATE", text: title,
    dates: `${fmtLocal(first, plan.timezone)}/${fmtLocal(end, plan.timezone)}`, ctz: plan.timezone,
    recur: `RRULE:FREQ=WEEKLY;BYDAY=${plan.days.join(",")}`, details: `Open ${url} and start with your reviews.` });
  return "https://calendar.google.com/calendar/render?" + params.toString();
}

// ---------------------------------------------------------------- review queue (port of review.py)

export function interleave(cards) {
  const remaining = [...cards], out = [];
  while (remaining.length) {
    const prev = out.length ? out[out.length - 1].topic : null;
    const counts = {};
    for (const c of remaining) counts[c.topic] = (counts[c.topic] || 0) + 1;
    const maxCount = Math.max(...Object.values(counts));
    const others = remaining.length - maxCount;
    const candidates = remaining.filter((c) => c.topic !== prev);
    let pick;
    if (!candidates.length) pick = remaining[0];
    else if (maxCount > others + 1 && remaining.some((c) => c.topic !== prev && counts[c.topic] === maxCount))
      pick = remaining.find((c) => c.topic !== prev && counts[c.topic] === maxCount);
    else pick = candidates[0];
    remaining.splice(remaining.indexOf(pick), 1);
    out.push(pick);
  }
  return out;
}

export function buildQueue(due, limit, deprioritised) {
  if (limit < 1) throw new Error("limit must be >= 1");
  const key = (c) => [c.flag !== "hypercorrect" ? 1 : 0, deprioritised.has(c.topic) ? 1 : 0, c.due, c.uid];
  const ranked = [...due].sort((a, b) => {
    const ka = key(a), kb = key(b);
    for (let i = 0; i < ka.length; i++) if (ka[i] !== kb[i]) return ka[i] < kb[i] ? -1 : 1;
    return 0;
  });
  return interleave(ranked.slice(0, limit));
}

// ---------------------------------------------------------------- the engine

export function createEngine({ library, storage = browserStorage(), now = () => Date.now(), fuzz = true, random = Math.random,
                               baseUrl = typeof location !== "undefined" ? location.origin : "http://localhost" } = {}) {
  const loaded = storage.load();
  let state = loaded && loaded.v === 1 ? upgrade(loaded) : emptyState();
  const listeners = new Set();
  const save = () => { storage.save(state); for (const fn of listeners) fn(); };
  const books = library.books;

  const book = (slug) => { const b = books[slug]; if (!b) throw notFound(`unknown book ${JSON.stringify(slug)}`); return b; };
  const requiresOf = (b) => Object.fromEntries(b.topics.map((t) => [t.id, t.requires]));
  const topicById = (b, id) => b.topics.find((t) => t.id === id);
  const plan = () => validatePlan(state.plan, { timezone: browserTimezone() });
  const tz = () => plan().timezone;
  const cardUid = (slug, id) => `${slug}:${id}`;
  const lkey = (slug, topic) => `${slug}|${topic}`;

  function findQuestion(b, qid) {
    for (const [topic, lesson] of Object.entries(b.lessons)) {
      for (const q of iterQuestions(lesson)) if (q.id === qid) return [topic, q];
    }
    throw notFound(`unknown question ${JSON.stringify(qid)}`);
  }

  // ---- statuses (port of mastery.py)
  const passDays = (timestamps) => new Set(timestamps.map((t) => localDate(t, tz())));

  // ---- study depth: master (2 passes on different days), working (1 pass), aware (read through; no gate)
  const goals = library.goals || { fields: [], paths: [] };
  function recommended(b, tid) {
    const f = state.profile?.field, a = f && topicById(b, tid)?.levels?.[f];
    return a ? { level: a.level, why: a.why, field: f } : null;
  }
  const kindOf = (b, tid) => topicById(b, tid)?.kind || "lesson";
  const RANK = { aware: 0, working: 1, master: 2 };
  function levelOf(slug, tid) {
    const own = state.levels[lkey(slug, tid)];
    if (own && own.level) return { level: own.level, source: "you" };
    const b = book(slug), r = recommended(b, tid);
    if (r) return { level: r.level, source: "goal" };
    if (kindOf(b, tid) !== "lesson") {   // a lab or checkpoint follows the deepest level among its chapter's lessons
      const ch = topicById(b, tid).chapter;
      const lv = b.topics.filter((t) => t.chapter === ch && (t.kind || "lesson") === "lesson").map((t) => levelOf(slug, t.id).level);
      if (lv.length) return { level: lv.reduce((a, x) => (RANK[x] > RANK[a] ? x : a)), source: "chapter" };
    }
    return { level: "master", source: "default" };
  }
  // Is the topic part of "done at this depth"? Lessons always are. A lab counts at Master, a checkpoint at Master or Working.
  function isRequired(b, tid, level) {
    const k = kindOf(b, tid);
    return k === "lab" ? level === "master" : k === "checkpoint" ? level !== "aware" : true;
  }
  // Which steps a depth keeps required. Optional steps stay in the lesson; nudge = ask before skipping its question.
  function stepPlan(step, level, path) {
    const t = step.type, proof = t === "question" && step.question?.kind === "proof";
    let optional = false;
    if (level === "working") {
      if (t === "faded_example") optional = true;
      else if (proof) optional = path === "engineering";
      else if (t === "code") optional = path === "research";
    } else if (level === "aware") optional = !["prequestion", "read", "widget"].includes(t);
    const asks = ["prequestion", "question", "faded_example"].includes(t) || (t === "widget" && !!step.question);
    return { optional, nudge: !optional && asks && (level !== "aware" || t === "prequestion") };
  }
  function studyInfo(slug, tid) {
    const b = book(slug), lv = levelOf(slug, tid), rec = recommended(b, tid), kind = kindOf(b, tid);
    const out = { level: lv.level, source: lv.source, recommended: rec, path: state.profile?.path || null };
    if (kind !== "lesson") {
      out.kind = kind;
      out.required = isRequired(b, tid, lv.level);
      if (kind === "checkpoint") out.checkpoint = checkpointInfo(slug, tid);
    }
    return out;
  }

  // ---- checkpoints: open delay_days after the prerequisites are done; a failed attempt's fresh retake opens retake_days later
  // When a topic was first done: its first unaided exit pass, or the moment it was marked as read (Aware).
  function firstDone(slug, tid) {
    const ts = state.exits.filter((r) => r.book === slug && r.topic === tid && r.passed).map((r) => r.ts);
    const sk = state.lessons[lkey(slug, tid)]?.skimmed;
    if (sk != null) ts.push(sk);
    return ts.length ? Math.min(...ts) : null;
  }
  function checkpointInfo(slug, tid) {
    const b = book(slug), t = topicById(b, tid), z = tz(), today = localDate(now(), z);
    const done = t.requires.map((r) => firstDone(slug, r));
    const finished = done.every((x) => x != null) ? Math.max(...done) : null;
    const opensOn = finished == null ? null : addDays(localDate(finished, z), t.delay_days || 0);
    const exits = state.exits.filter((r) => r.book === slug && r.topic === tid).sort(byTs);
    const last = exits[exits.length - 1], everPassed = exits.some((r) => r.passed);
    const retakeOn = last && !last.passed && !everPassed ? addDays(localDate(last.ts, z), t.retake_days || 0) : null;
    const retakeOpen = retakeOn == null || today >= retakeOn;
    const quiz = b.lessons[tid]?.steps.at(-1);
    const sets = quiz?.retake_questions?.length ? 2 : 1;
    // after an attempt, keep showing that set (with its results) until the retake opens; then switch to the other set
    const n = exits.length;
    const variant = n === 0 ? 0 : (last.passed || !retakeOpen ? (n - 1) : n) % sets;
    return { opens_on: opensOn, open: opensOn != null && today >= opensOn, retake_on: retakeOn, retake_open: retakeOpen,
             variant, attempts: n, passed: everPassed };
  }
  function quizQuestions(b, slug, tid) {
    const quiz = b.lessons[tid].steps.at(-1);
    return kindOf(b, tid) === "checkpoint" && checkpointInfo(slug, tid).variant === 1 ? quiz.retake_questions : quiz.questions;
  }

  function statuses(slug) {
    const b = book(slug);
    const passes = {};
    for (const r of state.exits) if (r.book === slug && r.passed) (passes[r.topic] ||= []).push(r.ts);
    const req = requiresOf(b);
    const skimmed = (tid) => !!state.lessons[lkey(slug, tid)]?.skimmed;
    const st = {};
    for (const tid of topoOrder(req)) {
      const p = state.lessons[lkey(slug, tid)], days = passDays(passes[tid] || []).size, level = levelOf(slug, tid).level;
      const kind = kindOf(b, tid), needed = kind === "lesson" ? b.book.gate.passes : 1;
      const done = level === "master" ? days >= needed : level === "working" ? days >= 1 : days >= 1 || skimmed(tid);
      if (done) st[tid] = STATUS.MASTERED;   // "complete at the chosen depth"; the UI names it by depth
      else if (p && p.completed) st[tid] = STATUS.PRACTISING;
      else if (p) st[tid] = STATUS.LEARNING;
      else if (req[tid].every((r) => (passes[r] || []).length > 0 || skimmed(r)))
        st[tid] = kind === "checkpoint" && !checkpointInfo(slug, tid).open ? STATUS.LOCKED : STATUS.AVAILABLE;
      else st[tid] = STATUS.LOCKED;
    }
    return st;
  }

  function requireOpen(b, slug, topic) {
    if (!topicById(b, topic)) throw notFound(`unknown topic ${JSON.stringify(topic)}`);
    if (statuses(slug)[topic] === STATUS.LOCKED) {
      if (kindOf(b, topic) === "checkpoint" && checkpointInfo(slug, topic).opens_on)
        throw forbidden(`topic ${JSON.stringify(topic)} opens on ${checkpointInfo(slug, topic).opens_on}`);
      const missing = topicById(b, topic).requires.filter((r) => !state.exits.some((x) => x.book === slug && x.topic === r && x.passed)
        && !state.lessons[lkey(slug, r)]?.skimmed);
      throw forbidden(`topic ${JSON.stringify(topic)} is locked; first pass: ${missing.join(", ") || "its prerequisites"}`);
    }
  }

  function hintsSinceLastAttempt(slug, qid) {
    const times = state.attempts.filter((a) => a.book === slug && a.question_id === qid).map((a) => a.ts);
    const last = times.length ? Math.max(...times) : null;
    return state.hints.filter((h) => h.book === slug && h.question_id === qid && (last == null || h.ts > last)).length;
  }

  const reveal = (q) => {
    const data = { explanation: q.explanation };
    if (q.kind === "proof") { data.rubric = q.rubric; data.model_answer = q.model_answer; }
    else if ("answer" in q) data.answer = q.answer;
    return data;
  };

  const scheduler = () => new Scheduler({ desiredRetention: plan().desired_retention, enableFuzzing: fuzz, random });

  function nextTopic(slug) {
    const st = statuses(slug), b = book(slug);
    const order = topoOrder(requiresOf(b));
    for (const wanted of [STATUS.LEARNING, STATUS.AVAILABLE]) {
      for (const tid of order) {
        if (st[tid] !== wanted || !b.lessons[tid]) continue;
        const k = kindOf(b, tid);
        if (k === "checkpoint" || (k === "lab" && !isRequired(b, tid, levelOf(slug, tid).level))) continue;
        return tid;
      }
    }
    return null;
  }

  const known = (uid) => { const [slug, ...rest] = uid.split(":"); const cid = rest.join(":"); return !!(books[slug] && books[slug].cards[cid]); };
  const dueCards = (t) => Object.entries(state.cards).filter(([, c]) => c.card.due <= t)
    .map(([uid, c]) => ({ uid, topic: c.topic, book: c.book, due: c.card.due, flag: c.flag })).sort((a, b) => a.due - b.due);

  // ---- handlers, keyed like the FastAPI routes
  const H = {};

  H["GET /api/books"] = () => Object.entries(books).map(([slug, b]) => {
    const st = statuses(slug), vals = Object.values(st);
    return { slug, title: b.book.title, authors: b.book.authors, topics: b.topics.length, lessons: Object.keys(b.lessons).length,
      theme: b.book.theme || "atlas",
      mastered: vals.filter((s) => s === STATUS.MASTERED).length,
      started: vals.filter((s) => [STATUS.LEARNING, STATUS.PRACTISING, STATUS.MASTERED].includes(s)).length };
  });

  H["GET /api/books/:book/graph"] = ({ book: slug }) => {
    const b = book(slug), st = statuses(slug), req = requiresOf(b), dep = depth(req);
    const nodes = topoOrder(req).map((tid) => {
      const t = topicById(b, tid), p = state.lessons[lkey(slug, tid)], lesson = b.lessons[tid];
      const passes = state.exits.filter((r) => r.book === slug && r.topic === tid && r.passed).map((r) => r.ts);
      return { id: t.id, title: t.title, chapter: t.chapter, sections: t.sections, pages: t.pages, requires: t.requires,
        summary: t.summary, status: st[tid], depth: dep[tid], has_lesson: !!lesson, minutes: lesson ? lesson.minutes : null,
        step: p ? p.step_index : 0, steps: lesson ? lesson.steps.length : 0, pass_days: passDays(passes).size,
        passes_needed: kindOf(b, tid) === "lesson" ? b.book.gate.passes : 1, study: studyInfo(slug, tid) };
    });
    return { book: { slug, title: b.book.title, chapters: b.book.chapters, pdf_page_offset: b.book.pdf_page_offset, homepage: b.book.homepage },
      topics: nodes };
  };

  H["GET /api/books/:book/lessons/:topic"] = ({ book: slug, topic }) => {
    const b = book(slug);
    requireOpen(b, slug, topic);
    const lesson = b.lessons[topic];
    if (!lesson) throw notFound(`no lesson for topic ${JSON.stringify(topic)} yet`);
    const p = state.lessons[lkey(slug, topic)];
    const attempts = {};
    for (const q of iterQuestions(lesson)) {
      const rows = state.attempts.filter((a) => a.book === slug && a.question_id === q.id);
      if (rows.length) {
        const last = rows[rows.length - 1];
        attempts[q.id] = { correct: last.correct, score: last.score, count: rows.length, ...reveal(q) };
      }
    }
    const t = topicById(b, topic);
    let served = lesson;
    if (kindOf(b, topic) === "checkpoint") {   // only this attempt's problem set is sent
      const quiz = lesson.steps.at(-1);
      served = { ...lesson, steps: [...lesson.steps.slice(0, -1), { ...quiz, questions: quizQuestions(b, slug, topic), retake_questions: [] }] };
    }
    return { lesson: publicLesson(served), topic: { id: t.id, title: t.title, pages: t.pages, sections: t.sections },
      pdf_page_offset: b.book.pdf_page_offset, progress: { step_index: p ? p.step_index : 0, completed: !!(p && p.completed) },
      attempts, status: statuses(slug)[topic],
      study: { ...studyInfo(slug, topic), skimmed: !!(p && p.skimmed),
               steps: lesson.steps.map((s) => stepPlan(s, levelOf(slug, topic).level, state.profile?.path || null)) } };
  };

  // Aware depth: mark the topic as read through (no exit quiz needed). Unlocks the topics that build on it.
  H["POST /api/books/:book/lessons/:topic/skim"] = ({ book: slug, topic }) => {
    const b = book(slug);
    requireOpen(b, slug, topic);
    if (!b.lessons[topic]) throw notFound(topic);
    if (levelOf(slug, topic).level !== "aware") throw invalid("only topics studied at Aware depth can be marked as read");
    const k = lkey(slug, topic), t = now(), p = state.lessons[k];
    state.lessons[k] = p ? { ...p, skimmed: p.skimmed ?? t } : { step_index: 0, started: t, completed: null, skimmed: t };
    save();
    return { ok: true, status: statuses(slug)[topic] };
  };

  H["GET /api/goals"] = () => ({ fields: goals.fields, paths: goals.paths,
    profile: { field: state.profile?.field || null, path: state.profile?.path || null } });
  H["PUT /api/profile"] = (_, body) => {
    const field = body?.field ?? null, path = body?.path ?? null;
    if (field !== null && !goals.fields.some((f) => f.id === field)) throw invalid(`unknown goal ${JSON.stringify(field)}`);
    if (path !== null && !goals.paths.some((f) => f.id === path)) throw invalid(`unknown path ${JSON.stringify(path)}`);
    state.profile = { field, path, ts: now() };
    save();
    return H["GET /api/goals"]();
  };
  // Choose a topic's depth yourself (level null = follow your goal's recommendation again).
  H["PUT /api/books/:book/topics/:topic/level"] = ({ book: slug, topic }, body) => {
    const b = book(slug);
    if (!topicById(b, topic)) throw notFound(`unknown topic ${JSON.stringify(topic)}`);
    const level = body?.level ?? null;
    if (level !== null && !["aware", "working", "master"].includes(level)) throw invalid("level must be aware, working or master");
    const k = lkey(slug, topic);
    state.levels[k] = { level, ts: now() };   // null is kept (not deleted) so "follow my goal again" syncs too
    save();
    return { study: studyInfo(slug, topic), status: statuses(slug)[topic] };
  };

  H["POST /api/books/:book/lessons/:topic/progress"] = ({ book: slug, topic }, body) => {
    const b = book(slug);
    requireOpen(b, slug, topic);
    if (!b.lessons[topic]) throw notFound(topic);
    const i = body?.step_index;
    if (!Number.isInteger(i)) throw invalid("step_index must be an integer");
    if (i < 0 || i >= b.lessons[topic].steps.length) throw invalid("step index out of range");
    const k = lkey(slug, topic);
    const p = state.lessons[k];
    state.lessons[k] = p ? { ...p, step_index: Math.max(p.step_index, i) } : { step_index: i, started: now(), completed: null };
    save();
    return { ok: true };
  };

  H["POST /api/hint"] = (_, body) => {
    const slug = body?.book, qid = body?.question_id, b = book(slug);
    const [topic, q] = findQuestion(b, qid);
    requireOpen(b, slug, topic);
    const used = hintsSinceLastAttempt(slug, qid);
    if (used >= q.hints.length) return { level: used, hint: null, remaining: 0 };
    state.hints.push({ id: rid(), book: slug, topic, question_id: qid, ts: now() });
    save();
    return { level: used + 1, hint: q.hints[used], remaining: q.hints.length - used - 1 };
  };

  H["POST /api/rubric"] = (_, body) => {
    const slug = body?.book, b = book(slug);
    const [topic, q] = findQuestion(b, body?.question_id);
    requireOpen(b, slug, topic);
    if (q.kind !== "proof") throw invalid("not a proof question");
    if (!String(body?.text ?? "").trim()) throw invalid("write your proof first");
    return { rubric: q.rubric };
  };

  H["POST /api/check"] = (_, body) => {
    const slug = body?.book, qid = body?.question_id, b = book(slug);
    const conf = body?.confidence ?? "medium";
    if (!CONFIDENCE.includes(conf)) throw invalid("confidence must be low, medium or high");
    const [topic, q] = findQuestion(b, qid);
    requireOpen(b, slug, topic);
    const g = grade(q, body?.response);
    const hints = hintsSinceLastAttempt(slug, qid);
    state.attempts.push({ id: rid(), book: slug, topic, question_id: qid, ts: now(), correct: g.correct, score: g.score, confidence: conf,
      hints, response: body?.response ?? null });
    save();
    return { correct: g.correct, score: g.score, feedback: g.feedback, hints_used: hints,
      hypercorrect: !g.correct && conf === "high", ...reveal(q) };
  };

  H["POST /api/books/:book/lessons/:topic/exit"] = ({ book: slug, topic }, body) => {
    const b = book(slug);
    if (!b.lessons[topic]) throw notFound(topic);
    requireOpen(b, slug, topic);
    const isCheckpoint = kindOf(b, topic) === "checkpoint";
    if (isCheckpoint && !checkpointInfo(slug, topic).retake_open)
      throw forbidden(`the fresh retake of ${JSON.stringify(topic)} opens on ${checkpointInfo(slug, topic).retake_on}`);
    const quiz = { questions: quizQuestions(b, slug, topic) };
    const answers = body?.answers || {};
    const expected = quiz.questions.map((q) => q.id);
    const given = Object.keys(answers);
    if (given.length !== expected.length || !expected.every((id) => id in answers))
      throw invalid(`answer every exit question: expected ${JSON.stringify([...expected].sort())}`);
    const t = now();
    const graded = quiz.questions.map((q) => {   // validate everything before recording anything
      const a = answers[q.id] || {};
      const conf = a.confidence ?? "medium";
      if (!CONFIDENCE.includes(conf)) throw invalid("confidence must be low, medium or high");
      return [q, grade(q, a.response), conf, hintsSinceLastAttempt(slug, q.id)];
    });
    const results = {};
    let totalHints = 0;
    for (const [q, g, conf, hints] of graded) {
      totalHints += hints;
      state.attempts.push({ id: rid(), book: slug, topic, question_id: q.id, ts: t, correct: g.correct, score: g.score, confidence: conf,
        hints, response: answers[q.id].response ?? null });
      results[q.id] = { correct: g.correct, score: g.score, hints_used: hints, ...reveal(q) };
    }
    const score = graded.reduce((s, [, g]) => s + g.score, 0) / graded.length;
    const passed = totalHints === 0 && score >= b.book.gate.threshold - 1e-12;
    state.exits.push({ id: rid(), book: slug, topic, ts: t, score, hints: totalHints, passed });
    const k = lkey(slug, topic);
    const firstCompletion = !state.lessons[k] || !state.lessons[k].completed;
    state.lessons[k] = state.lessons[k] ? { ...state.lessons[k], completed: state.lessons[k].completed ?? t }
      : { step_index: 0, started: t, completed: t };
    let introduced = 0;
    const allCards = levelOf(slug, topic).level === "master";   // working (and aware) keep only recall cards
    for (const c of Object.values(b.cards)) {
      const uid = cardUid(slug, c.id);
      if (c.topic === topic && !state.cards[uid] && (allCards || c.kind === "recall")) {
        state.cards[uid] = { book: slug, topic, card: newCard(t), introduced: t, flag: null };
        introduced++;
      }
    }
    // a checkpoint problem you missed brings the review cards of the topics it covers back now
    let revisit = [];
    if (isCheckpoint) {
      revisit = [...new Set(graded.filter(([, g]) => !g.correct).flatMap(([q]) => q.covers || []))].sort();
      for (const row of Object.values(state.cards)) if (row.book === slug && revisit.includes(row.topic) && row.card.due > t) row.card = { ...row.card, due: t };
    }
    save();
    const st = statuses(slug);
    const days = passDays(state.exits.filter((r) => r.book === slug && r.topic === topic && r.passed).map((r) => r.ts)).size;
    const out = { score, passed, hints_used: totalHints, threshold: b.book.gate.threshold, results, status: st[topic], pass_days: days,
      passes_needed: kindOf(b, topic) === "lesson" ? b.book.gate.passes : 1, cards_introduced: introduced, first_completion: firstCompletion,
      unlocked: b.topics.filter((x) => x.requires.includes(topic) && st[x.id] === STATUS.AVAILABLE).map((x) => x.id) };
    if (isCheckpoint) out.checkpoint = { revisit, revisit_titles: revisit.map((id) => topicById(b, id).title), ...checkpointInfo(slug, topic) };
    return out;
  };

  H["GET /api/review/queue"] = () => {
    const t = now();
    const since = t - DAY;
    const deprio = new Set();
    for (const [slug, b] of Object.entries(books)) {
      const req = requiresOf(b);
      for (const a of state.attempts) {
        if (a.book === slug && a.correct && a.ts >= since && a.topic in req) for (const x of ancestors(req, a.topic)) deprio.add(x);
      }
    }
    const queue = buildQueue(dueCards(t).filter((c) => known(c.uid)), plan().daily_review_limit, deprio);
    return queue.map((row) => {
      const b = books[row.book], cid = row.uid.slice(row.book.length + 1), card = b.cards[cid];
      return { uid: row.uid, book: row.book, topic: row.topic, topic_title: topicById(b, row.topic).title, kind: card.kind,
        front: card.front, flag: row.flag, due: iso(row.due) };
    });
  };

  const cardOf = (uid) => {
    const slug = uid.split(":")[0], cid = uid.slice(slug.length + 1);
    const b = book(slug);
    if (!b.cards[cid]) throw notFound(`unknown card ${JSON.stringify(uid)}`);
    return b.cards[cid];
  };

  H["POST /api/review/:uid/reveal"] = ({ uid }) => {
    const card = cardOf(uid);
    if (!state.cards[uid]) throw forbidden("card is not scheduled yet; finish its lesson first");
    return { uid, back: card.back };
  };

  H["POST /api/review/:uid"] = ({ uid }, body) => {
    cardOf(uid);
    if (!state.cards[uid]) throw forbidden("card is not scheduled yet; finish its lesson first");
    const rating = body?.rating, conf = body?.confidence ?? "medium", hints = body?.hints ?? 0, dur = body?.duration_s ?? null;
    if (!Number.isInteger(rating) || rating < 1 || rating > 4) throw invalid("rating must be 1 (Again) .. 4 (Easy)");
    if (!CONFIDENCE.includes(conf)) throw invalid("confidence must be low, medium or high");
    if (!Number.isInteger(hints) || hints < 0 || (dur != null && (typeof dur !== "number" || dur < 0))) throw invalid("hints and duration must be non-negative");
    const t = now();
    const correct = rating !== Rating.Again;
    // same policy as scheduler.rate() for self-graded cards: a used hint caps the grade at Hard
    const effective = !correct ? Rating.Again : hints > 0 ? Math.min(rating, Rating.Hard) : rating;
    const row = state.cards[uid];
    const next = scheduler().review(row.card, effective, t);
    const hyper = !correct && conf === "high";
    let due = next.due;
    if (hyper) due = Math.min(due, t + 10 * MIN);
    row.card = { ...next, due };
    row.flag = hyper ? "hypercorrect" : null;
    state.reviews.push({ id: rid(), card_uid: uid, book: row.book, topic: row.topic, ts: t, rating: effective, correct, confidence: conf, hints,
      duration_ms: dur == null ? null : Math.floor(dur * 1000) });
    save();
    return { uid, next_due: iso(due) };
  };

  // ---- exercises: code is kept in the browser; tests run locally from the downloaded zip
  H["GET /api/books/:book/exercises/:ex"] = ({ book: slug, ex }) => {
    const e = book(slug).exercises[ex];
    if (!e) throw notFound(`unknown exercise ${JSON.stringify(ex)}`);
    const run = state.runs[lkey(slug, ex)] || null;
    return { id: e.id, title: e.title, topic: e.topic, readme: e.readme, code: state.code[lkey(slug, ex)]?.text ?? e.starter,
      starter: e.starter, playground: e.playground || "", solution_path: null, last_run: run, download_url: e.download_url, can_run: false };
  };
  H["PUT /api/books/:book/exercises/:ex"] = ({ book: slug, ex }, body) => {
    if (!book(slug).exercises[ex]) throw notFound(ex);
    const code = String(body?.code ?? "");
    if (code.length > 200000) throw invalid("code too long");
    state.code[lkey(slug, ex)] = { text: code, ts: now() };
    save();
    return { ok: true };
  };
  H["POST /api/books/:book/exercises/:ex/run"] = ({ book: slug, ex }, body) => {
    if (!book(slug).exercises[ex]) throw notFound(ex);
    if (body?.code != null) { state.code[lkey(slug, ex)] = { text: String(body.code), ts: now() }; save(); }
    return { unsupported: true, message: "Running tests on the website needs the local app. Download the zip and run pytest." };
  };

  // ---- plan, stats
  H["GET /api/plan"] = () => planView();
  H["PUT /api/plan"] = (_, body) => {
    state.plan = validatePlan(body, { timezone: browserTimezone() }); state.plan_updated = now(); save(); return planView();
  };
  H["GET /api/plan.ics"] = () => toIcs(plan(), now(), baseUrl);

  function planView() {
    const p = plan(), t = now();
    const remaining = [];
    for (const [slug, b] of Object.entries(books)) {
      const st = statuses(slug);
      for (const [topic, lesson] of Object.entries(b.lessons))
        if ([STATUS.LOCKED, STATUS.AVAILABLE, STATUS.LEARNING].includes(st[topic])) remaining.push(lesson.minutes);
    }
    return { plan: p, projection: project(p, remaining, localDate(t, p.timezone)),
      next_sessions: nextSessions(p, t, 5).map(iso), google_calendar_link: googleLink(p, t, baseUrl) };
  }

  H["GET /api/stats"] = () => {
    const t = now(), z = tz(), today = localDate(t, z);
    const days = new Set([...state.reviews, ...state.attempts].map((r) => localDate(r.ts, z)));
    let streak = 0, d = days.has(today) ? today : addDays(today, -1);
    while (days.has(d)) { streak++; d = addDays(d, -1); }
    const buckets = { low: [0, 0], medium: [0, 0], high: [0, 0] };
    for (const a of state.attempts) { buckets[a.confidence][0] += a.correct ? 1 : 0; buckets[a.confidence][1]++; }
    for (const r of state.reviews) if (r.correct != null) { buckets[r.confidence][0] += r.correct ? 1 : 0; buckets[r.confidence][1]++; }
    const start = addDays(today, -27), perDay = {};
    for (let i = 0; i < 28; i++) perDay[addDays(start, i)] = 0;
    for (const r of state.reviews) { const k = localDate(r.ts, z); if (k in perDay) perDay[k]++; }
    const tomorrow = parseDate(addDays(today, 1));
    const endOfToday = zonedToUtc(tomorrow.y, tomorrow.m, tomorrow.d, 0, 0, z);
    return { streak, active_today: days.has(today),
      due_now: dueCards(t).filter((c) => known(c.uid)).length,
      due_today: dueCards(endOfToday).filter((c) => known(c.uid)).length,
      cards_total: Object.keys(state.cards).length,
      calibration: Object.entries(buckets).map(([k, v]) => ({ confidence: k, correct: v[0], total: v[1], accuracy: v[1] ? v[0] / v[1] : null })),
      reviews_per_day: Object.entries(perDay).map(([date, count]) => ({ date, count })),
      next_topic: Object.fromEntries(Object.keys(books).map((slug) => [slug, nextTopic(slug)])) };
  };

  // ---- resets
  H["POST /api/books/:book/lessons/:topic/reset"] = ({ book: slug, topic }) => {
    const b = book(slug);
    if (!topicById(b, topic)) throw notFound(`unknown topic ${JSON.stringify(topic)}`);
    const qids = new Set(b.lessons[topic] ? [...iterQuestions(b.lessons[topic])].map((q) => q.id) : []);
    const uids = new Set(Object.values(b.cards).filter((c) => c.topic === topic).map((c) => cardUid(slug, c.id)));
    const exs = Object.values(b.exercises).filter((e) => e.topic === topic).map((e) => lkey(slug, e.id));
    const before = (arr) => arr.length;
    const deleted = {};
    let n = before(state.attempts); state.attempts = state.attempts.filter((a) => !(a.book === slug && a.topic === topic)); deleted.attempts = n - state.attempts.length;
    n = before(state.hints); state.hints = state.hints.filter((h) => !(h.book === slug && qids.has(h.question_id))); deleted.hint_events = n - state.hints.length;
    deleted.lesson_progress = state.lessons[lkey(slug, topic)] ? 1 : 0; delete state.lessons[lkey(slug, topic)];
    n = before(state.exits); state.exits = state.exits.filter((x) => !(x.book === slug && x.topic === topic)); deleted.exit_results = n - state.exits.length;
    n = before(state.reviews); state.reviews = state.reviews.filter((r) => !uids.has(r.card_uid)); deleted.reviews = n - state.reviews.length;
    deleted.cards = 0;
    for (const uid of Object.keys(state.cards)) if (state.cards[uid].book === slug && state.cards[uid].topic === topic) { delete state.cards[uid]; deleted.cards++; }
    deleted.exercise_runs = 0;
    for (const k of exs) if (state.runs[k]) { delete state.runs[k]; deleted.exercise_runs++; }
    state.resets.push({ id: rid(), book: slug, topic, ts: now() });
    save();
    return { deleted, backup: null };
  };
  H["POST /api/reset-all"] = (_, body) => {
    if (body?.confirm !== "ERASE") throw invalid("type ERASE to confirm");
    // Erase only this site's books: with a shared sync key, other books' sites keep their progress.
    const t = now(), mine = new Set(Object.keys(books));
    const keepOther = (r) => !mine.has(r.book);
    state = { ...emptyState(), plan: state.plan, plan_updated: state.plan_updated, code: state.code,
              attempts: state.attempts.filter(keepOther), hints: state.hints.filter(keepOther),
              exits: state.exits.filter(keepOther), reviews: state.reviews.filter(keepOther),
              lessons: Object.fromEntries(Object.entries(state.lessons).filter(([k]) => !mine.has(k.split("|")[0]))),
              cards: Object.fromEntries(Object.entries(state.cards).filter(([, c]) => keepOther(c))),
              resets: [...state.resets, ...[...mine].map((book) => ({ id: rid(), book, topic: null, ts: t }))] };
    save();
    return { backup: null };
  };

  // ---- tutor: no model in the browser; build prompts for Claude instead
  function tutorContext(body) {
    const b = book(body?.book);
    const t = body?.topic ? topicById(b, body.topic) : null;
    const lines = [`book: ${body.book} (${b.book.title})`];
    if (t) lines.push(`topic: ${t.id} (${t.title})`);
    if (t && t.pages) lines.push(`textbook pages: ${t.pages[0]}-${t.pages[1]}`);
    if (body?.step_id) lines.push(`lesson step: ${body.step_id}`);
    if (body?.question_id) {
      const [, q] = findQuestion(b, body.question_id);
      lines.push(`current question: ${q.id}`);
      lines.push(`question prompt: ${q.prompt.trim()}${q.kind === "proof" ? "\n(proof question)" : ""}`);
      lines.push(`attempted: ${state.attempts.some((a) => a.book === body.book && a.question_id === q.id) ? "yes" : "no"}`);
    }
    return lines.join("\n");
  }
  H["POST /api/tutor/context"] = (_, body) => ({ context: tutorContext(body) });
  H["POST /api/tutor/terminal-prompt"] = (_, body) => ({ prompt: `/study tutor\n\n[context]\n${tutorContext(body)}\n[/context]\n\n${body?.message ?? ""}` });
  // A self-contained prompt for any Claude chat: Claude can't see the site, so the context carries the content.
  const clip = (s, n) => { s = String(s ?? "").trim(); return s.length > n ? s.slice(0, n) + "\n[…shortened]" : s; };
  const STEP_KIND = { prequestion: "Guess first", read: "Reading", worked_example: "Worked example", faded_example: "Fill in the steps",
    widget: "Interactive figure", question: "Question", code: "Coding exercise", exit_quiz: "Exit quiz" };
  function questionBlock(slug, q, { reveal: canReveal = true } = {}) {
    const rows = state.attempts.filter((a) => a.book === slug && a.question_id === q.id);
    const last = rows[rows.length - 1];
    const out = [`Question (${q.kind}): ${q.prompt.trim()}`];
    if (q.options) out.push("Options:\n" + q.options.map((o) => `- ${o.id}: ${o.text}`).join("\n"));
    out.push(`attempted: ${last ? "yes" : "no"}`);
    if (last) {
      const resp = typeof last.response === "object" && last.response && "text" in last.response ? last.response.text : JSON.stringify(last.response);
      out.push(`My last answer: ${clip(resp, 2000)} (${last.correct ? "correct" : "not correct"})`);
      if (canReveal && q.explanation) out.push(`The lesson's explanation: ${clip(q.explanation, 2000)}`);
      if (canReveal && q.kind === "proof" && q.model_answer) out.push(`Model proof: ${clip(q.model_answer, 2000)}`);
    }
    return out.join("\n");
  }
  function richContext(body) {
    const slug = body?.book, b = book(slug);
    const t = body?.topic ? topicById(b, body.topic) : null;
    const lines = [];
    const ch = t ? b.book.chapters.find((c) => c.number === t.chapter) : null;
    lines.push(`Book: ${b.book.title} by ${b.book.authors.join(" and ")}`
      + (t ? ` (Chapter ${t.chapter}${ch ? `: ${ch.title}` : ""}, §${t.sections.join(", §")}${t.pages ? `, pages ${t.pages[0]}-${t.pages[1]}` : ""})` : ""));
    if (!t) return lines.join("\n");
    lines.push(`Topic: ${t.title}`);
    const lesson = b.lessons[t.id];
    if (!lesson) return lines.join("\n");
    if (lesson.objectives?.length) lines.push("Lesson goals:\n" + lesson.objectives.map((o) => `- ${o}`).join("\n"));
    const i = lesson.steps.findIndex((s) => s.id === body.step_id);
    const step = lesson.steps[i];
    let qid = body.question_id;
    if (step) {
      lines.push(`\nCurrent step (${i + 1} of ${lesson.steps.length}): ${STEP_KIND[step.type]}${step.title ? `: ${step.title}` : ""}`);
      if (step.type === "read") lines.push(clip(step.body, 5000));
      if (step.type === "worked_example" || step.type === "faded_example") {
        lines.push(`Problem: ${step.problem.trim()}`);
        lines.push(step.lines.map((l, k) => {
          if (l.question && !state.attempts.some((a) => a.book === slug && a.question_id === l.question.id)) return `${k + 1}. [a step for me to fill in]`;
          return `${k + 1}. ${l.text}${l.why ? `  (Why? ${l.why})` : ""}`;
        }).join("\n"));
      }
      if (step.type === "widget") lines.push(`Task: ${step.task.trim()}`);
      if (step.type === "code") {
        const e = b.exercises[step.exercise];
        if (e) lines.push(`Exercise task:\n${clip(e.readme, 5000)}`);
        lines.push(`attempted: ${body?.code && e && body.code.trim() !== e.starter.trim() ? "yes" : "no"}`);
        if (body?.code) lines.push("My code (solution.py):\n```python\n" + clip(body.code, 8000) + "\n```");
        if (body?.example) lines.push("The example I run:\n```python\n" + clip(body.example, 3000) + "\n```");
        if (body?.output) lines.push("Latest output (from Run or Submit):\n```\n" + clip(body.output, 3000) + "\n```");
      }
      if (step.type === "exit_quiz") {
        lines.push("This is the exit quiz, which I must answer without help. Don't help with these questions; you may explain general concepts.");
        qid = null;
      }
      if (!qid && step.question) qid = step.question.id;
    }
    if (qid) {
      const [, q] = findQuestion(b, qid);
      const last = lesson.steps[lesson.steps.length - 1];
      const inExit = [...last.questions, ...(last.retake_questions || [])].some((x) => x.id === qid);
      lines.push("\n" + (inExit ? "This question is in the exit quiz: no help with it.\n" : "") + questionBlock(slug, q, { reveal: !inExit }));
    }
    return lines.join("\n");
  }
  H["POST /api/tutor/chat-prompt"] = (_, body) => ({
    prompt: chatPrompt(library.chat_tutor_rules || library.tutor_rules, richContext(body), body?.message ?? "") });

  // ---- routing
  const routes = Object.keys(H).map((k) => {
    const [method, path] = k.split(" ");
    const names = [];
    const re = new RegExp("^" + path.replace(/:([a-z]+)/g, (_, n) => { names.push(n); return "([^/]+)"; }) + "$");
    return { method, re, names, fn: H[k] };
  });

  function handle(method, path, body) {
    const clean = path.split("?")[0].split("#")[0];
    for (const r of routes) {
      if (r.method !== method) continue;
      const m = clean.match(r.re);
      if (!m) continue;
      const params = Object.fromEntries(r.names.map((n, i) => [n, decodeURIComponent(m[i + 1])]));
      return r.fn(params, body);
    }
    throw notFound(`no route for ${method} ${clean}`);
  }

  return {
    handle,
    getState: () => structuredClone(state),
    /** Replace progress (used by sync after a merge). silent: don't notify listeners (avoids sync loops). */
    replaceState(next, { silent = false } = {}) {
      state = upgrade(next);
      if (silent) storage.save(state); else save();
    },
    subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    exportProgress() {
      return JSON.stringify({ app: "textbook-study", v: 1, exported_at: iso(now()), state }, null, 1);
    },
    importProgress(text) {
      let data;
      try { data = JSON.parse(text); } catch { throw invalid("That file isn't valid JSON."); }
      const s = data?.state;
      const ok = data?.app === "textbook-study" && data?.v === 1 && s && Array.isArray(s.attempts) && Array.isArray(s.hints)
        && Array.isArray(s.exits) && Array.isArray(s.reviews) && s.lessons && s.cards && typeof s.cards === "object";
      if (!ok) throw invalid("That file isn't a textbook-study progress export.");
      state = upgrade({ ...s, v: 1 });
      save();
      return { attempts: state.attempts.length, cards: Object.keys(state.cards).length };
    },
  };
}

export function chatPrompt(rules, context, message) {
  return `${rules.trim()}\n\n[context]\n${context}\n[/context]\n\nMy question: ${message}`;
}
