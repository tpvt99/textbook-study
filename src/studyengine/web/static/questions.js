// Question component. Modes:
//   practice: hints + immediate check (with confidence), feedback shows the explanation.
//   exit:     no hints, no checking; the lesson collects answers and submits them together.
import { api, esc, md, node, toast } from "./util.js";
import { setContext } from "./tutor.js";

const CONF = [["low", "Guessing"], ["medium", "Fairly sure"], ["high", "Certain"]];

function confidencePicker(name) {
  const wrap = node(`<div class="conf row" role="group" aria-label="How sure are you?">
    <span class="meta">How sure are you?</span>
    <div class="seg">${CONF.map(([v, l]) => `<button type="button" data-conf="${v}" aria-pressed="false">${l}</button>`).join("")}</div>
  </div>`);
  let value = null;
  wrap.addEventListener("click", (e) => {
    const b = e.target.closest("[data-conf]");
    if (!b) return;
    value = b.dataset.conf;
    wrap.querySelectorAll("[data-conf]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  });
  return { el: wrap, get: () => value, set: (v) => wrap.querySelector(`[data-conf="${v}"]`)?.click() };
}

function inputFor(q, name) {
  if (q.kind === "mcq" || q.kind === "multi") {
    const type = q.kind === "mcq" ? "radio" : "checkbox";
    const el = node(`<div class="opts">${q.options.map((o) => `
      <label class="opt" data-opt="${esc(o.id)}"><input type="${type}" name="${name}" value="${esc(o.id)}">
      <span>${md(o.text, { inline: true })}</span></label>`).join("")}</div>`);
    return {
      el,
      get() {
        const vals = [...el.querySelectorAll("input:checked")].map((i) => i.value);
        return q.kind === "mcq" ? (vals[0] ?? null) : vals;
      },
      lock() { el.querySelectorAll("input").forEach((i) => { i.disabled = true; }); },
      mark(answer) {
        const right = new Set(Array.isArray(answer) ? answer : [answer]);
        el.querySelectorAll(".opt").forEach((o) => {
          const chosen = o.querySelector("input").checked;
          o.classList.toggle("is-right", right.has(o.dataset.opt));
          o.classList.toggle("is-wrong", chosen && !right.has(o.dataset.opt));
        });
      },
      restore(resp) {
        const set = new Set(Array.isArray(resp) ? resp : [resp]);
        el.querySelectorAll("input").forEach((i) => { i.checked = set.has(i.value); });
      },
    };
  }
  if (q.kind === "numeric") {
    const el = node(`<div class="row"><label>Your answer <input type="text" inputmode="decimal" autocomplete="off"
      placeholder="e.g. 0.25 or 1/4" aria-describedby="${name}-help"></label>
      <span class="meta" id="${name}-help">Decimals or fractions like 1/4.</span></div>`);
    const inp = el.querySelector("input");
    return { el, get: () => (inp.value.trim() || null), lock() { inp.disabled = true; }, mark() {},
      restore(v) { inp.value = v ?? ""; } };
  }
  // proof
  const el = node(`<div><label for="${name}-ta" class="meta">Write your proof (LaTeX with $…$ is fine)</label>
    <textarea id="${name}-ta" rows="7"></textarea></div>`);
  const ta = el.querySelector("textarea");
  return { el, get: () => ta.value, lock() { ta.readOnly = true; }, mark() {}, restore(v) { ta.value = v?.text ?? ""; } };
}

function feedbackBox(res, q) {
  const ok = res.correct;
  let body = "";
  if (!ok && q.kind === "numeric" && res.answer !== undefined) body += `<p>Expected <b>${esc(res.answer)}</b>.</p>`;
  if (res.feedback) body += `<p>${esc(res.feedback)}</p>`;
  if (res.hypercorrect) body += `<p><b>You were certain, and it was wrong.</b> Confident errors are the ones most worth fixing. Read the explanation closely.</p>`;
  if (res.model_answer) body += `<h4>Model answer</h4>${md(res.model_answer)}`;
  if (res.explanation) body += md(res.explanation);
  const title = ok ? "Correct" : (q.kind === "proof" ? "Not all rubric points yet" : "Not quite");
  return node(`<div class="feedback ${ok ? "ok" : "no"}" role="status"><h4>${title}</h4>${body}</div>`);
}

/**
 * Render a question into `host`.
 * opts: { book, mode: 'practice'|'exit', previous, context: {topic, step_id}, onChecked }
 * Returns { getAnswer(): {response, confidence} | null, showResult(res), el }
 */
export function renderQuestion(host, q, opts) {
  const { book, mode = "practice", previous, context = {} } = opts;
  const name = `q-${q.id}`;
  const box = node(`<div class="q" data-qid="${esc(q.id)}"><div class="q-prompt">${md(q.prompt)}</div></div>`);
  host.appendChild(box);
  box.addEventListener("focusin", () => setContext({ ...context, question_id: q.id }));
  box.addEventListener("pointerdown", () => setContext({ ...context, question_id: q.id }));

  const input = inputFor(q, name);
  box.appendChild(input.el);
  const conf = confidencePicker(name);
  box.appendChild(conf.el);
  const hintsBox = node(`<div></div>`);
  box.appendChild(hintsBox);
  const actions = node(`<div class="row"></div>`);
  box.appendChild(actions);
  const out = node(`<div></div>`);
  box.appendChild(out);

  const api_ = {
    el: box,
    getAnswer() {
      let resp = input.get();
      if (q.kind === "proof") resp = { text: resp, checked: api_._checked ?? [] };
      return { response: resp, confidence: conf.get() };
    },
    showResult(res) {
      input.lock(); input.mark(res.answer);
      out.innerHTML = ""; out.appendChild(feedbackBox(res, q));
    },
  };

  if (mode === "exit") {
    if (q.kind === "proof") {
      api_._checked = [];
      const btn = node(`<button type="button" class="btn secondary">Grade my proof against the rubric</button>`);
      actions.appendChild(btn);
      btn.addEventListener("click", async () => {
        const text = input.get();
        try {
          const { rubric } = await api("/api/rubric", { method: "POST", body: { book, question_id: q.id, text } });
          input.lock(); btn.remove();
          const r = node(`<div class="rubric"><p class="meta">Tick only the points your proof really makes.</p>${rubric.map((item, i) =>
            `<label><input type="checkbox" value="${i}"> <span>${md(item, { inline: true })}</span></label>`).join("")}</div>`);
          r.addEventListener("change", () => { api_._checked = [...r.querySelectorAll("input:checked")].map((i) => +i.value); });
          actions.appendChild(r);
        } catch (e) { toast(e.message); }
      });
    }
    return api_;
  }

  // ---- practice mode
  if (q.hint_count > 0) {
    const hb = node(`<button type="button" class="btn quiet">Hint (${q.hint_count})</button>`);
    hb.addEventListener("click", async () => {
      try {
        const h = await api("/api/hint", { method: "POST", body: { book, question_id: q.id } });
        if (!h.hint) { hb.disabled = true; hb.textContent = "No more hints. Try, or ask the tutor."; return; }
        hintsBox.appendChild(node(`<div class="hint"><b>Hint ${h.level}</b>${md(h.hint)}</div>`));
        hb.textContent = h.remaining ? `Another hint (${h.remaining})` : "No more hints";
        hb.disabled = !h.remaining;
      } catch (e) { toast(e.message); }
    });
    actions.appendChild(hb);
  }

  const check = node(`<button type="button" class="btn">${q.kind === "proof" ? "Grade my proof" : "Check"}</button>`);
  actions.prepend(check);

  async function submit(response) {
    const c = conf.get();
    if (!c) { toast("Pick how sure you are first. It trains your sense of what you know."); return; }
    try {
      const res = await api("/api/check", { method: "POST", body: { book, question_id: q.id, response, confidence: c } });
      api_.showResult(res);
      actions.innerHTML = "";
      const again = node(`<button type="button" class="btn quiet">Try again</button>`);
      again.addEventListener("click", () => { host.innerHTML = ""; renderQuestion(host, q, { ...opts, previous: null }); });
      actions.appendChild(again);
      opts.onChecked?.(res);
    } catch (e) { toast(e.message); }
  }

  let rubricEl = null; // proofs: phase 1 shows the rubric (only after writing, P10); phase 2 submits the self-grade
  check.addEventListener("click", async () => {
    const resp = input.get();
    if (q.kind !== "proof") {
      // an empty selection is a valid answer to "select all that apply"
      if (resp === null) { toast("Choose or type an answer first."); return; }
      return submit(resp);
    }
    if (rubricEl) {
      return submit({ text: resp, checked: [...rubricEl.querySelectorAll("input:checked")].map((i) => +i.value) });
    }
    try {
      const { rubric } = await api("/api/rubric", { method: "POST", body: { book, question_id: q.id, text: resp } });
      input.lock();
      rubricEl = node(`<div class="rubric"><p class="meta">Tick only the points your proof really makes.</p>${rubric.map((item, i) =>
        `<label><input type="checkbox" value="${i}"> <span>${md(item, { inline: true })}</span></label>`).join("")}</div>`);
      actions.before(rubricEl);
      check.textContent = "Submit self-grade";
    } catch (e) { toast(e.message); }
  });

  if (previous) {
    out.appendChild(node(`<p class="answered-note">You answered this before (${previous.correct ? "correct" : "not correct"}).</p>`));
    const show = node(`<button type="button" class="btn quiet">Show explanation</button>`);
    show.addEventListener("click", () => { show.remove(); out.appendChild(feedbackBox(previous, q)); });
    out.appendChild(show);
  }
  return api_;
}
