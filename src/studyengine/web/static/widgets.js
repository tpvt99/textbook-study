// Interactive figures for lessons. Each widget: mount(el, params) -> cleanup().
// Coordinates are mathematical (y up) in [-5, 5]²; toPx/toXY convert to the SVG.

const NS = "http://www.w3.org/2000/svg";
const SIZE = 440, LIM = 5;
const toPx = ([x, y]) => [((x + LIM) / (2 * LIM)) * SIZE, ((LIM - y) / (2 * LIM)) * SIZE];
const toXY = (px, py) => [(px / SIZE) * 2 * LIM - LIM, LIM - (py / SIZE) * 2 * LIM];
const r2 = (v) => Math.round(v * 100) / 100;
const fmt = (p) => `(${r2(p[0]).toFixed(2)}, ${r2(p[1]).toFixed(2)})`;

function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

function board(container, label) {
  const svg = el("svg", { viewBox: `0 0 ${SIZE} ${SIZE}`, role: "img", "aria-label": label });
  const g = el("g", { class: "grid" }, svg);
  for (let i = -LIM; i <= LIM; i++) {
    const [x] = toPx([i, 0]), [, y] = toPx([0, i]);
    el("line", { x1: x, y1: 0, x2: x, y2: SIZE }, g);
    el("line", { x1: 0, y1: y, x2: SIZE, y2: y }, g);
  }
  const [ox, oy] = toPx([0, 0]);
  el("line", { class: "axis", x1: ox, y1: 0, x2: ox, y2: SIZE }, svg);
  el("line", { class: "axis", x1: 0, y1: oy, x2: SIZE, y2: oy }, svg);
  container.appendChild(svg);
  return svg;
}

function svgPoint(svg, evt) {
  const pt = svg.createSVGPoint();
  pt.x = evt.clientX; pt.y = evt.clientY;
  const p = pt.matrixTransform(svg.getScreenCTM().inverse());
  return toXY(p.x, p.y);
}

const clamp = (v) => Math.max(-LIM + 0.2, Math.min(LIM - 0.2, v));

// A draggable, keyboard-movable point. onMove(newXY). opts.step: arrow-key step (default 0.1, 0.5 with Shift);
// opts.show: the point as announced to screen readers (default getXY), for widgets that zoom the board.
function handle(svg, layer, getXY, onMove, name, opts = {}) {
  const c = el("circle", { r: 9, class: "handle", tabindex: 0, role: "slider", "aria-label": `${name}: drag or use arrow keys` }, layer);
  const place = () => { const [x, y] = toPx(getXY()); c.setAttribute("cx", x); c.setAttribute("cy", y);
    c.setAttribute("aria-valuetext", `${name} ${fmt((opts.show || getXY)())}`); };
  let dragging = false;
  c.addEventListener("pointerdown", (e) => { dragging = true; c.setPointerCapture(e.pointerId); e.preventDefault(); });
  c.addEventListener("pointermove", (e) => { if (dragging) { const [x, y] = svgPoint(svg, e); onMove([clamp(x), clamp(y)]); } });
  c.addEventListener("pointerup", () => { dragging = false; });
  c.addEventListener("keydown", (e) => {
    const d = opts.step ?? (e.shiftKey ? 0.5 : 0.1), [x, y] = getXY();
    const mv = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] }[e.key];
    if (mv) { e.preventDefault(); onMove([clamp(x + mv[0]), clamp(y + mv[1])]); }
  });
  return place;
}

function controls(container) {
  const div = document.createElement("div");
  div.className = "widget-controls";
  container.appendChild(div);
  return div;
}

function readout(container) {
  const p = document.createElement("p");
  p.className = "readout"; p.setAttribute("aria-live", "polite");
  container.appendChild(p);
  return p;
}

// ---------------------------------------------------------------- segment: y = θx1 + (1-θ)x2
function segment(container, params) {
  let x1 = params.x1 || [3, 1], x2 = params.x2 || [-2, -1], theta = 0.6;
  const svg = board(container, "Line through x1 and x2 with the point y = θx1 + (1−θ)x2");
  const line = el("line", { stroke: "#9aa6b4", "stroke-dasharray": "4 5" }, svg);
  const seg = el("line", { class: "in" }, svg);
  const y = el("circle", { r: 6, class: "mix" }, svg);
  const yl = el("text", { class: "lbl" }, svg);
  const l1 = el("text", { class: "lbl" }, svg), l2 = el("text", { class: "lbl" }, svg);
  const layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>θ = <output>0.60</output><input type="range" min="-0.5" max="1.5" step="0.01" value="0.6"></label>`;
  const range = ctl.querySelector("input"), out = ctl.querySelector("output");
  const ro = readout(container);
  let p1, p2;
  const draw = () => {
    const yy = [theta * x1[0] + (1 - theta) * x2[0], theta * x1[1] + (1 - theta) * x2[1]];
    const d = [x1[0] - x2[0], x1[1] - x2[1]];
    const a = toPx([x2[0] - 10 * d[0], x2[1] - 10 * d[1]]), b = toPx([x2[0] + 10 * d[0], x2[1] + 10 * d[1]]);
    line.setAttribute("x1", a[0]); line.setAttribute("y1", a[1]); line.setAttribute("x2", b[0]); line.setAttribute("y2", b[1]);
    const P1 = toPx(x1), P2 = toPx(x2), Y = toPx(yy);
    seg.setAttribute("x1", P1[0]); seg.setAttribute("y1", P1[1]); seg.setAttribute("x2", P2[0]); seg.setAttribute("y2", P2[1]);
    y.setAttribute("cx", Y[0]); y.setAttribute("cy", Y[1]);
    y.setAttribute("class", theta >= 0 && theta <= 1 ? "mix" : "out");
    y.style.fill = theta >= 0 && theta <= 1 ? "" : "var(--outside)";
    yl.setAttribute("x", Y[0] + 10); yl.setAttribute("y", Y[1] - 10); yl.textContent = "y";
    l1.setAttribute("x", P1[0] + 12); l1.setAttribute("y", P1[1] + 18); l1.textContent = "x₁";
    l2.setAttribute("x", P2[0] + 12); l2.setAttribute("y", P2[1] + 18); l2.textContent = "x₂";
    p1(); p2();
    out.textContent = theta.toFixed(2);
    const where = theta === 0.5 ? "exactly halfway" : theta > 1 ? "beyond x₁ (θ > 1)" : theta < 0 ? "behind x₂ (θ < 0)"
      : theta === 1 ? "at x₁" : theta === 0 ? "at x₂" : "on the segment";
    ro.textContent = `y = ${fmt(yy)}: ${where}`;
  };
  p1 = handle(svg, layer, () => x1, (v) => { x1 = v; draw(); }, "x1");
  p2 = handle(svg, layer, () => x2, (v) => { x2 = v; draw(); }, "x2");
  range.addEventListener("input", () => { theta = parseFloat(range.value); draw(); });
  draw();
}

// ---------------------------------------------------------------- convexity tester
const SETS = {
  disk: { name: "Disk ‖x‖ ≤ 3", convex: true, inside: ([x, y]) => x * x + y * y <= 9,
    path: () => circlePath([0, 0], 3) },
  annulus: { name: "Annulus 1.5 ≤ ‖x‖ ≤ 3", convex: false,
    inside: ([x, y]) => { const r = x * x + y * y; return r <= 9 && r >= 2.25; },
    path: () => circlePath([0, 0], 3) + circlePath([0, 0], 1.5) },
  halfplane: { name: "Halfplane x₁ + x₂ ≤ 1", convex: true, inside: ([x, y]) => x + y <= 1,
    path: () => polyPath([[-5, -5], [-5, 5], [-4, 5], [5, -4], [5, -5]]) },
  kidney: { name: "Kidney (disk minus a bite)", convex: false,
    inside: ([x, y]) => x * x + y * y <= 9 && (x - 2.6) ** 2 + y * y > 2.6,
    path: () => circlePath([0, 0], 3), bite: { c: [2.6, 0], r: Math.sqrt(2.6) } },
  hexagon: { name: "Hexagon", convex: true,
    inside: (p) => HEX.every((a, i) => cross(a, HEX[(i + 1) % 6], p) >= 0),
    path: () => polyPath(HEX) },
};
const HEX = Array.from({ length: 6 }, (_, k) => [3 * Math.cos((Math.PI / 3) * k), 3 * Math.sin((Math.PI / 3) * k)]);
const cross = (a, b, p) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);

function circlePath(c, r) {
  const [cx, cy] = toPx(c), R = (r / (2 * LIM)) * SIZE;
  return `M${cx - R},${cy} a${R},${R} 0 1,0 ${2 * R},0 a${R},${R} 0 1,0 ${-2 * R},0 Z `;
}
function polyPath(pts) { return "M" + pts.map((p) => toPx(p).join(",")).join(" L") + " Z "; }

function convexityTester(container, params) {
  const keys = (params.sets || Object.keys(SETS)).filter((k) => SETS[k]);
  let key = keys[0], pts = [], found = {};
  const ctl = controls(container);
  ctl.innerHTML = `<label>Set <select>${keys.map((k) => `<option value="${k}">${SETS[k].name}</option>`).join("")}</select></label>`;
  container.insertBefore(ctl, container.firstChild);
  const svg = board(container, "Click two points inside the set to draw the segment between them");
  const uid = Math.random().toString(36).slice(2);
  const defs = el("defs", {}, svg);
  const mask = el("mask", { id: `bite-${uid}` }, defs);
  el("rect", { x: 0, y: 0, width: SIZE, height: SIZE, fill: "#fff" }, mask);
  const maskBite = el("path", { fill: "#000" }, mask);
  const clip = el("clipPath", { id: `clip-${uid}` }, defs);
  const clipShape = el("path", {}, clip);
  const shape = el("path", { class: "set", "fill-rule": "evenodd" }, svg);
  const biteEdge = el("path", { fill: "none", stroke: "var(--ink)", "stroke-width": 1.5, "clip-path": `url(#clip-${uid})` }, svg);
  const segs = el("g", {}, svg), dots = el("g", {}, svg);
  const ro = readout(container);
  const select = ctl.querySelector("select");

  const draw = () => {
    const S = SETS[key];
    shape.setAttribute("d", S.path());
    if (S.bite) {
      const b = circlePath(S.bite.c, S.bite.r);
      maskBite.setAttribute("d", b); clipShape.setAttribute("d", S.path()); biteEdge.setAttribute("d", b);
      shape.setAttribute("mask", `url(#bite-${uid})`);
    } else {
      shape.removeAttribute("mask"); biteEdge.setAttribute("d", "");
    }
    segs.innerHTML = ""; dots.innerHTML = "";
    pts.forEach((p) => { const [x, y] = toPx(p); el("circle", { cx: x, cy: y, r: 5, class: "mix" }, dots); });
    if (pts.length === 2) {
      const N = 240; let runStart = 0, prev = null, leaves = false;
      const at = (t) => [pts[0][0] + t * (pts[1][0] - pts[0][0]), pts[0][1] + t * (pts[1][1] - pts[0][1])];
      for (let i = 0; i <= N; i++) {
        const inside = SETS[key].inside(at(i / N));
        if (!inside) leaves = true;
        if (prev !== null && (inside !== prev || i === N)) {
          const a = toPx(at(runStart / N)), b = toPx(at(i / N));
          el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: prev ? "in" : "out" }, segs);
          runStart = i;
        }
        prev = inside;
      }
      if (leaves) found[key] = true;
      ro.innerHTML = leaves
        ? `<span style="color:var(--outside)">The segment leaves the set, so this set is <b>not convex</b>.</span>`
        : `The segment stays inside. That's one pair; convexity needs <i>every</i> pair.`;
    } else {
      ro.textContent = pts.length ? "Now click a second point inside the set." : "Click a point inside the set.";
    }
  };
  svg.addEventListener("click", (e) => {
    const p = svgPoint(svg, e);
    if (!SETS[key].inside(p)) { ro.textContent = "That point isn't in the set. Pick points inside the shaded region."; return; }
    pts = pts.length >= 2 ? [p] : [...pts, p];
    draw();
  });
  select.addEventListener("change", () => { key = select.value; pts = []; draw(); });
  draw();
}

// ---------------------------------------------------------------- hull + convex combination
function hullOf(points) {
  const P = points.map((p, i) => [...p, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (P.length < 3) return P;
  const lower = [], upper = [];
  for (const p of P) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), p) <= 0) lower.pop(); lower.push(p); }
  for (const p of [...P].reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), p) <= 0) upper.pop(); upper.push(p); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function hull(container, params) {
  let pts = (params.points || [[-3, -1], [2, -2], [3, 2], [-1, 3]]).map((p) => [...p]);
  let w = pts.map(() => 1);
  const svg = board(container, "Points, their convex hull, and a convex combination of them");
  const poly = el("polygon", { class: "hull" }, svg);
  const mix = el("circle", { r: 7, class: "mix" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = pts.map((_, i) => `<label>weight on v${i + 1}: <output>0</output>
      <input type="range" min="0" max="1" step="0.01" value="1" data-i="${i}"></label>`).join("");
  const ro = readout(container);
  const places = [];
  const draw = () => {
    const H = hullOf(pts);
    poly.setAttribute("points", H.map((p) => toPx(p).join(",")).join(" "));
    const s = w.reduce((a, b) => a + b, 0) || 1;
    const theta = w.map((v) => v / s);
    const m = pts.reduce((acc, p, i) => [acc[0] + theta[i] * p[0], acc[1] + theta[i] * p[1]], [0, 0]);
    const [mx, my] = toPx(m); mix.setAttribute("cx", mx); mix.setAttribute("cy", my);
    labels.innerHTML = "";
    pts.forEach((p, i) => { const [x, y] = toPx(p); const t = el("text", { x: x + 12, y: y - 10, class: "lbl" }, labels); t.textContent = `v${i + 1}`; });
    ctl.querySelectorAll("output").forEach((o, i) => { o.textContent = `θ${i + 1} = ${theta[i].toFixed(2)}`; });
    places.forEach((f) => f());
    const vertices = new Set(H.map((h) => h[2]));
    const interior = pts.map((_, i) => i).filter((i) => !vertices.has(i)).map((i) => `v${i + 1}`);
    ro.textContent = `Σθᵢvᵢ = ${fmt(m)}` + (interior.length ? `. Not a vertex of the hull: ${interior.join(", ")}` : "");
  };
  pts.forEach((_, i) => places.push(handle(svg, layer, () => pts[i], (v) => { pts[i] = v; draw(); }, `v${i + 1}`)));
  ctl.addEventListener("input", (e) => { const i = +e.target.dataset.i; if (!Number.isNaN(i)) { w[i] = parseFloat(e.target.value); draw(); } });
  draw();
}

// ---------------------------------------------------------------- cone: θ1x1 + θ2x2 with θ ≥ 0
function cone(container, params) {
  let x1 = params.x1 || [3, 1], x2 = params.x2 || [1, 3], t1 = 1, t2 = 0.5;
  const svg = board(container, "The cone of points θ1·x1 + θ2·x2 with θ1, θ2 ≥ 0");
  const slice = el("polygon", { class: "hull" }, svg);
  const r1 = el("line", { class: "in" }, svg), r2 = el("line", { class: "in" }, svg);
  const a1 = el("line", { stroke: "var(--graphite)", "stroke-dasharray": "3 4" }, svg);
  const a2 = el("line", { stroke: "var(--graphite)", "stroke-dasharray": "3 4" }, svg);
  const pt = el("circle", { r: 7, class: "mix" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>θ₁ = <output>1.00</output><input type="range" min="0" max="2.5" step="0.01" value="1" data-k="1"></label>
    <label>θ₂ = <output>0.50</output><input type="range" min="0" max="2.5" step="0.01" value="0.5" data-k="2"></label>`;
  const ro = readout(container);
  const places = [];
  const R = 400; // far enough that the clipped parallelogram covers the whole slice in view, even near 180°
  const norm = (v) => Math.hypot(v[0], v[1]) || 1;
  const draw = () => {
    const u1 = [x1[0] / norm(x1), x1[1] / norm(x1)], u2 = [x2[0] / norm(x2), x2[1] / norm(x2)];
    const crossv = u1[0] * u2[1] - u1[1] * u2[0], dot = u1[0] * u2[0] + u1[1] * u2[1];
    let kind;
    if (Math.abs(crossv) < 0.02 && dot < 0) {  // opposite: a line through 0
      kind = "a line through 0";
      slice.setAttribute("points", "");
    } else if (Math.abs(crossv) < 0.02) {
      kind = "a ray from 0";
      slice.setAttribute("points", "");
    } else {
      kind = "a pie slice";
      const far = (u) => toPx([R * u[0], R * u[1]]);
      const mid = toPx([R * (u1[0] + u2[0]), R * (u1[1] + u2[1])]);
      slice.setAttribute("points", [toPx([0, 0]), far(u1), mid, far(u2)].map((p) => p.join(",")).join(" "));
    }
    const O = toPx([0, 0]);
    [[r1, u1], [r2, u2]].forEach(([ln, u]) => { const F = toPx([R * u[0], R * u[1]]);
      ln.setAttribute("x1", O[0]); ln.setAttribute("y1", O[1]); ln.setAttribute("x2", F[0]); ln.setAttribute("y2", F[1]); });
    const m = [t1 * x1[0] + t2 * x2[0], t1 * x1[1] + t2 * x2[1]];
    const A = toPx([t1 * x1[0], t1 * x1[1]]), M = toPx(m);
    a1.setAttribute("x1", A[0]); a1.setAttribute("y1", A[1]); a1.setAttribute("x2", M[0]); a1.setAttribute("y2", M[1]);
    a2.setAttribute("x1", O[0]); a2.setAttribute("y1", O[1]); a2.setAttribute("x2", A[0]); a2.setAttribute("y2", A[1]);
    pt.setAttribute("cx", M[0]); pt.setAttribute("cy", M[1]);
    labels.innerHTML = "";
    [[x1, "x₁"], [x2, "x₂"], [[0, 0], "0"]].forEach(([p, t]) => { const [x, y] = toPx(p);
      const n = el("text", { x: x + 12, y: y + 18, class: "lbl" }, labels); n.textContent = t; });
    ctl.querySelectorAll("output").forEach((o, i) => { o.textContent = (i ? t2 : t1).toFixed(2); });
    places.forEach((f) => f());
    const inView = Math.abs(m[0]) <= LIM && Math.abs(m[1]) <= LIM;
    ro.textContent = `θ₁x₁ + θ₂x₂ = ${fmt(m)}${inView ? "" : " (outside the view)"}. The set of all such points is ${kind}.`;
  };
  places.push(handle(svg, layer, () => x1, (v) => { x1 = v; draw(); }, "x1"));
  places.push(handle(svg, layer, () => x2, (v) => { x2 = v; draw(); }, "x2"));
  ctl.addEventListener("input", (e) => { const k = e.target.dataset.k; if (k === "1") t1 = +e.target.value; if (k === "2") t2 = +e.target.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- hyperplane a^T x = b, halfspace a^T x <= b
function clipHalfplane(poly, a, b) {  // Sutherland–Hodgman against a^T x <= b
  const out = [], f = (p) => a[0] * p[0] + a[1] * p[1] - b;
  poly.forEach((P, i) => {
    const Q = poly[(i + 1) % poly.length], fp = f(P), fq = f(Q);
    if (fp <= 0) out.push(P);
    if ((fp < 0 && fq > 0) || (fp > 0 && fq < 0)) {
      const t = fp / (fp - fq);
      out.push([P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])]);
    }
  });
  return out;
}

function hyperplane(container, params) {
  let a = params.a || [2, 1], b = params.b ?? 3, x = params.x || [-1, 3];
  const svg = board(container, "Hyperplane a^T x = b with normal vector a, and the halfspace a^T x <= b");
  const defs = el("defs", {}, svg);
  const mk = el("marker", { id: "hp-arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
  el("path", { d: "M0,0 L10,5 L0,10 Z", fill: "var(--ink)" }, mk);
  const half = el("polygon", { class: "hull" }, svg);
  const line = el("line", { stroke: "var(--inside)", "stroke-width": 2.5 }, svg);
  const avec = el("line", { stroke: "var(--ink)", "stroke-width": 2, "marker-end": "url(#hp-arrow)" }, svg);
  const diff = el("line", { stroke: "var(--graphite)", "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
  const x0dot = el("circle", { r: 5, fill: "var(--ink)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>b = <output>${b.toFixed(1)}</output><input type="range" min="-8" max="8" step="0.1" value="${b}"></label>`;
  const ro = readout(container);
  const places = [];
  const SQ = [[-LIM, -LIM], [LIM, -LIM], [LIM, LIM], [-LIM, LIM]];
  const draw = () => {
    const aa = a[0] * a[0] + a[1] * a[1];
    const x0 = [b * a[0] / aa, b * a[1] / aa];
    half.setAttribute("points", clipHalfplane(SQ, a, b).map((p) => toPx(p).join(",")).join(" "));
    const d = [-a[1], a[0]];  // direction along the line
    const P = toPx([x0[0] - 50 * d[0], x0[1] - 50 * d[1]]), Q = toPx([x0[0] + 50 * d[0], x0[1] + 50 * d[1]]);
    line.setAttribute("x1", P[0]); line.setAttribute("y1", P[1]); line.setAttribute("x2", Q[0]); line.setAttribute("y2", Q[1]);
    const O = toPx([0, 0]), A = toPx(a);
    avec.setAttribute("x1", O[0]); avec.setAttribute("y1", O[1]); avec.setAttribute("x2", A[0]); avec.setAttribute("y2", A[1]);
    const X0 = toPx(x0), X = toPx(x);
    x0dot.setAttribute("cx", X0[0]); x0dot.setAttribute("cy", X0[1]);
    diff.setAttribute("x1", X0[0]); diff.setAttribute("y1", X0[1]); diff.setAttribute("x2", X[0]); diff.setAttribute("y2", X[1]);
    labels.innerHTML = "";
    [[a, "a", 12, -10], [x0, "x₀", -26, 20], [x, "x", 12, -10]].forEach(([p, t, dx, dy]) => { const [u, v] = toPx(p);
      const n = el("text", { x: u + dx, y: v + dy, class: "lbl" }, labels); n.textContent = t; });
    places.forEach((f) => f());
    out.textContent = b.toFixed(1);
    const ax = a[0] * x[0] + a[1] * x[1];
    const v = [x[0] - x0[0], x[1] - x0[1]], nv = Math.hypot(...v);
    const ang = nv < 1e-9 ? null : Math.acos(Math.max(-1, Math.min(1, (a[0] * v[0] + a[1] * v[1]) / (Math.sqrt(aa) * nv)))) * 180 / Math.PI;
    const side = Math.abs(ax - b) < 0.05 ? "on the hyperplane" : ax < b ? "inside the halfspace (aᵀx < b)" : "outside (aᵀx > b)";
    ro.textContent = `aᵀx = ${ax.toFixed(2)}, b = ${b.toFixed(1)}: x is ${side}.` +
      (ang === null ? "" : ` Angle between x − x₀ and a: ${ang.toFixed(0)}° (${ang > 90.5 ? "obtuse" : ang < 89.5 ? "acute" : "right"}).`) +
      ` Distance from 0 to the line: ${(Math.abs(b) / Math.sqrt(aa)).toFixed(2)}.`;
  };
  const out = ctl.querySelector("output");
  places.push(handle(svg, layer, () => a, (v) => { if (Math.hypot(...v) > 0.3) { a = v; draw(); } }, "a"));
  places.push(handle(svg, layer, () => x, (v) => { x = v; draw(); }, "x"));
  ctl.querySelector("input").addEventListener("input", (e) => { b = +e.target.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- interior vs relative interior
function relint(container) {
  const SEG = [[-3, -1], [3, 2]], TRI = [[-3, -2], [3, -2], [0, 3]], PT = [1, 1];
  const sets = {
    segment: { name: "Segment in R² (affine dimension 1)" },
    triangle: { name: "Triangle in R² (affine dimension 2)" },
    point: { name: "Single point (affine dimension 0)" },
  };
  let key = "segment", x = [0, 0.5], r = 0.8;
  const ctl = controls(container);
  ctl.innerHTML = `<label>Set <select>${Object.entries(sets).map(([k, v]) => `<option value="${k}">${v.name}</option>`).join("")}</select></label>`;
  container.insertBefore(ctl, container.firstChild);
  const svg = board(container, "A set C, a point x in C, the ball B(x, r) and its intersection with the affine hull of C");
  const affLine = el("line", { stroke: "#9aa6b4", "stroke-dasharray": "4 5" }, svg);
  const shape = el("path", { class: "set" }, svg);
  const ball = el("circle", { fill: "rgba(22,33,58,.05)", stroke: "var(--ink)", "stroke-dasharray": "3 3" }, svg);
  const chord = el("line", { "stroke-width": 5, "stroke-linecap": "round" }, svg);
  const dot = el("circle", { r: 5, class: "mix" }, svg);
  const layer = el("g", {}, svg);
  const ctl2 = controls(container);
  ctl2.innerHTML = `<label>r = <output>0.80</output><input type="range" min="0.05" max="3" step="0.01" value="0.8"></label>`;
  const ro = readout(container);
  const u = (() => { const d = [SEG[1][0] - SEG[0][0], SEG[1][1] - SEG[0][1]], n = Math.hypot(...d); return [d[0] / n, d[1] / n]; })();
  const segLen = Math.hypot(SEG[1][0] - SEG[0][0], SEG[1][1] - SEG[0][1]);
  const along = (p) => (p[0] - SEG[0][0]) * u[0] + (p[1] - SEG[0][1]) * u[1];
  const edgeDist = (p) => Math.min(...TRI.map((a, i) => { const b = TRI[(i + 1) % 3];
    return cross(a, b, p) / Math.hypot(b[0] - a[0], b[1] - a[1]); }));  // >0 inside (counter-clockwise)
  const constrain = (p) => {
    if (key === "segment") { const t = Math.max(0, Math.min(segLen, along(p))); return [SEG[0][0] + t * u[0], SEG[0][1] + t * u[1]]; }
    if (key === "point") return [...PT];
    return edgeDist(p) >= 0 ? p : x;  // triangle: refuse moves outside C
  };
  const yn = (b) => b ? `<b style="color:var(--inside)">yes</b>` : `<b style="color:var(--outside)">no</b>`;
  let place;
  const draw = () => {
    const [px, py] = toPx(x), R = (r / (2 * LIM)) * SIZE;
    ball.setAttribute("cx", px); ball.setAttribute("cy", py); ball.setAttribute("r", R);
    dot.setAttribute("cx", px); dot.setAttribute("cy", py);
    let inC, relC, inRelint, affText;
    if (key === "segment") {
      const a = toPx([SEG[0][0] - 20 * u[0], SEG[0][1] - 20 * u[1]]), b = toPx([SEG[0][0] + 20 * u[0], SEG[0][1] + 20 * u[1]]);
      affLine.setAttribute("x1", a[0]); affLine.setAttribute("y1", a[1]); affLine.setAttribute("x2", b[0]); affLine.setAttribute("y2", b[1]);
      shape.setAttribute("d", `M${toPx(SEG[0]).join(",")} L${toPx(SEG[1]).join(",")}`);
      shape.setAttribute("style", "stroke-width:4");
      const t = along(x);
      relC = t - r >= -1e-9 && t + r <= segLen + 1e-9;
      inC = false;
      inRelint = t > 1e-6 && t < segLen - 1e-6;
      const c1 = toPx([x[0] - r * u[0], x[1] - r * u[1]]), c2 = toPx([x[0] + r * u[0], x[1] + r * u[1]]);
      chord.setAttribute("x1", c1[0]); chord.setAttribute("y1", c1[1]); chord.setAttribute("x2", c2[0]); chord.setAttribute("y2", c2[1]);
      chord.setAttribute("stroke", relC ? "var(--inside)" : "var(--outside)"); chord.style.display = "";
      affText = "aff C is the dashed line";
    } else if (key === "triangle") {
      affLine.setAttribute("x1", 0); affLine.setAttribute("x2", 0); affLine.setAttribute("y1", 0); affLine.setAttribute("y2", 0);
      shape.setAttribute("d", polyPath(TRI)); shape.setAttribute("style", "");
      inC = relC = edgeDist(x) >= r - 1e-9;
      inRelint = edgeDist(x) > 1e-6;
      chord.style.display = "none";
      ball.setAttribute("fill", inC ? "rgba(14,124,107,.18)" : "rgba(194,65,12,.15)");
      affText = "aff C is all of R², so B(x,r) ∩ aff C = B(x,r)";
    } else {
      affLine.setAttribute("x1", 0); affLine.setAttribute("x2", 0); affLine.setAttribute("y1", 0); affLine.setAttribute("y2", 0);
      shape.setAttribute("d", ""); inC = false; relC = true; inRelint = true;
      chord.style.display = "none";
      affText = "aff C = {x}, so B(x,r) ∩ aff C = {x}";
    }
    if (key !== "triangle") ball.setAttribute("fill", "rgba(22,33,58,.05)");
    place();
    ctl2.querySelector("output").textContent = r.toFixed(2);
    ro.innerHTML = `${affText}. &nbsp;B(x,r) ⊆ C: ${yn(inC)} &nbsp;·&nbsp; B(x,r) ∩ aff C ⊆ C: ${yn(relC)}
      <br>x is ${inRelint ? "" : "<b>not</b> "}in relint C${key === "triangle" ? (inRelint ? " (and in int C)" : "") : " · int C is empty"}.`;
  };
  place = handle(svg, layer, () => x, (v) => { x = constrain(v); draw(); }, "x");
  ctl.querySelector("select").addEventListener("change", (e) => {
    key = e.target.value; x = key === "segment" ? [0, 0.5] : key === "triangle" ? [0, 0] : [...PT]; draw(); });
  ctl2.querySelector("input").addEventListener("input", (e) => { r = +e.target.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- norm balls {x | ||x - xc||_p <= r}
const pnorm = (v, p) => p === Infinity ? Math.max(Math.abs(v[0]), Math.abs(v[1]))
  : (Math.abs(v[0]) ** p + Math.abs(v[1]) ** p) ** (1 / p);
function normBall(container, params) {
  let p = params.p ?? 2, r = params.r ?? 2.5, xc = params.xc || [0, 0];
  let x1 = params.x1 || [2.2, 0.4], x2 = params.x2 || [0.4, 2.2];
  const PS = [0.5, 1, 1.5, 2, 3, Infinity];
  const svg = board(container, "Norm ball {x : ||x - xc||_p <= r}, with two points and the segment between them");
  const ball = el("path", { class: "hull" }, svg);
  const seg = el("line", { "stroke-width": 2.5 }, svg);
  const cdot = el("circle", { r: 4, fill: "var(--ink)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>p = <select>${PS.map((q) => `<option value="${q}"${q === p ? " selected" : ""}>${q === Infinity ? "∞" : q}</option>`).join("")}</select></label>
    <label>radius r = <output>${r.toFixed(1)}</output><input type="range" min="0.5" max="4" step="0.1" value="${r}"></label>`;
  const ro = readout(container);
  const places = [];
  const name = () => (p === Infinity ? "∞" : String(p));
  const inside = (v) => pnorm([v[0] - xc[0], v[1] - xc[1]], p) <= r + 1e-9;
  const draw = () => {
    let d = "";
    for (let k = 0; k <= 720; k++) {          // boundary: r·u/||u||_p for unit directions u (corners at multiples of 45° included)
      const ang = (k / 720) * 2 * Math.PI, u = [Math.cos(ang), Math.sin(ang)], s = r / pnorm(u, p);
      const [px, py] = toPx([xc[0] + s * u[0], xc[1] + s * u[1]]);
      d += (k ? " L" : "M") + px.toFixed(1) + "," + py.toFixed(1);
    }
    ball.setAttribute("d", d + " Z");
    const A = toPx(x1), B = toPx(x2), C = toPx(xc);
    seg.setAttribute("x1", A[0]); seg.setAttribute("y1", A[1]); seg.setAttribute("x2", B[0]); seg.setAttribute("y2", B[1]);
    cdot.setAttribute("cx", C[0]); cdot.setAttribute("cy", C[1]);
    labels.innerHTML = "";
    [[x1, "x₁"], [x2, "x₂"], [xc, "center"]].forEach(([q, t]) => { const [u, v] = toPx(q);
      const n = el("text", { x: u + 12, y: v - 10, class: "lbl" }, labels); n.textContent = t; });
    places.forEach((f) => f());
    ctl.querySelector("output").textContent = r.toFixed(1);
    const n1 = pnorm([x1[0] - xc[0], x1[1] - xc[1]], p), n2 = pnorm([x2[0] - xc[0], x2[1] - xc[1]], p);
    let leaves = false;
    for (let k = 1; k < 200; k++) { const t = k / 200; if (!inside([t * x1[0] + (1 - t) * x2[0], t * x1[1] + (1 - t) * x2[1]])) { leaves = true; break; } }
    const both = n1 <= r + 1e-9 && n2 <= r + 1e-9;
    seg.setAttribute("stroke", both && leaves ? "var(--outside)" : "var(--ink)");
    ro.textContent = `‖x₁ − x_c‖_${name()} = ${n1.toFixed(2)}, ‖x₂ − x_c‖_${name()} = ${n2.toFixed(2)}, r = ${r.toFixed(1)}. `
      + (!both ? "Move both points into the ball to test convexity."
        : leaves ? "Both points are in the set but part of the segment is not: this set is NOT convex."
        : "Both points and the whole segment between them are in the ball.")
      + (p < 1 ? " (For p < 1 this formula is not a norm: the triangle inequality fails.)" : "");
  };
  places.push(handle(svg, layer, () => xc, (v) => { xc = v; draw(); }, "center x_c"));
  places.push(handle(svg, layer, () => x1, (v) => { x1 = v; draw(); }, "x₁"));
  places.push(handle(svg, layer, () => x2, (v) => { x2 = v; draw(); }, "x₂"));
  ctl.querySelector("select").addEventListener("change", (e) => { p = +e.target.value; draw(); });
  ctl.querySelector("input").addEventListener("input", (e) => { r = +e.target.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- ellipsoids {xc + A u | ||u||_2 <= 1}, A = P^{1/2}
function ellipsoid(container, params) {
  let s1 = params.s1 ?? 3, s2 = params.s2 ?? 1.5, deg = params.angle ?? 30, xc = params.xc || [0, 0], x = params.x || [2, 2];
  const svg = board(container, "Ellipsoid with center xc, semi-axes along the eigenvectors of P");
  const shape = el("path", { class: "hull" }, svg);
  const ax1 = el("line", { stroke: "var(--ink)", "stroke-width": 2 }, svg);
  const ax2 = el("line", { stroke: "var(--ink)", "stroke-width": 2, "stroke-dasharray": "6 4" }, svg);
  const cdot = el("circle", { r: 4, fill: "var(--ink)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>semi-axis 1 = √λ₁ = <output>${s1.toFixed(1)}</output><input data-k="s1" type="range" min="0" max="4.5" step="0.1" value="${s1}"></label>
    <label>semi-axis 2 = √λ₂ = <output>${s2.toFixed(1)}</output><input data-k="s2" type="range" min="0" max="4.5" step="0.1" value="${s2}"></label>
    <label>rotation = <output>${deg}°</output><input data-k="deg" type="range" min="0" max="180" step="1" value="${deg}"></label>`;
  const ro = readout(container);
  const places = [];
  const f2 = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  const draw = () => {
    const th = (deg * Math.PI) / 180, c = Math.cos(th), sn = Math.sin(th);
    const e1 = [c, sn], e2 = [-sn, c];
    // A = P^{1/2} = R diag(s1, s2) R^T, P = R diag(s1², s2²) R^T
    const A = [[s1 * c * c + s2 * sn * sn, (s1 - s2) * c * sn], [(s1 - s2) * c * sn, s1 * sn * sn + s2 * c * c]];
    const l1 = s1 * s1, l2 = s2 * s2;
    const P = [[l1 * c * c + l2 * sn * sn, (l1 - l2) * c * sn], [(l1 - l2) * c * sn, l1 * sn * sn + l2 * c * c]];
    let d = "";
    for (let k = 0; k <= 240; k++) {
      const a = (k / 240) * 2 * Math.PI, u = [Math.cos(a), Math.sin(a)];
      const [px, py] = toPx([xc[0] + A[0][0] * u[0] + A[0][1] * u[1], xc[1] + A[1][0] * u[0] + A[1][1] * u[1]]);
      d += (k ? " L" : "M") + px.toFixed(1) + "," + py.toFixed(1);
    }
    shape.setAttribute("d", d + " Z");
    const seg = (ln, e, s) => { const P1 = toPx([xc[0] - s * e[0], xc[1] - s * e[1]]), P2 = toPx([xc[0] + s * e[0], xc[1] + s * e[1]]);
      ln.setAttribute("x1", P1[0]); ln.setAttribute("y1", P1[1]); ln.setAttribute("x2", P2[0]); ln.setAttribute("y2", P2[1]); };
    seg(ax1, e1, s1); seg(ax2, e2, s2);
    const C = toPx(xc); cdot.setAttribute("cx", C[0]); cdot.setAttribute("cy", C[1]);
    labels.innerHTML = "";
    [[xc, "center", -58, 20], [x, "x", 12, -10]].forEach(([q, t, dx, dy]) => { const [u, v] = toPx(q);
      const n = el("text", { x: u + dx, y: v + dy, class: "lbl" }, labels); n.textContent = t; });
    places.forEach((f) => f());
    const outs = ctl.querySelectorAll("output");
    outs[0].textContent = s1.toFixed(1); outs[1].textContent = s2.toFixed(1); outs[2].textContent = `${deg}°`;
    const rank = (s1 > 0) + (s2 > 0);
    const Ptxt = `P = [${f2(P[0][0])} ${f2(P[0][1])}; ${f2(P[1][0])} ${f2(P[1][1])}], eigenvalues λ = ${f2(l1)}, ${f2(l2)}.`;
    if (rank === 2) {
      const det = P[0][0] * P[1][1] - P[0][1] * P[1][0], v = [x[0] - xc[0], x[1] - xc[1]];
      const q = (P[1][1] * v[0] * v[0] - 2 * P[0][1] * v[0] * v[1] + P[0][0] * v[1] * v[1]) / det;   // vᵀ P⁻¹ v
      ro.textContent = `${Ptxt} (x − x_c)ᵀP⁻¹(x − x_c) = ${q.toFixed(2)}: x is ${Math.abs(q - 1) < 0.02 ? "on the boundary" : q < 1 ? "inside" : "outside"}.`
        + (Math.abs(s1 - s2) < 0.05 ? " Equal semi-axes: this is a ball, P = r²I." : "");
    } else {
      ro.textContent = `${Ptxt} P is singular, so the formula with P⁻¹ no longer applies. The set {x_c + Au : ‖u‖₂ ≤ 1} is a `
        + (rank === 1 ? "line segment: a degenerate ellipsoid of affine dimension rank A = 1." : "single point: affine dimension rank A = 0.");
    }
  };
  places.push(handle(svg, layer, () => xc, (v) => { xc = v; draw(); }, "center x_c"));
  places.push(handle(svg, layer, () => x, (v) => { x = v; draw(); }, "x"));
  ctl.querySelectorAll("input").forEach((inp) => inp.addEventListener("input", (e) => {
    const k = e.target.dataset.k, v = +e.target.value;
    if (k === "s1") s1 = v; else if (k === "s2") s2 = v; else deg = v;
    draw();
  }));
  draw();
}

// ---------------------------------------------------------------- polyhedron = intersection of halfspaces a_jᵀx <= b_j
// Each halfspace is set by its boundary's closest point to the origin, p_j: a_j = p_j/‖p_j‖, b_j = ‖p_j‖.
function polyhedron(container, params) {
  const ring = (k, r, off) => Array.from({ length: k }, (_, j) => { const t = off + (2 * Math.PI * j) / k; return [r * Math.cos(t), r * Math.sin(t)]; });
  let feet = params.feet || ring(5, 2.4, Math.PI / 2), x = params.x || [1.5, 2.6];
  const svg = board(container, "Polyhedron: the intersection of halfspaces you can drag, add and remove");
  const poly = el("polygon", { class: "hull" }, svg);
  const lines = el("g", {}, svg), verts = el("g", {}, svg), labels = el("g", {}, svg);
  let layer = el("g", {}, svg);
  const xLayer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<button type="button" class="btn secondary" data-add>Add a halfspace</button>
    <button type="button" class="btn quiet" data-remove>Remove the last one</button>`;
  const ro = readout(container);
  const SQ = [[-LIM, -LIM], [LIM, -LIM], [LIM, LIM], [-LIM, LIM]];
  const hs = () => feet.map((p) => { const n = Math.hypot(p[0], p[1]); return { a: [p[0] / n, p[1] / n], b: n }; });
  let places = [];
  const xPlace = handle(svg, xLayer, () => x, (v) => { x = v; draw(); }, "test point x");
  const build = () => {
    layer.remove(); layer = el("g", {}, svg); svg.insertBefore(layer, xLayer);
    places = feet.map((_, j) => handle(svg, layer, () => feet[j], (v) => { if (Math.hypot(v[0], v[1]) > 0.4) { feet[j] = v; draw(); } }, `halfspace ${j + 1}`));
  };
  const draw = () => {
    const H = hs();
    let P = SQ;
    H.forEach(({ a, b }) => { P = clipHalfplane(P, a, b); });
    poly.setAttribute("points", P.map((q) => toPx(q).join(",")).join(" "));
    lines.innerHTML = ""; verts.innerHTML = ""; labels.innerHTML = "";
    H.forEach(({ a, b }, j) => {
      const f = [a[0] * b, a[1] * b], d = [-a[1], a[0]];
      const P1 = toPx([f[0] - 40 * d[0], f[1] - 40 * d[1]]), P2 = toPx([f[0] + 40 * d[0], f[1] + 40 * d[1]]);
      el("line", { x1: P1[0], y1: P1[1], x2: P2[0], y2: P2[1], stroke: "var(--graphite)", "stroke-width": 1, "stroke-dasharray": "4 4" }, lines);
      const [u, v] = toPx([f[0] + 0.45 * a[0], f[1] + 0.45 * a[1]]);
      const t = el("text", { x: u, y: v + 4, class: "lbl", "text-anchor": "middle" }, labels); t.textContent = `a${"₁₂₃₄₅₆₇₈₉"[j] || j + 1}`;
    });
    const onEdge = (q) => Math.abs(Math.abs(q[0]) - LIM) < 1e-6 || Math.abs(Math.abs(q[1]) - LIM) < 1e-6;
    const bounded = P.length > 0 && !P.some(onEdge);
    const corners = P.filter((q) => !onEdge(q));
    corners.forEach((q) => { const [u, v] = toPx(q); el("circle", { cx: u, cy: v, r: 3.5, fill: "var(--ink)" }, verts); });
    places.forEach((f) => f()); xPlace();
    const [u, v] = toPx(x); const tx = el("text", { x: u + 12, y: v - 10, class: "lbl" }, labels); tx.textContent = "x";
    const bad = H.map(({ a, b }, j) => (a[0] * x[0] + a[1] * x[1] > b + 1e-9 ? j + 1 : 0)).filter(Boolean);
    ro.textContent = `${H.length} inequalit${H.length === 1 ? "y" : "ies"} aⱼᵀx ≤ bⱼ, ${corners.length} vert${corners.length === 1 ? "ex" : "ices"}`
      + (bounded ? " (a bounded polyhedron: a polytope)." : " (unbounded: the set runs off the picture in some direction).")
      + (bad.length ? ` x violates inequalit${bad.length > 1 ? "ies" : "y"} ${bad.join(", ")}, so x is not in the polyhedron.` : " x satisfies every inequality, so x is in the polyhedron.");
  };
  ctl.querySelector("[data-add]").addEventListener("click", () => {
    if (feet.length >= 8) return;
    const t = Math.random() * 2 * Math.PI; feet.push([2 * Math.cos(t), 2 * Math.sin(t)]); build(); draw();
  });
  ctl.querySelector("[data-remove]").addEventListener("click", () => { if (feet.length > 1) { feet.pop(); build(); draw(); } });
  build(); draw();
}

// ---------------------------------------------------------------- 2x2 symmetric X = [[x, y], [y, z]]: the quadratic form vᵀXv
function psd2(container, params) {
  let x = params.x ?? 2, y = params.y ?? 1, z = params.z ?? 1.5;
  const svg = board(container, "The quadratic form v^T X v for a 2 by 2 symmetric matrix X: red directions make it negative");
  const neg = el("g", {}, svg);
  const curve = el("path", { fill: "none", stroke: "var(--inside)", "stroke-width": 2.5 }, svg);
  const eig = el("g", {}, svg), labels = el("g", {}, svg);
  const ctl = controls(container);
  const slider = (k, v) => `<label>${k} = <output>${v.toFixed(1)}</output><input data-k="${k}" type="range" min="-3" max="3" step="0.1" value="${v}"></label>`;
  ctl.innerHTML = slider("x", x) + slider("y", y) + slider("z", z);
  const ro = readout(container);
  const f2 = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  const draw = () => {
    const q = (a) => { const c = Math.cos(a), s = Math.sin(a); return x * c * c + 2 * y * c * s + z * s * s; };
    neg.innerHTML = "";
    let d = "", pen = false;
    const N = 720, R = LIM * 1.5, O = toPx([0, 0]);
    for (let k = 0; k <= N; k++) {
      const a = (k / N) * 2 * Math.PI, v = q(a);
      if (v < -1e-9 && k < N) {          // a thin red wedge for each direction with vᵀXv < 0
        const b = ((k + 1) / N) * 2 * Math.PI, P1 = toPx([R * Math.cos(a), R * Math.sin(a)]), P2 = toPx([R * Math.cos(b), R * Math.sin(b)]);
        el("polygon", { points: `${O.join(",")} ${P1.join(",")} ${P2.join(",")}`, fill: "var(--outside-wash)", stroke: "var(--outside-wash)" }, neg);
      }
      if (v > 1e-9) {                     // the curve vᵀXv = 1, where it fits in the picture
        const r = 1 / Math.sqrt(v);
        if (r < LIM * 1.4) { const P = toPx([r * Math.cos(a), r * Math.sin(a)]); d += (pen ? " L" : " M") + P[0].toFixed(1) + "," + P[1].toFixed(1); pen = true; }
        else pen = false;
      } else pen = false;
    }
    curve.setAttribute("d", d);
    // eigen-decomposition of the 2x2 symmetric matrix
    const tr = x + z, det = x * z - y * y, disc = Math.sqrt(Math.max(0, (x - z) * (x - z) / 4 + y * y));
    const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
    const v1 = Math.abs(y) > 1e-12 ? [l1 - z, y] : (x >= z ? [1, 0] : [0, 1]), n1 = Math.hypot(...v1);
    const e1 = [v1[0] / n1, v1[1] / n1], e2 = [-e1[1], e1[0]];
    eig.innerHTML = "";
    [[e1, l1], [e2, l2]].forEach(([e, l], i) => {
      const P1 = toPx([-LIM * 1.5 * e[0], -LIM * 1.5 * e[1]]), P2 = toPx([LIM * 1.5 * e[0], LIM * 1.5 * e[1]]);
      el("line", { x1: P1[0], y1: P1[1], x2: P2[0], y2: P2[1], stroke: "var(--graphite)", "stroke-width": 1, "stroke-dasharray": i ? "2 4" : "7 4" }, eig);
    });
    labels.innerHTML = "";
    const T = toPx([3.6 * e1[0], 3.6 * e1[1]]); const t = el("text", { x: T[0] + 6, y: T[1] - 6, class: "lbl" }, labels); t.textContent = "q₁";
    const T2 = toPx([3.6 * e2[0], 3.6 * e2[1]]); const t2 = el("text", { x: T2[0] + 6, y: T2[1] - 6, class: "lbl" }, labels); t2.textContent = "q₂";
    ctl.querySelectorAll("output").forEach((o, i) => { o.textContent = [x, y, z][i].toFixed(1); });
    const tol = 1e-9, ok = x >= -tol && z >= -tol && det >= -tol;
    const kind = l2 > tol ? "positive definite (X ≻ 0)" : l2 >= -tol ? "positive semidefinite but not definite (X ⪰ 0)"
      : l1 < -tol ? "negative definite" : l1 <= tol ? "negative semidefinite" : "indefinite";
    ro.textContent = `X = [${f2(x)} ${f2(y)}; ${f2(y)} ${f2(z)}]. Eigenvalues ${f2(l1)} and ${f2(l2)} (along q₁, q₂): X is ${kind}. `
      + `Book's test: x ≥ 0 ${x >= -tol ? "✓" : "✗"}, z ≥ 0 ${z >= -tol ? "✓" : "✗"}, xz − y² = ${f2(det)} ${det >= -tol ? "≥ 0 ✓" : "< 0 ✗"}, so X is ${ok ? "" : "not "}in S²₊. `
      + (l2 < -tol ? "Red directions v give vᵀXv < 0." : "The green curve is vᵀXv = 1.");
  };
  ctl.querySelectorAll("input").forEach((inp) => inp.addEventListener("input", (e) => {
    const v = +e.target.value; ({ x: () => (x = v), y: () => (y = v), z: () => (z = v) })[e.target.dataset.k](); draw();
  }));
  draw();
}

// ---------------------------------------------------------------- column picture: Ax = x1 a1 + x2 a2, aiming at b
function columns(container, params) {
  let a1 = params.a1 || [1, 1], a2 = params.a2 || [1, -1], b = params.b || [4, 2], x = params.x || [1, 1];
  const svg = board(container, "Column picture: x1 times column a1 plus x2 times column a2, compared with the target b");
  const defs = el("defs", {}, svg);
  const arrow = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  arrow("col-a1", "var(--e2)"); arrow("col-a2", "var(--e3)"); arrow("col-ax", "var(--ink)");
  const span = el("g", {}, svg);
  const v1 = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#col-a1)" }, svg);
  const v2 = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#col-a2)" }, svg);
  const ax = el("line", { stroke: "var(--ink)", "stroke-width": 1.5, "stroke-dasharray": "5 4", "marker-end": "url(#col-ax)" }, svg);
  const bdot = el("circle", { r: 15, fill: "none", stroke: "var(--outside)", "stroke-width": 3 }, svg);   // a ring around b's handle
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  const slider = (k, v) => `<label>${k} = <output>${v.toFixed(1)}</output><input data-k="${k}" type="range" min="-4" max="4" step="0.1" value="${v}"></label>`;
  ctl.innerHTML = slider("x₁", x[0]) + slider("x₂", x[1]);
  const ro = readout(container);
  const places = [];
  const line = (n, P, Q) => { const A = toPx(P), B = toPx(Q); n.setAttribute("x1", A[0]); n.setAttribute("y1", A[1]); n.setAttribute("x2", B[0]); n.setAttribute("y2", B[1]); };
  const f1 = (v) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  const draw = () => {
    const p1 = [x[0] * a1[0], x[0] * a1[1]], Axv = [p1[0] + x[1] * a2[0], p1[1] + x[1] * a2[1]];
    line(v1, [0, 0], p1); line(v2, p1, Axv); line(ax, [0, 0], Axv);
    const B = toPx(b); bdot.setAttribute("cx", B[0]); bdot.setAttribute("cy", B[1]);
    span.innerHTML = "";
    const det = a1[0] * a2[1] - a2[0] * a1[1];
    if (Math.abs(det) < 1e-6) {   // the columns lie on one line: Ax can only reach that line
      const d = Math.hypot(...a1) > 1e-9 ? a1 : a2, n = Math.hypot(...d) || 1;
      if (Math.hypot(...d) > 1e-9) line(el("line", { stroke: "var(--outside-wash)", "stroke-width": 10 }, span), [-20 * d[0] / n, -20 * d[1] / n], [20 * d[0] / n, 20 * d[1] / n]);
    }
    labels.innerHTML = "";
    [[a1, "a₁", "var(--e2)"], [a2, "a₂", "var(--e3)"], [b, "b", "var(--outside)"]].forEach(([q, t, c]) => { const [u, v] = toPx(q);
      const n = el("text", { x: u + 10, y: v - 10, class: "lbl", fill: c }, labels); n.textContent = t; });
    places.forEach((f) => f());
    const outs = ctl.querySelectorAll("output"); outs[0].textContent = x[0].toFixed(1); outs[1].textContent = x[1].toFixed(1);
    const miss = Math.hypot(Axv[0] - b[0], Axv[1] - b[1]);
    let msg = `A = [a₁ a₂] = [${f1(a1[0])} ${f1(a2[0])}; ${f1(a1[1])} ${f1(a2[1])}]. Ax = x₁a₁ + x₂a₂ = (${f1(Axv[0])}, ${f1(Axv[1])}); b = (${f1(b[0])}, ${f1(b[1])}). `;
    if (miss < 0.06) msg += "You've hit b: this x solves Ax = b. ";
    if (Math.abs(det) >= 1e-6) {
      const s1 = (b[0] * a2[1] - a2[0] * b[1]) / det, s2 = (a1[0] * b[1] - b[0] * a1[1]) / det;
      msg += miss < 0.06 ? "" : `Distance to b: ${f1(miss)}. Exactly one x solves it.`;
      ro.dataset.solution = `${s1},${s2}`;
    } else {
      const onLine = Math.abs(a1[0] * b[1] - a1[1] * b[0]) + Math.abs(a2[0] * b[1] - a2[1] * b[0]) < 1e-3 * (1 + Math.hypot(...b));
      msg += `The columns lie on one line (shaded), so Ax can only reach that line: ${onLine ? "b is on it, so infinitely many x solve Ax = b." : "b is off it, so no x solves Ax = b."}`;
      ro.dataset.solution = onLine ? "infinite" : "none";
    }
    ro.textContent = msg;
  };
  places.push(handle(svg, layer, () => a1, (v) => { a1 = v; draw(); }, "column a₁"));
  places.push(handle(svg, layer, () => a2, (v) => { a2 = v; draw(); }, "column a₂"));
  places.push(handle(svg, layer, () => b, (v) => { b = v; draw(); }, "target b"));
  ctl.querySelectorAll("input").forEach((inp) => inp.addEventListener("input", (e) => {
    const v = +e.target.value; if (e.target.dataset.k === "x₁") x[0] = v; else x[1] = v; draw();
  }));
  draw();
}

// ---------------------------------------------------------------- row-reduction workbench (exact fractions)
const gcd = (a, b) => { a = Math.abs(a); b = Math.abs(b); while (b) [a, b] = [b, a % b]; return a || 1; };
function frac(n, d = 1) { if (d < 0) { n = -n; d = -d; } const g = gcd(n, d); return { n: n / g, d: d / g }; }
const fadd = (a, b) => frac(a.n * b.d + b.n * a.d, a.d * b.d);
const fmul = (a, b) => frac(a.n * b.n, a.d * b.d);
const fzero = (a) => a.n === 0;
const fstr = (a) => (a.d === 1 ? `${a.n}` : `${a.n}/${a.d}`).replace("-", "−");
function fparse(t) {
  const m = String(t).trim().replace("−", "-").match(/^(-?\d+)(?:\s*\/\s*(\d+))?$/);
  if (!m || (m[2] && +m[2] === 0)) return null;
  return frac(+m[1], m[2] ? +m[2] : 1);
}
// Row-echelon checks on a matrix of fractions (the last column is the right-hand side when aug is true)
function echelon(M, aug) {
  const cols = M[0].length - (aug ? 1 : 0);
  const lead = M.map((r) => { const j = r.slice(0, cols).findIndex((x) => !fzero(x)); return j; });
  let ref = true, prev = -1, seenZero = false;
  lead.forEach((j) => {
    if (j === -1) { seenZero = true; return; }
    if (seenZero || j <= prev) ref = false;
    prev = j;
  });
  const rref = ref && lead.every((j, i) => j === -1 || (M[i][j].n === 1 && M[i][j].d === 1 && M.every((r, k) => k === i || fzero(r[j]))));
  return { ref, rref, lead };
}
function rowops(container, params) {
  const start = (params.m || [[1, 1, 1, 6], [0, 2, 5, -4], [2, 5, -1, 27]]).map((r) => r.map((v) => frac(v)));
  const aug = params.aug !== false;
  let M = start.map((r) => r.slice()), history = [];
  const rows = M.length, cols = M[0].length;
  const wrap = document.createElement("div"); wrap.className = "rowops"; container.appendChild(wrap);
  const table = document.createElement("table"); table.className = "rowops-matrix"; wrap.appendChild(table);
  const ctl = controls(container);
  const opts = (sel) => Array.from({ length: rows }, (_, i) => `<option value="${i}" ${i === sel ? "selected" : ""}>R${i + 1}</option>`).join("");
  ctl.innerHTML = `<div class="rowops-form">
      <label>Operation <select data-op><option value="add">Add c × Rj to Ri</option><option value="scale">Multiply Ri by c</option><option value="swap">Swap Ri and Rj</option></select></label>
      <label>Ri <select data-i>${opts(1)}</select></label>
      <label data-jwrap>Rj <select data-j>${opts(0)}</select></label>
      <label data-cwrap>c <input data-c type="text" value="-2" inputmode="text" size="5" aria-label="the number c, for example -2 or 1/3"></label>
      <button type="button" class="btn" data-apply>Apply</button>
      <button type="button" class="btn quiet" data-undo>Undo</button>
      <button type="button" class="btn quiet" data-reset>Start over</button>
    </div>`;
  const ro = readout(container);
  const $ = (q) => ctl.querySelector(q);
  const syncForm = () => { const op = $("[data-op]").value; $("[data-jwrap]").hidden = op === "scale"; $("[data-cwrap]").hidden = op === "swap"; };
  const draw = (msg = "") => {
    const { ref, rref, lead } = echelon(M, aug);
    table.innerHTML = M.map((r, i) => `<tr><th scope="row">R${i + 1}</th>${r.map((x, j) =>
      `<td class="${[j === lead[i] ? "pivot" : "", aug && j === cols - 1 ? "rhs" : ""].join(" ").trim()}">${fstr(x)}</td>`).join("")}</tr>`).join("");
    let status = `Row-echelon form: ${ref ? "yes" : "not yet"}. Reduced: ${rref ? "yes" : "not yet"}.`;
    if (ref) {
      const rankA = lead.filter((j) => j >= 0).length;
      const rankAb = M.filter((r, i) => lead[i] >= 0 || (aug && !fzero(r[cols - 1]))).length;
      status += aug ? ` Rank of A: ${rankA}; rank of [A | b]: ${rankAb}.` : ` ${rankA} pivot${rankA === 1 ? "" : "s"}, so the rank is ${rankA}.`;
    }
    if (ref && aug) {
      const bad = M.findIndex((r, i) => lead[i] === -1 && !fzero(r[cols - 1]));
      if (bad >= 0) status += ` Row R${bad + 1} says 0 = ${fstr(M[bad][cols - 1])}: no solution.`;
      else if (rref) {
        const n = cols - 1, piv = lead.filter((j) => j >= 0), free = Array.from({ length: n }, (_, j) => j).filter((j) => !piv.includes(j));
        status += free.length
          ? ` Free variable${free.length > 1 ? "s" : ""}: ${free.map((j) => `x${j + 1}`).join(", ")}, so there are infinitely many solutions.`
          : ` Solution: ${piv.map((j, i) => `x${j + 1} = ${fstr(M[i][n])}`).join(", ")}.`;
      }
    }
    ro.textContent = (msg ? msg + " " : "") + status;
    ro.dataset.state = rref ? "rref" : ref ? "ref" : "none";
    $("[data-undo]").disabled = !history.length;
  };
  const apply = () => {
    const op = $("[data-op]").value, i = +$("[data-i]").value, j = +$("[data-j]").value, c = fparse($("[data-c]").value);
    if (op !== "scale" && i === j) return draw("Pick two different rows.");
    if (op !== "swap" && !c) return draw("Type c as a whole number or a fraction like -1/2.");
    if (op === "scale" && fzero(c)) return draw("Multiplying a row by 0 would lose an equation: not allowed.");
    history.push(M.map((r) => r.slice()));
    if (op === "swap") [M[i], M[j]] = [M[j], M[i]];
    else if (op === "scale") M[i] = M[i].map((x) => fmul(x, c));
    else M[i] = M[i].map((x, k) => fadd(x, fmul(c, M[j][k])));
    const what = op === "swap" ? `Swapped R${i + 1} and R${j + 1}.` : op === "scale" ? `R${i + 1} ← ${fstr(c)} · R${i + 1}.` : `R${i + 1} ← R${i + 1} + (${fstr(c)}) · R${j + 1}.`;
    draw(what);
  };
  $("[data-op]").addEventListener("change", syncForm);
  $("[data-apply]").addEventListener("click", apply);
  $("[data-c]").addEventListener("keydown", (e) => { if (e.key === "Enter") apply(); });
  $("[data-undo]").addEventListener("click", () => { if (history.length) { M = history.pop(); draw("Undone."); } });
  $("[data-reset]").addEventListener("click", () => { M = start.map((r) => r.slice()); history = []; draw("Back to the start."); });
  syncForm(); draw();
}

// ---------------------------------------------------------------- span and linear independence in the plane
function span2(container, params) {
  let v1 = params.v1 || [1, 2], v2 = params.v2 || [3, 1], v3 = params.v3 || [5, 5];
  const svg = board(container, "Three vectors in the plane: the span of v1 and v2, and v3 written as a combination of them");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("sp-1", "var(--e2)"); mk("sp-2", "var(--e3)"); mk("sp-3", "var(--outside)");
  const plane = el("rect", { x: 0, y: 0, width: SIZE, height: SIZE, fill: "var(--inside-wash)", opacity: 0.55 }, svg);
  const lineSpan = el("line", { stroke: "var(--inside-wash)", "stroke-width": 14, "stroke-linecap": "round" }, svg);
  const g1 = el("line", { stroke: "var(--e2)", "stroke-width": 1.5, "stroke-dasharray": "4 4", opacity: 0.8 }, svg);
  const g2 = el("line", { stroke: "var(--e3)", "stroke-width": 1.5, "stroke-dasharray": "4 4", opacity: 0.8 }, svg);
  const a1 = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#sp-1)" }, svg);
  const a2 = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#sp-2)" }, svg);
  const a3 = el("line", { stroke: "var(--outside)", "stroke-width": 3, "marker-end": "url(#sp-3)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ro = readout(container);
  const places = [];
  const seg = (n, P, Q) => { const A = toPx(P), B = toPx(Q); n.setAttribute("x1", A[0]); n.setAttribute("y1", A[1]); n.setAttribute("x2", B[0]); n.setAttribute("y2", B[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return (Math.abs(r) < 0.005 ? 0 : r).toFixed(2).replace("-", "−"); };
  const draw = () => {
    seg(a1, [0, 0], v1); seg(a2, [0, 0], v2); seg(a3, [0, 0], v3);
    const det = v1[0] * v2[1] - v2[0] * v1[1];
    const indep = Math.abs(det) > 0.05 * Math.max(1, Math.hypot(...v1) * Math.hypot(...v2));
    plane.setAttribute("display", indep ? "inline" : "none");
    lineSpan.setAttribute("display", indep ? "none" : "inline");
    labels.innerHTML = "";
    [[v1, "v₁", "var(--e2)"], [v2, "v₂", "var(--e3)"], [v3, "v₃", "var(--outside)"]].forEach(([q, t, c]) => { const [u, v] = toPx(q);
      const n = el("text", { x: u + 10, y: v - 10, class: "lbl", fill: c }, labels); n.textContent = t; });
    places.forEach((fn) => fn());
    if (indep) {
      const a = (v3[0] * v2[1] - v2[0] * v3[1]) / det, b = (v1[0] * v3[1] - v3[0] * v1[1]) / det;
      const p = [a * v1[0], a * v1[1]];
      seg(g1, [0, 0], p); seg(g2, p, v3);
      g1.setAttribute("display", "inline"); g2.setAttribute("display", "inline");
      ro.textContent = `v₁ and v₂ are linearly independent, so together they span the whole plane (shaded). `
        + `v₃ = ${f(a)}·v₁ + ${f(b)}·v₂ (dashed path), so {v₁, v₂, v₃} is dependent: three vectors in the plane always are.`;
      ro.dataset.coeffs = `${a},${b}`;
    } else {
      g1.setAttribute("display", "none"); g2.setAttribute("display", "none");
      const d = Math.hypot(...v1) > 1e-9 ? v1 : v2, n = Math.hypot(...d) || 1;
      seg(lineSpan, [-20 * d[0] / n, -20 * d[1] / n], [20 * d[0] / n, 20 * d[1] / n]);
      const onLine = Math.abs(d[0] * v3[1] - d[1] * v3[0]) < 0.05 * Math.max(1, n * Math.hypot(...v3));
      ro.textContent = `v₁ and v₂ point along the same line, so they are linearly dependent and only span that line (shaded). `
        + (onLine ? "v₃ is on it, so it is a combination of them." : "v₃ is off the line, so it is not a combination of v₁ and v₂.");
      ro.dataset.coeffs = "";
    }
  };
  places.push(handle(svg, layer, () => v1, (v) => { v1 = v; draw(); }, "v₁"));
  places.push(handle(svg, layer, () => v2, (v) => { v2 = v; draw(); }, "v₂"));
  places.push(handle(svg, layer, () => v3, (v) => { v3 = v; draw(); }, "v₃"));
  draw();
}

// ---------------------------------------------------------------- linmap2: a linear map R² → R² from the images of e1, e2
function linmap2(container, params) {
  const A = params.m || [[2, -1], [1, 3]];
  let c1 = [A[0][0], A[1][0]], c2 = [A[0][1], A[1][1]], x = params.x || [1, 1];
  const snap = (v) => v.map((t) => Math.round(t * 2) / 2);
  const svg = board(container, "A linear map of the plane: drag where e1 and e2 go; the grid, the shaded unit square and the point x move with them");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("lm-1", "var(--e2)"); mk("lm-2", "var(--e3)"); mk("lm-3", "var(--inside)");
  const gridT = el("g", { stroke: "var(--accent, var(--e2))", "stroke-width": 1, opacity: 0.28 }, svg);
  const square = el("polygon", { fill: "var(--inside-wash)", stroke: "var(--accent, var(--e2))", "stroke-width": 1.5, opacity: 0.8 }, svg);
  const image = el("line", { stroke: "var(--inside-wash)", "stroke-width": 12, "stroke-linecap": "round" }, svg);
  const kernel = el("line", { stroke: "var(--outside)", "stroke-width": 2, "stroke-dasharray": "6 5" }, svg);
  const a1 = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#lm-1)" }, svg);
  const a2 = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#lm-2)" }, svg);
  const ax = el("line", { stroke: "var(--inside)", "stroke-width": 3, "marker-end": "url(#lm-3)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ro = readout(container);
  const places = [];
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const map = (p) => [c1[0] * p[0] + c2[0] * p[1], c1[1] * p[0] + c2[1] * p[1]];
  const longLine = (n, d) => { const L = Math.hypot(...d) || 1; seg(n, [-20 * d[0] / L, -20 * d[1] / L], [20 * d[0] / L, 20 * d[1] / L]); };
  const draw = () => {
    gridT.innerHTML = "";
    for (let i = -4; i <= 4; i++) {
      seg(el("line", {}, gridT), map([i, -6]), map([i, 6]));
      seg(el("line", {}, gridT), map([-6, i]), map([6, i]));
    }
    square.setAttribute("points", [[0, 0], [1, 0], [1, 1], [0, 1]].map((p) => toPx(map(p)).join(",")).join(" "));
    seg(a1, [0, 0], c1); seg(a2, [0, 0], c2); seg(ax, [0, 0], map(x));
    labels.innerHTML = "";
    [[c1, "Ae₁", "var(--e2)"], [c2, "Ae₂", "var(--e3)"], [map(x), "Ax", "var(--inside)"], [x, "x", "var(--ink)"]].forEach(([q, t, c]) => {
      const [u, v] = toPx(q); const n = el("text", { x: u + 10, y: v - 10, class: "lbl", fill: c }, labels); n.textContent = t; });
    places.forEach((fn) => fn());
    const det = c1[0] * c2[1] - c2[0] * c1[1];
    const zero = (v) => Math.hypot(...v) < 1e-9;
    const rank = Math.abs(det) > 1e-9 ? 2 : zero(c1) && zero(c2) ? 0 : 1;
    image.setAttribute("display", rank === 1 ? "inline" : "none");
    kernel.setAttribute("display", rank === 1 ? "inline" : "none");
    let what;
    if (rank === 2) what = "The columns are independent: rank 2. The image is the whole plane and the kernel is just {0}, so the map is bijective.";
    else if (rank === 0) what = "Both columns are 0: rank 0. Everything maps to 0; the kernel is the whole plane.";
    else {
      const col = zero(c1) ? c2 : c1;
      const row = Math.hypot(c1[0], c2[0]) > 1e-9 ? [c1[0], c2[0]] : [c1[1], c2[1]];
      longLine(image, col); longLine(kernel, [-row[1], row[0]]);
      what = `The columns are dependent: rank 1. The image is the shaded line through Ae₁ and Ae₂, and the kernel is the dashed line `
        + `through (${f(-row[1])}, ${f(row[0])}): every x on it maps to 0. 1 + 1 = 2 = dim of the domain.`;
    }
    ro.textContent = `A = [${f(c1[0])} ${f(c2[0])}; ${f(c1[1])} ${f(c2[1])}]. x = (${f(x[0])}, ${f(x[1])}) maps to Ax = (${f(map(x)[0])}, ${f(map(x)[1])}) `
      + `= ${f(x[0])}·Ae₁ + ${f(x[1])}·Ae₂. ${what}`;
    ro.dataset.rank = rank;
  };
  places.push(handle(svg, layer, () => c1, (v) => { c1 = snap(v); draw(); }, "Ae₁", { step: 0.5 }));
  places.push(handle(svg, layer, () => c2, (v) => { c2 = snap(v); draw(); }, "Ae₂", { step: 0.5 }));
  places.push(handle(svg, layer, () => x, (v) => { x = snap(v); draw(); }, "x", { step: 0.5 }));
  draw();
}

// ---------------------------------------------------------------- inner products <x, y> = x^T A y on the plane
function inner2(container, params) {
  const A0 = params.a || [[1, 0], [0, 1]];
  let a = A0[0][0], b = A0[0][1], c = A0[1][1];
  let x = params.x || [1, 1], y = params.y || [-1, 1];
  const snap = (v) => v.map((t) => Math.round(t * 2) / 2);
  const Z = 2, P = (q) => toPx([q[0] * Z, q[1] * Z]);   // zoomed in: the board shows [-2.5, 2.5]², grid lines every 0.5
  const svg = board(container, "Two vectors x and y with the inner product x^T A y; the solid curve is its unit circle, the dashed circle is the unit circle of the dot product");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("ip-x", "var(--e2)"); mk("ip-y", "var(--e3)");
  const O = P([0, 0]), R1 = P([1, 0])[0] - O[0];
  el("circle", { cx: O[0], cy: O[1], r: R1, fill: "none", stroke: "var(--graphite)", "stroke-width": 1.2, "stroke-dasharray": "4 4" }, svg);
  const unit = el("path", { fill: "var(--inside-wash)", "fill-opacity": 0.7, stroke: "var(--inside)", "stroke-width": 2.5 }, svg);
  const witness = el("line", { stroke: "var(--outside)", "stroke-width": 2, "stroke-dasharray": "6 5" }, svg);
  const ax = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#ip-x)" }, svg);
  const ay = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#ip-y)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  const slider = (k, label, v) => `<label>${label} = <output>${v}</output><input data-k="${k}" type="range" min="-3" max="4" step="0.5" value="${v}"></label>`;
  ctl.innerHTML = slider("a", "a₁₁", a) + slider("b", "a₁₂ = a₂₁", b) + slider("c", "a₂₂", c);
  const ro = readout(container);
  const places = [];
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const seg = (n, A1, A2) => { const S = P(A1), T = P(A2); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const ip = (u, v) => u[0] * (a * v[0] + b * v[1]) + u[1] * (b * v[0] + c * v[1]);
  const deg = (u, v, g) => { const q = g(u, v) / Math.sqrt(g(u, u) * g(v, v)); return Math.acos(Math.max(-1, Math.min(1, q))) * 180 / Math.PI; };
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1];
  const draw = () => {
    let d = "", pen = false;
    for (let k = 0; k <= 720; k++) {                 // the curve <v, v> = 1, where it fits in the picture
      const t = (k / 720) * 2 * Math.PI, u = [Math.cos(t), Math.sin(t)], q = ip(u, u);
      if (q > 1e-9 && 1 / Math.sqrt(q) < (LIM * 1.4) / Z) {
        const Q = P([u[0] / Math.sqrt(q), u[1] / Math.sqrt(q)]); d += (pen ? " L" : " M") + Q[0].toFixed(1) + "," + Q[1].toFixed(1); pen = true;
      } else pen = false;
    }
    const pd = a > 0 && a * c - b * b > 0;
    unit.setAttribute("d", d + (pd ? " Z" : ""));
    unit.setAttribute("fill-opacity", pd ? 0.7 : 0);
    seg(ax, [0, 0], x); seg(ay, [0, 0], y);
    labels.innerHTML = "";
    [[x, "x", "var(--e2)"], [y, "y", "var(--e3)"]].forEach(([q, t, col]) => {
      const [u, v] = P(q); const n = el("text", { x: u + 10, y: v - 10, class: "lbl", fill: col }, labels); n.textContent = t; });
    places.forEach((fn) => fn());
    ctl.querySelectorAll("output").forEach((o, i) => { o.textContent = f([a, b, c][i]); });
    let text = `A = [${f(a)} ${f(b)}; ${f(b)} ${f(c)}]. `;
    if (!pd) {
      // a nonzero v with <v, v> <= 0: e1 if a <= 0, else v = (-b, a), for which <v, v> = a(ac - b²) <= 0
      const v = a <= 0 ? [1, 0] : [-b, a], q = ip(v, v), L = Math.hypot(...v);
      seg(witness, [-LIM * 2 * v[0] / L, -LIM * 2 * v[1] / L], [LIM * 2 * v[0] / L, LIM * 2 * v[1] / L]);
      witness.setAttribute("display", "inline");
      text += `Not positive definite: v = (${f(v[0])}, ${f(v[1])}) is not 0 but ⟨v, v⟩ = ${f(q)} ≤ 0 (dashed line). `
        + `So xᵀAy is not an inner product, and lengths and angles are not defined.`;
      ro.dataset.pd = "false"; ro.dataset.angle = ""; ro.dataset.orth = "";
    } else {
      witness.setAttribute("display", "none");
      const zero = (v) => v[0] === 0 && v[1] === 0, g = ip(x, y);
      text += `⟨x, y⟩ = ${f(g)}, ‖x‖ = ${f(Math.sqrt(ip(x, x)))}, ‖y‖ = ${f(Math.sqrt(ip(y, y)))}. `;
      if (zero(x) || zero(y)) { text += "One vector is 0: it is orthogonal to everything, and the angle is not defined."; ro.dataset.angle = ""; }
      else {
        const w = deg(x, y, ip);
        text += `Angle ${f(w)}°` + (Math.abs(g) < 1e-9 ? ": x ⊥ y, orthogonal for this inner product." : ".")
          + ` With the dot product: ${f(deg(x, y, dot))}°` + (Math.abs(dot(x, y)) < 1e-9 ? " (orthogonal)." : ".");
        ro.dataset.angle = f(w);
      }
      ro.dataset.pd = "true"; ro.dataset.orth = String(Math.abs(g) < 1e-9);
    }
    ro.textContent = text;
  };
  const zoomed = (get) => ({ step: 0.5 * Z, show: get });     // one arrow key = one half-unit snap
  places.push(handle(svg, layer, () => [x[0] * Z, x[1] * Z], (v) => { x = snap([v[0] / Z, v[1] / Z]); draw(); }, "x", zoomed(() => x)));
  places.push(handle(svg, layer, () => [y[0] * Z, y[1] * Z], (v) => { y = snap([v[0] / Z, v[1] / Z]); draw(); }, "y", zoomed(() => y)));
  ctl.querySelectorAll("input").forEach((inp) => inp.addEventListener("input", (e) => {
    const v = +e.target.value; ({ a: () => (a = v), b: () => (b = v), c: () => (c = v) })[e.target.dataset.k](); draw();
  }));
  draw();
}

// ---------------------------------------------------------------- inner product of functions on [-π, π]
const FNS = { "1": () => 1, "x": (t) => t, "x²": (t) => t * t, "sin x": Math.sin, "cos x": Math.cos,
  "sin 2x": (t) => Math.sin(2 * t), "cos 2x": (t) => Math.cos(2 * t) };
function fninner(container, params) {
  let u = params.u in FNS ? params.u : "sin x", v = params.v in FNS ? params.v : "cos x";
  const svg = board(container, "The product u(x)v(x) on [−π, π]: area above the axis counts as positive, below as negative; the total is the inner product");
  const SX = 4.6 / Math.PI;                         // x = ±π sits at ±4.6 on the board
  const pos = el("path", { fill: "var(--inside-wash)", stroke: "none" }, svg);
  const neg = el("path", { fill: "var(--outside-wash)", stroke: "none" }, svg);
  const curve = el("path", { fill: "none", stroke: "var(--ink)", "stroke-width": 2.5 }, svg);
  const labels = el("g", {}, svg);
  [[-Math.PI, "−π"], [Math.PI, "π"]].forEach(([t, s]) => { const [px, py] = toPx([t * SX, 0]);
    el("line", { x1: px, y1: py - 6, x2: px, y2: py + 6, stroke: "var(--ink)", "stroke-width": 1.5 }, labels);
    const n = el("text", { x: px - 8, y: py + 22, class: "lbl" }, labels); n.textContent = s; });
  const ctl = controls(container);
  const sel = (k, cur) => `<label>${k}(x) = <select data-k="${k}">${Object.keys(FNS).map((n) => `<option${n === cur ? " selected" : ""}>${n}</option>`).join("")}</select></label>`;
  ctl.innerHTML = sel("u", u) + sel("v", v);
  const ro = readout(container);
  const N = 2000, h = (2 * Math.PI) / N;
  const draw = () => {
    const p = (t) => FNS[u](t) * FNS[v](t);
    let top = 0; for (let k = 0; k <= N; k++) top = Math.max(top, Math.abs(p(-Math.PI + k * h)));
    const SY = top > 0 ? 4 / top : 1;
    let dc = "", dp = "", dn = "";
    const base = (t) => toPx([t * SX, 0]);
    for (let k = 0; k <= N; k += 4) {
      const t = -Math.PI + k * h, val = p(t), P = toPx([t * SX, val * SY]);
      dc += (k ? " L" : "M") + P[0].toFixed(1) + "," + P[1].toFixed(1);
      const Pp = toPx([t * SX, Math.max(val, 0) * SY]), Pn = toPx([t * SX, Math.min(val, 0) * SY]);
      dp += (k ? " L" : "M" + base(t).join(",") + " L") + Pp[0].toFixed(1) + "," + Pp[1].toFixed(1);
      dn += (k ? " L" : "M" + base(t).join(",") + " L") + Pn[0].toFixed(1) + "," + Pn[1].toFixed(1);
    }
    const end = base(Math.PI).join(",");
    curve.setAttribute("d", dc); pos.setAttribute("d", dp + " L" + end + " Z"); neg.setAttribute("d", dn + " L" + end + " Z");
    let s = p(-Math.PI) + p(Math.PI);                 // Simpson's rule
    for (let k = 1; k < N; k++) s += (k % 2 ? 4 : 2) * p(-Math.PI + k * h);
    const I = (s * h) / 3, zero = Math.abs(I) < 1e-6;
    ro.dataset.value = zero ? "0" : I.toFixed(4);
    ro.textContent = `⟨u, v⟩ = ∫ from −π to π of (${u})·(${v}) dx ${zero ? "= 0" : "≈ " + I.toFixed(3).replace("-", "−")}. `
      + (zero ? "The positive and negative areas cancel: u and v are orthogonal on [−π, π]."
        : "The areas don't cancel, so u and v are not orthogonal on [−π, π].")
      + ` (The curve is scaled to fit; the largest |u·v| is ${top.toFixed(2)}.)`;
  };
  ctl.querySelectorAll("select").forEach((sl) => sl.addEventListener("change", (e) => {
    if (e.target.dataset.k === "u") u = e.target.value; else v = e.target.value; draw(); }));
  draw();
}

// ---------------------------------------------------------------- orthogonal projection of x onto the line spanned by b
function proj2(container, params) {
  let b = params.b || [3, 1], x = params.x || [1, 3], t = params.t ?? 1;
  const snap = (v) => v.map((s) => Math.round(s * 2) / 2);
  const svg = board(container, "Projecting x onto the line spanned by b: the projection, the residual at a right angle, and a trial point t·b on the line");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("pj-b", "var(--e3)"); mk("pj-x", "var(--e2)");
  const line = el("line", { stroke: "var(--inside)", "stroke-width": 3, opacity: 0.45 }, svg);
  const trialSeg = el("line", { stroke: "var(--graphite)", "stroke-width": 1.5, "stroke-dasharray": "2 4" }, svg);
  const resid = el("line", { stroke: "var(--outside)", "stroke-width": 2.5, "stroke-dasharray": "6 5" }, svg);
  const corner = el("path", { fill: "none", stroke: "var(--outside)", "stroke-width": 1.5 }, svg);
  const ab = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#pj-b)" }, svg);
  const axv = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#pj-x)" }, svg);
  const trial = el("circle", { r: 5, fill: "var(--sheet)", stroke: "var(--graphite)", "stroke-width": 2 }, svg);
  const proj = el("circle", { r: 6, fill: "var(--inside)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>trial point t·b, t = <output>${t}</output><input type="range" min="-2" max="3" step="0.1" value="${t}"></label>`;
  const ro = readout(container);
  const places = [];
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1];
  const draw = () => {
    seg(ab, [0, 0], b); seg(axv, [0, 0], x);
    labels.innerHTML = "";
    const lab = (q, s, c) => { const [u, v] = toPx(q); const n = el("text", { x: u + 10, y: v - 10, class: "lbl", fill: c }, labels); n.textContent = s; };
    lab(b, "b", "var(--e3)"); lab(x, "x", "var(--e2)");
    places.forEach((fn) => fn());
    ctl.querySelector("output").textContent = f(t);
    const bb = dot(b, b);
    const shown = bb > 1e-12 ? "inline" : "none";
    [line, trialSeg, resid, corner, trial, proj].forEach((n) => n.setAttribute("display", shown));
    if (bb < 1e-12) {
      ro.textContent = "b = 0 spans only {0}, which is not a line. Drag b away from the origin.";
      ro.dataset.lambda = ""; ro.dataset.proj = ""; ro.dataset.dist = "";
      return;
    }
    const L = Math.sqrt(bb), d = [b[0] / L, b[1] / L];
    seg(line, [-20 * d[0], -20 * d[1]], [20 * d[0], 20 * d[1]]);
    const lam = dot(x, b) / bb, p = [lam * b[0], lam * b[1]], r = [x[0] - p[0], x[1] - p[1]];
    const dist = Math.hypot(...r), tp = [t * b[0], t * b[1]], tdist = Math.hypot(x[0] - tp[0], x[1] - tp[1]);
    seg(resid, p, x); seg(trialSeg, tp, x);
    const P = toPx(p); proj.setAttribute("cx", P[0]); proj.setAttribute("cy", P[1]);
    const T = toPx(tp); trial.setAttribute("cx", T[0]); trial.setAttribute("cy", T[1]);
    if (dist > 0.3) {                                     // a small square in the corner between the line and the residual
      const s = 0.3, n = [r[0] / dist, r[1] / dist], dir = dot(d, [0 - p[0], 0 - p[1]]) > 0 || Math.hypot(...p) < 1e-9 ? d : [-d[0], -d[1]];
      const A = toPx([p[0] + s * dir[0], p[1] + s * dir[1]]), C = toPx([p[0] + s * dir[0] + s * n[0], p[1] + s * dir[1] + s * n[1]]), D = toPx([p[0] + s * n[0], p[1] + s * n[1]]);
      corner.setAttribute("d", `M${A.join(",")} L${C.join(",")} L${D.join(",")}`);
    } else corner.setAttribute("d", "");
    const at = Math.abs(t - lam) < 0.05;
    ro.textContent = `λ = ⟨x, b⟩ / ⟨b, b⟩ = ${f(dot(x, b))} / ${f(bb)} = ${f(lam)}, so the projection is λb = (${f(p[0])}, ${f(p[1])}) (filled dot). `
      + (dist < 1e-9 ? "x is on the line, so it is its own projection: the residual is 0. "
        : `The residual x − λb = (${f(r[0])}, ${f(r[1])}) is orthogonal to b (dashed), and the distance from x to the line is ${f(dist)}. `)
      + `Trial point t·b with t = ${f(t)} (hollow dot): distance ${f(tdist)}` + (at ? ", the minimum, because t = λ." : ` ≥ ${f(dist)}.`);
    ro.dataset.lambda = f(lam); ro.dataset.proj = `${f(p[0])},${f(p[1])}`; ro.dataset.dist = f(dist);
  };
  places.push(handle(svg, layer, () => b, (v) => { b = snap(v); draw(); }, "b", { step: 0.5 }));
  places.push(handle(svg, layer, () => x, (v) => { x = snap(v); draw(); }, "x", { step: 0.5 }));
  ctl.querySelector("input").addEventListener("input", (e) => { t = +e.target.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- rotation of the plane by θ: lengths, distances and angles stay
function rot2(container, params) {
  let x = params.x || [3, 4], y = params.y || [-1, 2], th = params.theta ?? 30;
  const snap = (v) => v.map((s) => Math.round(s * 2) / 2);
  const svg = board(container, "Rotating the plane by an angle theta: x and y (faint) and their images Rx and Ry (bold)");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("ro-x", "var(--e2)"); mk("ro-y", "var(--e3)");
  const arc = el("path", { fill: "none", stroke: "var(--graphite)", "stroke-width": 1.5, "stroke-dasharray": "3 4" }, svg);
  const gap0 = el("line", { stroke: "var(--graphite)", "stroke-width": 1.2, "stroke-dasharray": "2 4" }, svg);
  const gap1 = el("line", { stroke: "var(--inside)", "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
  const x0 = el("line", { stroke: "var(--e2)", "stroke-width": 2, opacity: 0.35, "marker-end": "url(#ro-x)" }, svg);
  const y0 = el("line", { stroke: "var(--e3)", "stroke-width": 2, opacity: 0.35, "marker-end": "url(#ro-y)" }, svg);
  const x1 = el("line", { stroke: "var(--e2)", "stroke-width": 3.5, "marker-end": "url(#ro-x)" }, svg);
  const y1 = el("line", { stroke: "var(--e3)", "stroke-width": 3.5, "marker-end": "url(#ro-y)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>θ = <output>${th}</output>°<input type="range" min="-180" max="180" step="5" value="${th}"></label>`;
  const ro = readout(container);
  const places = [];
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const ang = (u, v) => { const n = Math.hypot(...u) * Math.hypot(...v); if (n < 1e-12) return null;
    return Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / n))) * 180 / Math.PI; };
  const draw = () => {
    const t = th * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    const R = (v) => [c * v[0] - s * v[1], s * v[0] + c * v[1]];
    const rx = R(x), ry = R(y);
    seg(x0, [0, 0], x); seg(y0, [0, 0], y); seg(x1, [0, 0], rx); seg(y1, [0, 0], ry);
    seg(gap0, x, y); seg(gap1, rx, ry);
    const r = Math.min(Math.hypot(...x), 4.6), a0 = Math.atan2(x[1], x[0]);   // arc from x to Rx
    let d = "";
    for (let k = 0; k <= 40; k++) { const a = a0 + (t * k) / 40, P = toPx([r * Math.cos(a), r * Math.sin(a)]); d += (k ? " L" : "M") + P[0].toFixed(1) + "," + P[1].toFixed(1); }
    arc.setAttribute("d", r > 0.1 ? d : "");
    labels.innerHTML = "";
    const lab = (q, txt, col, op) => { const [u, v] = toPx(q);                       // keep labels on the board
      const n = el("text", { x: Math.min(u + 10, SIZE - 28), y: Math.max(v - 10, 16), class: "lbl", fill: col, opacity: op }, labels); n.textContent = txt; };
    lab(x, "x", "var(--e2)", 0.6); lab(y, "y", "var(--e3)", 0.6); lab(rx, "Rx", "var(--e2)", 1); lab(ry, "Ry", "var(--e3)", 1);
    places.forEach((fn) => fn());
    ctl.querySelector("output").textContent = f(th);
    const nx = Math.hypot(...x), ny = Math.hypot(...y), dxy = Math.hypot(x[0] - y[0], x[1] - y[1]);
    const a1 = ang(x, y), a2 = ang(rx, ry);
    ro.textContent = `R(${f(th)}°) = [${f(c)} ${f(-s)}; ${f(s)} ${f(c)}]. Rx = (${f(rx[0])}, ${f(rx[1])}), Ry = (${f(ry[0])}, ${f(ry[1])}). `
      + `Lengths: ‖x‖ = ‖Rx‖ = ${f(nx)}, ‖y‖ = ‖Ry‖ = ${f(ny)}. Distance: ‖x − y‖ = ‖Rx − Ry‖ = ${f(dxy)}. `
      + (a1 === null ? "One vector is 0, so the angle between them is not defined." : `Angle between them: ${f(a1)}° before and ${f(a2)}° after.`);
    ro.dataset.rx = `${f(rx[0])},${f(rx[1])}`; ro.dataset.theta = String(th);
    ro.dataset.lengths = `${f(Math.hypot(...rx))},${f(Math.hypot(...ry))},${f(Math.hypot(rx[0] - ry[0], rx[1] - ry[1]))}`;
    ro.dataset.angles = a1 === null ? "" : `${f(a1)},${f(a2)}`;
  };
  places.push(handle(svg, layer, () => x, (v) => { x = snap(v); draw(); }, "x", { step: 0.5 }));
  places.push(handle(svg, layer, () => y, (v) => { y = snap(v); draw(); }, "y", { step: 0.5 }));
  ctl.querySelector("input").addEventListener("input", (e) => { th = +e.target.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- compressing 2D points onto a line through 0: kept + lost = total
function compress2(container, params) {
  const pts = params.points || [[-3, -1], [-1, -1], [1, 0], [3, 2]];
  let ang = params.angle ?? 0;
  const svg = board(container, "Data points projected onto a line through the origin; the dashed segments are the reconstruction error");
  const line = el("line", { stroke: "var(--inside)", "stroke-width": 3, opacity: 0.45 }, svg);
  const lost = el("g", { stroke: "var(--outside)", "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
  const recon = el("g", { fill: "var(--inside)" }, svg);
  const dots = el("g", { fill: "var(--sheet)", stroke: "var(--ink)", "stroke-width": 2 }, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>direction of b: <output>${ang}</output>°<input type="range" min="0" max="179" step="1" value="${ang}"></label>`;
  const ro = readout(container);
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const total = pts.reduce((s, p) => s + p[0] * p[0] + p[1] * p[1], 0);
  pts.forEach((p) => { const [u, v] = toPx(p); el("circle", { cx: u, cy: v, r: 6 }, dots); });
  const draw = () => {
    const t = ang * Math.PI / 180, b = [Math.cos(t), Math.sin(t)];
    seg(line, [-20 * b[0], -20 * b[1]], [20 * b[0], 20 * b[1]]);
    lost.innerHTML = ""; recon.innerHTML = "";
    let kept = 0;
    pts.forEach((p) => {
      const lam = p[0] * b[0] + p[1] * b[1], q = [lam * b[0], lam * b[1]];
      kept += lam * lam;
      seg(el("line", {}, lost), p, q);
      const [u, v] = toPx(q); el("circle", { cx: u, cy: v, r: 4.5 }, recon);
    });
    ctl.querySelector("output").textContent = String(ang);
    ro.textContent = `b = (${f(b[0])}, ${f(b[1])}). Total Σ‖xᵢ‖² = ${f(total)}: kept Σλᵢ² = ${f(kept)}, lost Σ‖xᵢ − λᵢb‖² = ${f(total - kept)}. `
      + `Each point is stored as one number, λᵢ = bᵀxᵢ; the filled dots are the reconstructions λᵢb.`;
    ro.dataset.kept = f(kept); ro.dataset.lost = f(total - kept); ro.dataset.angle = String(ang);
  };
  ctl.querySelector("input").addEventListener("input", (e) => { ang = +e.target.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- det2: the signed area of the parallelogram spanned by the columns
function det2(container, params) {
  let a1 = params.a1 || [2, 1], a2 = params.a2 || [0, 2];
  const snap = (v) => v.map((t) => Math.round(t * 2) / 2);
  const svg = board(container, "The columns a1 and a2 of a 2 by 2 matrix span a parallelogram whose signed area is the determinant");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("dt-1", "var(--e2)"); mk("dt-2", "var(--e3)");
  const unit = el("polygon", { fill: "none", stroke: "var(--graphite)", "stroke-width": 1.2, "stroke-dasharray": "4 4",
    points: [[0, 0], [1, 0], [1, 1], [0, 1]].map((p) => toPx(p).join(",")).join(" ") }, svg);
  const para = el("polygon", { "stroke-width": 1.2 }, svg);
  const v1 = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#dt-1)" }, svg);
  const v2 = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#dt-2)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:.5rem;justify-content:center">`
    + `<button type="button" class="btn secondary" data-op="swap">swap a₁ and a₂</button><button type="button" class="btn secondary" data-op="add">a₂ + a₁ → a₂</button>`
    + `<button type="button" class="btn secondary" data-op="sub">a₂ − a₁ → a₂</button><button type="button" class="btn secondary" data-op="dbl">2a₁ → a₁</button></div>`;
  const ro = readout(container);
  const places = [];
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const g = (v) => (f(v).startsWith("−") ? `(${f(v)})` : f(v));
  const fits = (v) => Math.abs(v[0]) <= LIM - 0.2 && Math.abs(v[1]) <= LIM - 0.2;
  const ops = {
    swap: () => [a2, a1],
    add: () => [a1, [a2[0] + a1[0], a2[1] + a1[1]]],
    sub: () => [a1, [a2[0] - a1[0], a2[1] - a1[1]]],
    dbl: () => [[2 * a1[0], 2 * a1[1]], a2],
  };
  const draw = () => {
    const d = a1[0] * a2[1] - a1[1] * a2[0];
    const col = d > 1e-9 ? "var(--inside)" : d < -1e-9 ? "var(--outside)" : "var(--graphite)";
    para.setAttribute("points", [[0, 0], a1, [a1[0] + a2[0], a1[1] + a2[1]], a2].map((p) => toPx(p).join(",")).join(" "));
    para.setAttribute("fill", col); para.setAttribute("fill-opacity", 0.2); para.setAttribute("stroke", "var(--graphite)");
    seg(v1, [0, 0], a1); seg(v2, [0, 0], a2);
    labels.innerHTML = "";
    [[a1, "a₁", "var(--e2)"], [a2, "a₂", "var(--e3)"]].forEach(([q, t, c]) => { const [u, v] = toPx(q);
      const n = el("text", { x: Math.min(u + 14, SIZE - 24), y: Math.max(v - 14, 16), class: "lbl", fill: c }, labels); n.textContent = t; });
    places.forEach((fn) => fn());
    ctl.querySelectorAll("button").forEach((b) => { const [p, q] = ops[b.dataset.op](); b.disabled = !(fits(p) && fits(q)); });
    let what;
    if (d > 1e-9) what = "positive: a₂ lies counterclockwise from a₁, the same orientation as e₁, e₂.";
    else if (d < -1e-9) what = "negative: a₂ lies clockwise from a₁, so the orientation is reversed.";
    else what = "zero: the columns lie on one line, the parallelogram is flat, and A is not invertible.";
    ro.textContent = `A = [a₁ a₂] = [${f(a1[0])} ${f(a2[0])}; ${f(a1[1])} ${f(a2[1])}]. det A = ${g(a1[0])}·${g(a2[1])} − ${g(a2[0])}·${g(a1[1])} = ${f(d)}, `
      + `so A turns the dashed unit square (area 1) into a parallelogram of area ${f(Math.abs(d))}. The sign is ${what}`;
    ro.dataset.det = f(d); ro.dataset.area = f(Math.abs(d));
  };
  places.push(handle(svg, layer, () => a1, (v) => { a1 = snap(v); draw(); }, "a₁", { step: 0.5 }));
  places.push(handle(svg, layer, () => a2, (v) => { a2 = snap(v); draw(); }, "a₂", { step: 0.5 }));
  ctl.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b || b.disabled) return; [a1, a2] = ops[b.dataset.op](); draw(); });
  draw();
}

// ---------------------------------------------------------------- eig2: find the directions a 2 x 2 matrix only stretches
const EIG_PRESETS = {
  sym: { name: "symmetric [2 1; 1 2]", m: [[2, 1], [1, 2]] },
  stretch: { name: "stretch [3 0; 0 0.5]", m: [[3, 0], [0, 0.5]] },
  shear: { name: "shear [1 1; 0 1]", m: [[1, 1], [0, 1]] },
  rotate: { name: "rotation by 45°", m: [[Math.SQRT1_2, -Math.SQRT1_2], [Math.SQRT1_2, Math.SQRT1_2]] },
  collapse: { name: "collapse [0.5 1; 0.5 1]", m: [[0.5, 1], [0.5, 1]] },
  flip: { name: "reflection [0 1; 1 0]", m: [[0, 1], [1, 0]] },
};
function eig2(container, params) {
  let key = params.preset in EIG_PRESETS ? params.preset : "sym", x = params.x || [2, 0], show = !!params.show;
  const snap = (v) => v.map((t) => Math.round(t * 2) / 2);
  const svg = board(container, "A vector x and its image Ax; x is an eigenvector when both lie on one line through the origin");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("eg-x", "var(--e2)"); mk("eg-ax", "var(--e3)");
  const eigLines = el("g", {}, svg);
  const xline = el("line", { stroke: "var(--graphite)", "stroke-width": 1.2, "stroke-dasharray": "4 5" }, svg);
  const ax = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#eg-ax)" }, svg);
  const xv = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#eg-x)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>map: <select>${Object.entries(EIG_PRESETS).map(([k, p]) => `<option value="${k}">${p.name}</option>`).join("")}</select></label>`
    + `<label><input type="checkbox"> show eigen-directions</label>`;
  const sel = ctl.querySelector("select"), box = ctl.querySelector("input[type=checkbox]");
  sel.value = key; box.checked = show;
  const ro = readout(container);
  const places = [];
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const longLine = (n, d) => { const L = Math.hypot(...d) || 1; seg(n, [-20 * d[0] / L, -20 * d[1] / L], [20 * d[0] / L, 20 * d[1] / L]); };
  // real eigenvalues and one eigenvector each (null vector of A - lambda I); null when the whole plane is an eigenspace
  const eigen = (A) => {
    const t = A[0][0] + A[1][1], d = A[0][0] * A[1][1] - A[0][1] * A[1][0], disc = t * t - 4 * d;
    if (disc < -1e-12) return [];
    const r = Math.sqrt(Math.max(disc, 0)), lams = r < 1e-9 ? [t / 2] : [(t + r) / 2, (t - r) / 2];
    return lams.map((l) => {
      const a = A[0][0] - l, b = A[0][1], c = A[1][0], e = A[1][1] - l;
      const v = Math.hypot(a, b) > 1e-9 ? [-b, a] : Math.hypot(c, e) > 1e-9 ? [-e, c] : null;
      return { l, v };
    });
  };
  const draw = () => {
    const A = EIG_PRESETS[key].m, Ax = [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]];
    seg(xv, [0, 0], x); seg(ax, [0, 0], Ax);
    const nx = Math.hypot(...x), nAx = Math.hypot(...Ax);
    if (nx > 1e-9) longLine(xline, x);
    xline.setAttribute("display", nx > 1e-9 ? "inline" : "none");
    eigLines.innerHTML = "";
    const eig = eigen(A);
    if (show) eig.forEach(({ l, v }, i) => {
      if (!v) return;
      const n = el("line", { stroke: "var(--inside)", "stroke-width": 6, opacity: 0.3 }, eigLines); longLine(n, v);
      const L = Math.hypot(...v), s = v[0] * (i ? -1 : 1) >= 0 ? 1 : -1, p = [4.2 * s * v[0] / L, 4.2 * s * v[1] / L], [u, w] = toPx(p);
      const tx = el("text", { x: Math.max(8, Math.min(u + 6, SIZE - 70)), y: Math.max(16, Math.min(w - 8, SIZE - 8)), class: "lbl", fill: "var(--inside)" }, eigLines);
      tx.textContent = `λ = ${f(l)}`;
    });
    labels.innerHTML = "";
    [[x, "x", "var(--e2)"], [Ax, "Ax", "var(--e3)"]].forEach(([q, t, c]) => { const [u, v] = toPx(q);
      const n = el("text", { x: Math.max(8, Math.min(u + 14, SIZE - 28)), y: Math.max(16, Math.min(v - 14, SIZE - 8)), class: "lbl", fill: c }, labels); n.textContent = t; });
    places.forEach((fn) => fn());
    const cross = x[0] * Ax[1] - x[1] * Ax[0];
    const isEig = nx > 1e-9 && Math.abs(cross) <= 1e-9 * Math.max(1, nx * nAx);
    const lam = isEig ? (x[0] * Ax[0] + x[1] * Ax[1]) / (nx * nx) : null;
    xline.setAttribute("stroke", isEig ? "var(--inside)" : "var(--graphite)"); xline.setAttribute("stroke-width", isEig ? 2.5 : 1.2);
    xline.setAttribute("stroke-dasharray", isEig ? "none" : "4 5");
    let what;
    if (nx <= 1e-9) what = "x = 0 is never an eigenvector: A0 = λ0 for every λ.";
    else if (isEig) what = `x is an eigenvector: Ax = ${f(lam)}·x, so its eigenvalue is ${f(lam)}.`
      + (lam < 0 ? " The direction is flipped." : Math.abs(lam) < 1e-9 ? " x is squashed to 0: it is in the kernel." : "");
    else what = `x is not an eigenvector: A turns it by ${f(Math.acos(Math.max(-1, Math.min(1, (x[0] * Ax[0] + x[1] * Ax[1]) / (nx * nAx)))) * 180 / Math.PI)}°.`;
    const spec = eig.length === 0 ? "This map has no real eigenvalues." : `Real eigenvalues: ${eig.map((e) => f(e.l)).join(" and ")}.`;
    ro.textContent = `A = [${f(A[0][0])} ${f(A[0][1])}; ${f(A[1][0])} ${f(A[1][1])}]. x = (${f(x[0])}, ${f(x[1])}), Ax = (${f(Ax[0])}, ${f(Ax[1])}). ${what}`
      + (show ? ` ${spec}` : "");
    ro.dataset.eig = isEig ? "yes" : "no"; ro.dataset.lambda = isEig ? f(lam) : ""; ro.dataset.preset = key;
    ro.dataset.spectrum = eig.map((e) => f(e.l)).join(",");
  };
  places.push(handle(svg, layer, () => x, (v) => { x = snap(v); draw(); }, "x", { step: 0.5 }));
  sel.addEventListener("change", () => { key = sel.value; draw(); });
  box.addEventListener("change", () => { show = box.checked; draw(); });
  draw();
}

// ---------------------------------------------------------------- eigdecomp2: A = P D P^-1 applied one factor at a time to the unit circle
const R2 = Math.SQRT1_2;
const DECOMP_PRESETS = {
  sym: { name: "symmetric [3 1; 1 3]", A: [[3, 1], [1, 3]], P: [[R2, -R2], [R2, R2]], d: [4, 2] },
  general: { name: "non-symmetric [5 −2; 1 2]", A: [[5, -2], [1, 2]], P: [[2, 1], [1, 1]], d: [4, 3] },
  shear: { name: "shear [1 1; 0 1]", A: [[1, 1], [0, 1]], P: null,
    why: "Not diagonalizable: λ = 1 twice, but the only eigen-direction is e₁. Without two independent eigenvectors there is no P." },
  rotate: { name: "rotation by 90°", A: [[0, -1], [1, 0]], P: null,
    why: "Not diagonalizable over the real numbers: a rotation by 90° has no real eigenvalues, so no real eigenvectors to put in P." },
};
function eigdecomp2(container, params) {
  let key = params.preset in DECOMP_PRESETS ? params.preset : "sym", stage = params.stage ?? 0;
  const svg = board(container, "The unit circle and the eigenvectors p1, p2, transformed by P inverse, then D, then P");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("ed-1", "var(--e2)"); mk("ed-2", "var(--e3)");
  const target = el("path", { fill: "none", stroke: "var(--graphite)", "stroke-width": 1.2, "stroke-dasharray": "4 5" }, svg);
  const shape = el("path", { fill: "var(--inside)", "fill-opacity": 0.15, stroke: "var(--inside)", "stroke-width": 2 }, svg);
  const v1 = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#ed-1)" }, svg);
  const v2 = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#ed-2)" }, svg);
  const labels = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>map: <select>${Object.entries(DECOMP_PRESETS).map(([k, p]) => `<option value="${k}">${p.name}</option>`).join("")}</select></label>`
    + `<label>step: <output></output><input type="range" min="0" max="3" step="1"></label>`;
  const sel = ctl.querySelector("select"), rng = ctl.querySelector("input");
  sel.value = key; rng.value = stage;
  const ro = readout(container);
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const mul = (M, N) => [[M[0][0] * N[0][0] + M[0][1] * N[1][0], M[0][0] * N[0][1] + M[0][1] * N[1][1]],
                         [M[1][0] * N[0][0] + M[1][1] * N[1][0], M[1][0] * N[0][1] + M[1][1] * N[1][1]]];
  const app = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
  const inv = (M) => { const d = M[0][0] * M[1][1] - M[0][1] * M[1][0]; return [[M[1][1] / d, -M[0][1] / d], [-M[1][0] / d, M[0][0] / d]]; };
  const curve = (M) => { let d = ""; for (let k = 0; k <= 96; k++) { const t = 2 * Math.PI * k / 96, P = toPx(app(M, [Math.cos(t), Math.sin(t)]));
    d += (k ? " L" : "M") + P[0].toFixed(1) + "," + P[1].toFixed(1); } return d + " Z"; };
  const axes = (M) => { const a = M[0][0] ** 2 + M[1][0] ** 2, b = M[0][0] * M[0][1] + M[1][0] * M[1][1], c = M[0][1] ** 2 + M[1][1] ** 2;   // sqrt of eig(M^T M)
    const m = (a + c) / 2, r = Math.sqrt(((a - c) / 2) ** 2 + b * b); return [Math.sqrt(m + r), Math.sqrt(Math.max(m - r, 0))]; };
  const STEPS = ["Start: the unit circle and the eigenvectors p₁, p₂ (the columns of P).",
    "Step 1, P⁻¹: change to the eigenbasis. p₁ and p₂ land on e₁ and e₂.",
    "Step 2, D: stretch along the axes by the eigenvalues.",
    "Step 3, P: change back. The result is A applied to the circle (dashed)."];
  const draw = () => {
    const pr = DECOMP_PRESETS[key];
    target.setAttribute("d", curve(pr.A));
    rng.disabled = !pr.P;
    labels.innerHTML = "";
    if (!pr.P) {
      shape.setAttribute("d", curve(pr.A)); v1.setAttribute("display", "none"); v2.setAttribute("display", "none");
      ctl.querySelector("output").textContent = "–";
      ro.textContent = `A = [${f(pr.A[0][0])} ${f(pr.A[0][1])}; ${f(pr.A[1][0])} ${f(pr.A[1][1])}]. ${pr.why} The shaded shape is A applied to the unit circle.`;
      ro.dataset.stage = ""; ro.dataset.axes = ""; ro.dataset.preset = key; ro.dataset.diag = "no";
      return;
    }
    v1.setAttribute("display", "inline"); v2.setAttribute("display", "inline");
    const P = pr.P, Pi = inv(P), D = [[pr.d[0], 0], [0, pr.d[1]]];
    const M = [[[1, 0], [0, 1]], Pi, mul(D, Pi), mul(P, mul(D, Pi))][stage];
    shape.setAttribute("d", curve(M));
    const p1 = [P[0][0], P[1][0]], p2 = [P[0][1], P[1][1]], q1 = app(M, p1), q2 = app(M, p2);
    seg(v1, [0, 0], q1); seg(v2, [0, 0], q2);
    [[q1, stage === 0 ? "p₁" : "", "var(--e2)"], [q2, stage === 0 ? "p₂" : "", "var(--e3)"]].forEach(([q, t, c]) => { if (!t) return; const [u, v] = toPx(q);
      const n = el("text", { x: Math.min(u + 12, SIZE - 24), y: Math.max(v - 12, 16), class: "lbl", fill: c }, labels); n.textContent = t; });
    ctl.querySelector("output").textContent = String(stage);
    const [a, b] = axes(M);
    ro.textContent = `A = PDP⁻¹ with P = [${f(P[0][0])} ${f(P[0][1])}; ${f(P[1][0])} ${f(P[1][1])}], D = diag(${f(pr.d[0])}, ${f(pr.d[1])}). ${STEPS[stage]} `
      + (Math.abs(a - b) < 1e-9 ? `The shape is still a circle of radius ${f(a)}.` : `The circle is now an ellipse with semi-axes ${f(a)} and ${f(b)}.`)
      + ` p₁ ↦ (${f(q1[0])}, ${f(q1[1])}), p₂ ↦ (${f(q2[0])}, ${f(q2[1])}).`;
    ro.dataset.stage = String(stage); ro.dataset.axes = `${f(a)},${f(b)}`; ro.dataset.preset = key; ro.dataset.diag = "yes";
    ro.dataset.p1 = `${f(q1[0])},${f(q1[1])}`; ro.dataset.p2 = `${f(q2[0])},${f(q2[1])}`;
  };
  sel.addEventListener("change", () => { key = sel.value; draw(); });
  rng.addEventListener("input", () => { stage = +rng.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- svd2: A = U Sigma V^T for a 2 x 2 matrix, one factor at a time
function svd2(container, params) {
  let c1 = params.a1 || [3, 1], c2 = params.a2 || [1, 2], stage = params.stage ?? 3;
  const snap = (v) => v.map((t) => Math.round(t * 2) / 2);
  const svg = board(container, "The SVD of a 2 by 2 matrix: the unit circle and the right-singular vectors, transformed by V transpose, then Sigma, then U");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("sv-1", "var(--e2)"); mk("sv-2", "var(--e3)");
  const target = el("path", { fill: "none", stroke: "var(--graphite)", "stroke-width": 1.2, "stroke-dasharray": "4 5" }, svg);
  const shape = el("path", { fill: "var(--inside)", "fill-opacity": 0.15, stroke: "var(--inside)", "stroke-width": 2 }, svg);
  const w1 = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#sv-1)" }, svg);
  const w2 = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#sv-2)" }, svg);
  const labels = el("g", {}, svg), layer = el("g", {}, svg);
  const ctl = controls(container);
  ctl.innerHTML = `<label>step: <output></output><input type="range" min="0" max="3" step="1"></label>`;
  const rng = ctl.querySelector("input"); rng.value = stage;
  const ro = readout(container);
  const places = [];
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const app = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
  const curve = (M) => { let d = ""; for (let k = 0; k <= 96; k++) { const t = 2 * Math.PI * k / 96, P = toPx(app(M, [Math.cos(t), Math.sin(t)]));
    d += (k ? " L" : "M") + P[0].toFixed(1) + "," + P[1].toFixed(1); } return d + " Z"; };
  const unit = (v) => { const n = Math.hypot(...v); return [v[0] / n, v[1] / n]; };
  const svd = () => {                                     // from the eigendecomposition of A^T A, as in the lesson
    const a = c1[0] ** 2 + c1[1] ** 2, b = c1[0] * c2[0] + c1[1] * c2[1], c = c2[0] ** 2 + c2[1] ** 2;
    const m = (a + c) / 2, r = Math.hypot((a - c) / 2, b), l1 = m + r, l2 = Math.max(m - r, 0);
    let v1 = Math.abs(b) > 1e-12 ? unit([b, l1 - a]) : a >= c ? [1, 0] : [0, 1];
    if (v1[0] < -1e-12 || (Math.abs(v1[0]) <= 1e-12 && v1[1] < 0)) v1 = [-v1[0], -v1[1]];
    const v2 = [-v1[1], v1[0]], s1 = Math.sqrt(l1), s2 = Math.sqrt(l2) < 1e-9 ? 0 : Math.sqrt(l2);
    const A = [[c1[0], c2[0]], [c1[1], c2[1]]];
    const u1 = s1 > 1e-9 ? unit(app(A, v1)) : [1, 0], u2 = s2 > 0 ? unit(app(A, v2)) : [-u1[1], u1[0]];
    return { A, v1, v2, s1, s2, u1, u2 };
  };
  const STEPS = ["Start: the unit circle with the right-singular vectors v₁, v₂.",
    "Step 1, Vᵀ: turn v₁, v₂ onto e₁, e₂. The circle is still a circle.",
    "Step 2, Σ: stretch along the axes by σ₁ and σ₂.",
    "Step 3, U: turn e₁, e₂ onto u₁, u₂. The result is A applied to the circle (dashed): v₁ ↦ σ₁u₁, v₂ ↦ σ₂u₂."];
  const draw = () => {
    const { A, v1, v2, s1, s2, u1, u2 } = svd();
    const Vt = [[v1[0], v1[1]], [v2[0], v2[1]]], U = [[u1[0], u2[0]], [u1[1], u2[1]]];
    const mul = (M, N) => [[M[0][0] * N[0][0] + M[0][1] * N[1][0], M[0][0] * N[0][1] + M[0][1] * N[1][1]],
                           [M[1][0] * N[0][0] + M[1][1] * N[1][0], M[1][0] * N[0][1] + M[1][1] * N[1][1]]];
    const S = [[s1, 0], [0, s2]];
    const M = [[[1, 0], [0, 1]], Vt, mul(S, Vt), A][stage];
    target.setAttribute("d", curve(A)); shape.setAttribute("d", curve(M));
    const q1 = app(M, v1), q2 = app(M, v2);
    seg(w1, [0, 0], q1); seg(w2, [0, 0], q2);
    w1.setAttribute("display", Math.hypot(...q1) > 1e-9 ? "inline" : "none"); w2.setAttribute("display", Math.hypot(...q2) > 1e-9 ? "inline" : "none");
    labels.innerHTML = "";
    const lab = (q, t, col) => { const [u, v] = toPx(q); const n = el("text", { x: Math.max(8, Math.min(u + 12, SIZE - 40)), y: Math.max(16, Math.min(v - 12, SIZE - 8)), class: "lbl", fill: col }, labels); n.textContent = t; };
    const names = [["v₁", "v₂"], ["e₁", "e₂"], ["σ₁e₁", "σ₂e₂"], ["σ₁u₁", "σ₂u₂"]][stage];
    if (Math.hypot(...q1) > 1e-9) lab(q1, names[0], "var(--e2)");
    if (Math.hypot(...q2) > 1e-9) lab(q2, names[1], "var(--e3)");
    lab(c1, "Ae₁", "var(--graphite)"); lab(c2, "Ae₂", "var(--graphite)");
    places.forEach((fn) => fn());
    ctl.querySelector("output").textContent = String(stage);
    ro.textContent = `A = [${f(A[0][0])} ${f(A[0][1])}; ${f(A[1][0])} ${f(A[1][1])}]: σ₁ = ${f(s1)}, σ₂ = ${f(s2)}, v₁ = (${f(v1[0])}, ${f(v1[1])}), u₁ = (${f(u1[0])}, ${f(u1[1])}). `
      + `${STEPS[stage]}` + (s2 === 0 ? " σ₂ = 0: the columns are dependent, and the circle is squashed onto a segment; v₂ spans the kernel." : "")
      + (Math.abs(s1 - s2) < 1e-9 && s1 > 0 ? " σ₁ = σ₂: the image is a circle, and any orthonormal pair works as v₁, v₂." : "");
    ro.dataset.sigma = `${f(s1)},${f(s2)}`; ro.dataset.stage = String(stage);
    ro.dataset.w1 = `${f(q1[0])},${f(q1[1])}`; ro.dataset.w2 = `${f(q2[0])},${f(q2[1])}`;
    ro.dataset.u1 = `${f(u1[0])},${f(u1[1])}`; ro.dataset.v1 = `${f(v1[0])},${f(v1[1])}`;
  };
  places.push(handle(svg, layer, () => c1, (v) => { c1 = snap(v); draw(); }, "Ae₁", { step: 0.5 }));
  places.push(handle(svg, layer, () => c2, (v) => { c2 = snap(v); draw(); }, "Ae₂", { step: 0.5 }));
  rng.addEventListener("input", () => { stage = +rng.value; draw(); });
  draw();
}

// ---------------------------------------------------------------- lowrank: an image as a sum of rank-1 layers sigma_i u_i v_i^T
function lowrankImage() {                         // 32 x 32 grayscale picture, 0 = black, 1 = white (rank 13)
  const N = 32, A = [];
  for (let i = 0; i < N; i++) {
    const row = [];
    for (let j = 0; j < N; j++) {
      let v = i < 22 ? 0.85 : 0.35;                                         // sky, ground
      if ((i - 6) ** 2 + (j - 24) ** 2 <= 16) v = 1.0;                       // sun
      if (i >= 8 && i <= 13 && Math.abs(j - 11.5) <= i - 7.5) v = 0.5;       // roof
      if (i >= 14 && i < 24 && j >= 6 && j <= 17) v = 0.15;                  // house
      if (i >= 18 && i < 24 && j >= 10 && j <= 12) v = 0.6;                  // door
      if (i >= 16 && i <= 18 && j >= 14 && j <= 16) v = 0.95;                // window
      row.push(v);
    }
    A.push(row);
  }
  return A;
}

function jacobiSVD(A) {                           // one-sided Jacobi: rotate column pairs of A until they are orthogonal
  const m = A.length, n = A[0].length, W = A.map((r) => r.slice());
  const V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
      let a = 0, b = 0, g = 0;
      for (let i = 0; i < m; i++) { a += W[i][p] ** 2; b += W[i][q] ** 2; g += W[i][p] * W[i][q]; }
      if (Math.abs(g) <= 1e-15 * Math.sqrt(a * b) || g === 0) continue;
      off = Math.max(off, Math.abs(g) / Math.sqrt(a * b));
      const z = (b - a) / (2 * g), t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.sqrt(1 + z * z)), c = 1 / Math.sqrt(1 + t * t), s = c * t;
      for (let i = 0; i < m; i++) { const x = W[i][p], y = W[i][q]; W[i][p] = c * x - s * y; W[i][q] = s * x + c * y; }
      for (let i = 0; i < n; i++) { const x = V[i][p], y = V[i][q]; V[i][p] = c * x - s * y; V[i][q] = s * x + c * y; }
    }
    if (off < 1e-14) break;
  }
  const sig = Array.from({ length: n }, (_, j) => Math.sqrt(W.reduce((acc, r) => acc + r[j] ** 2, 0)));
  const order = sig.map((_, j) => j).sort((x, y) => sig[y] - sig[x]);
  const s = order.map((j) => sig[j]), top = s[0] || 1;
  return { s: s.map((v) => (v > 1e-9 * top ? v : 0)),
           us: order.map((j) => W.map((r) => r[j])),        // sigma_j u_j (unnormalized columns)
           vs: order.map((j) => V.map((r) => r[j])) };       // v_j
}

function lowrank(container, params) {
  const A = lowrankImage(), N = A.length, { s, us, vs } = jacobiSVD(A);
  let k = params.k ?? 1, mode = params.mode || "approx";
  const KMAX = 16, CELL = 9, X0 = (SIZE - N * CELL) / 2, Y0 = 4;
  const svg = el("svg", { viewBox: `0 0 ${SIZE} ${SIZE}`, role: "img", "aria-label": "A 32 by 32 grayscale image rebuilt from its first k singular-value layers, with a bar chart of the singular values" });
  container.appendChild(svg);
  const cells = [];
  for (let i = 0; i < N; i++) { const row = []; for (let j = 0; j < N; j++) row.push(el("rect", { x: X0 + j * CELL, y: Y0 + i * CELL, width: CELL, height: CELL, "shape-rendering": "crispEdges" }, svg)); cells.push(row); }
  el("rect", { x: X0, y: Y0, width: N * CELL, height: N * CELL, fill: "none", stroke: "var(--graphite)", "stroke-width": 1 }, svg);
  const BX = 40, BW = (SIZE - 2 * BX) / KMAX, BY = 425, BH = 100, bars = [];
  for (let i = 0; i < KMAX; i++) {
    const h = (s[i] / s[0]) * BH;
    bars.push(el("rect", { x: BX + i * BW + 2, y: BY - Math.max(h, 0.5), width: BW - 4, height: Math.max(h, 0.5), "stroke-width": 1.5 }, svg));
  }
  el("line", { x1: BX, y1: BY, x2: SIZE - BX, y2: BY, stroke: "var(--graphite)" }, svg);
  const cap = el("text", { x: BX, y: BY - BH - 6, class: "lbl", fill: "var(--graphite)" }, svg); cap.textContent = "singular values σ₁, …, σ₁₆";
  const ctl = controls(container);
  ctl.innerHTML = `<label>k = <output></output><input type="range" min="0" max="${KMAX}" step="1"></label>
    <div style="display:flex;gap:.4rem;flex-wrap:wrap"><button type="button" class="btn secondary" data-mode="approx">Â(k)</button>
    <button type="button" class="btn secondary" data-mode="layer">layer σₖuₖvₖᵀ</button><button type="button" class="btn secondary" data-mode="error">error A − Â(k)</button></div>`;
  const rng = ctl.querySelector("input"); rng.value = k;
  const ro = readout(container);
  const f = (v, d = 2) => { const r = Math.round(v * 10 ** d) / 10 ** d; return String(Math.abs(r) < 0.5 * 10 ** -d ? 0 : r).replace("-", "−"); };
  const approx = (kk) => A.map((_, i) => A[0].map((_, j) => { let t = 0; for (let l = 0; l < kk; l++) t += us[l][i] * vs[l][j]; return t; }));
  const gray = (v) => { const g = Math.round(255 * Math.max(0, Math.min(1, v))); return `rgb(${g},${g},${g})`; };
  const draw = () => {
    const Ak = approx(k);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const v = mode === "approx" ? Ak[i][j] : mode === "layer" ? (k ? 0.5 + us[k - 1][i] * vs[k - 1][j] : 0.5) : 0.5 + A[i][j] - Ak[i][j];
      cells[i][j].setAttribute("fill", gray(v));
    }
    bars.forEach((b, i) => { b.setAttribute("fill", i < k ? "var(--e2)" : "none"); b.setAttribute("stroke", i === k ? "var(--outside)" : i < k ? "var(--e2)" : "var(--graphite)"); });
    ctl.querySelector("output").textContent = String(k);
    ctl.querySelectorAll("button").forEach((b) => { const on = b.dataset.mode === mode; b.setAttribute("aria-pressed", String(on)); b.className = on ? "btn" : "btn secondary"; });
    const err = k < s.length ? s[k] : 0, store = k * (N + N + 1);
    const sub = (x) => String(x).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[d]), K = sub(k), K1 = sub(k + 1);
    const view = { approx: `Showing Â(${k}).`, layer: k ? `Showing the layer σ${K}u${K}v${K}ᵀ alone (gray is 0).` : "k = 0: no layer.", error: `Showing the error A − Â(${k}) (gray is 0).` }[mode];
    ro.textContent = `k = ${k}: storing k(m + n + 1) = ${store} numbers instead of mn = ${N * N} (${Math.round((100 * store) / (N * N))}%). `
      + (err > 0 ? `Error ‖A − Â(k)‖₂ = σ${K1} = ${err.toFixed(2)}, that is ${((100 * err) / s[0]).toFixed(1)}% of ‖A‖₂ = σ₁ = ${s[0].toFixed(2)}. `
                 : `σ${K1} = 0: Â(${k}) = A exactly, error 0. `) + view;
    ro.dataset.k = String(k); ro.dataset.mode = mode; ro.dataset.err = f(err, 4); ro.dataset.store = String(store);
    ro.dataset.sigma = s.slice(0, KMAX).map((v) => f(v, 4)).join(",");
    ro.dataset.image = A.map((r) => r.map((v) => f(v, 2)).join(",")).join(";");
    ro.dataset.recon = Ak.map((r) => r.map((v) => f(v, 4)).join(",")).join(";");
  };
  rng.addEventListener("input", () => { k = +rng.value; draw(); });
  ctl.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { mode = b.dataset.mode; draw(); }));
  draw();
}

// ---------------------------------------------------------------- chol2: y = L z turns uncorrelated points into points with covariance L L^T
const CHOL2_Z = [[0.242, 0.496], [-0.061, -0.879], [-0.260, -0.989], [0.307, 1.706], [-0.301, -0.556], [0.781, 0.545], [0.357, -0.939], [0.209, 0.958],
  [-1.240, -0.334], [-1.854, -1.282], [-1.788, -0.056], [-1.155, 0.512], [0.414, -0.076], [-2.532, -0.384], [0.188, 0.282], [-1.445, -0.351], [-0.837, -0.757],
  [1.410, -0.832], [0.205, 1.179], [-0.402, 0.040], [0.363, 0.218], [-1.109, 0.283], [1.738, -1.705], [1.188, 0.254], [-0.466, 2.501], [1.081, -1.277],
  [0.323, 0.816], [0.033, 0.950], [0.168, 0.927], [1.826, -0.693], [0.465, -0.399], [0.381, -1.239], [-0.397, -0.059], [1.231, 1.447], [-1.217, -0.727],
  [0.954, -2.196], [-0.269, 0.052], [1.626, 0.903], [-0.120, -0.269], [-0.035, 1.931]];   // 40 points, mean 0, covariance I

function chol2(container, params) {
  let l11 = params.l11 ?? 1, l21 = params.l21 ?? 0, l22 = params.l22 ?? 1, showz = params.showz ?? true;
  const svg = board(container, "Forty points z with covariance I, and their images y = L z for a lower-triangular L, with the principal directions of L L transpose");
  const defs = el("defs", {}, svg);
  const mk = (id, color) => { const m = el("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 Z", fill: color }, m); };
  mk("ch-1", "var(--e2)"); mk("ch-2", "var(--e3)");
  const ell = el("path", { fill: "none", stroke: "var(--graphite)", "stroke-width": 1.5, "stroke-dasharray": "5 5" }, svg);
  const zs = el("g", { fill: "var(--graphite)", opacity: 0.3 }, svg), ys = el("g", { fill: "var(--ink)" }, svg);
  const zd = CHOL2_Z.map((p) => el("circle", { r: 3 }, zs)), yd = CHOL2_Z.map((p) => el("circle", { r: 3.5 }, ys));
  const a1 = el("line", { stroke: "var(--e2)", "stroke-width": 3, "marker-end": "url(#ch-1)" }, svg);
  const a2 = el("line", { stroke: "var(--e3)", "stroke-width": 3, "marker-end": "url(#ch-2)" }, svg);
  const ctl = controls(container);
  const sl = (name, lab, min, max) => `<label>${lab} = <output data-o="${name}"></output><input data-s="${name}" type="range" min="${min}" max="${max}" step="0.1"></label>`;
  ctl.innerHTML = sl("l11", "l₁₁", 0.3, 2) + sl("l21", "l₂₁", -1.5, 1.5) + sl("l22", "l₂₂", 0.3, 2)
    + `<label><input type="checkbox" data-s="showz"> show the points z</label>`;
  const inp = (n) => ctl.querySelector(`[data-s=${n}]`);
  inp("l11").value = l11; inp("l21").value = l21; inp("l22").value = l22; inp("showz").checked = showz;
  const ro = readout(container);
  const seg = (n, P, Q) => { const S = toPx(P), T = toPx(Q); n.setAttribute("x1", S[0]); n.setAttribute("y1", S[1]); n.setAttribute("x2", T[0]); n.setAttribute("y2", T[1]); };
  const f = (v) => { const r = Math.round(v * 100) / 100; return String(Math.abs(r) < 0.005 ? 0 : r).replace("-", "−"); };
  const draw = () => {
    const L = (p) => [l11 * p[0], l21 * p[0] + l22 * p[1]];
    const a = l11 * l11, b = l11 * l21, c = l21 * l21 + l22 * l22;           // Sigma = L L^T = [a b; b c]
    const m = (a + c) / 2, r = Math.hypot((a - c) / 2, b), lam1 = m + r, lam2 = Math.max(m - r, 0);
    let v1 = Math.abs(b) > 1e-12 ? [b, lam1 - a] : a >= c ? [1, 0] : [0, 1];
    const nv = Math.hypot(...v1); v1 = [v1[0] / nv, v1[1] / nv]; if (v1[0] < 0) v1 = [-v1[0], -v1[1]];
    const v2 = [-v1[1], v1[0]];
    CHOL2_Z.forEach((p, i) => { const [zx, zy] = toPx(p), [yx, yy] = toPx(L(p));
      zd[i].setAttribute("cx", zx); zd[i].setAttribute("cy", zy); yd[i].setAttribute("cx", yx); yd[i].setAttribute("cy", yy); });
    zs.setAttribute("display", showz ? "inline" : "none");
    let d = ""; for (let k = 0; k <= 96; k++) { const t = 2 * Math.PI * k / 96, P = toPx(L([2 * Math.cos(t), 2 * Math.sin(t)])); d += (k ? " L" : "M") + P[0].toFixed(1) + "," + P[1].toFixed(1); }
    ell.setAttribute("d", d + " Z");
    const s1 = 2 * Math.sqrt(lam1), s2 = 2 * Math.sqrt(lam2);
    seg(a1, [0, 0], [s1 * v1[0], s1 * v1[1]]); seg(a2, [0, 0], [s2 * v2[0], s2 * v2[1]]);
    a1.setAttribute("display", s1 > 0.5 ? "inline" : "none"); a2.setAttribute("display", s2 > 0.5 ? "inline" : "none");   // too short to read
    const Y = CHOL2_Z.map(L), N = Y.length, mx = Y.reduce((t, p) => t + p[0], 0) / N, my = Y.reduce((t, p) => t + p[1], 0) / N;
    const cxx = Y.reduce((t, p) => t + (p[0] - mx) ** 2, 0) / N, cxy = Y.reduce((t, p) => t + (p[0] - mx) * (p[1] - my), 0) / N, cyy = Y.reduce((t, p) => t + (p[1] - my) ** 2, 0) / N;
    ["l11", "l21", "l22"].forEach((n) => { ctl.querySelector(`[data-o=${n}]`).textContent = f({ l11, l21, l22 }[n]); });
    const ang = Math.atan2(v1[1], v1[0]) * 180 / Math.PI;
    ro.textContent = `L = [${f(l11)} 0; ${f(l21)} ${f(l22)}], Σ = LLᵀ = [${f(a)} ${f(b)}; ${f(b)} ${f(c)}]. Covariance of the 40 dark points: [${f(cxx)} ${f(cxy)}; ${f(cxy)} ${f(cyy)}]. `
      + `Eigenvalues of Σ: λ₁ = ${f(lam1)}, λ₂ = ${f(lam2)} (variances along the arrows); `
      + (lam1 - lam2 < 1e-9 ? "they are equal, so the spread is the same in every direction." : `the largest spread is at ${f(ang)}°.`);
    ro.dataset.sigma = `${f(a)},${f(b)},${f(c)}`; ro.dataset.cov = `${f(cxx)},${f(cxy)},${f(cyy)}`;
    ro.dataset.eig = `${f(lam1)},${f(lam2)}`; ro.dataset.angle = f(ang); ro.dataset.showz = String(showz);
  };
  ["l11", "l21", "l22"].forEach((n) => inp(n).addEventListener("input", () => { const v = +inp(n).value; if (n === "l11") l11 = v; else if (n === "l21") l21 = v; else l22 = v; draw(); }));
  inp("showz").addEventListener("change", () => { showz = inp("showz").checked; draw(); });
  draw();
}

const WIDGETS = { chol2, lowrank, svd2, eigdecomp2, eig2, det2, compress2, rot2, segment, "convexity-tester": convexityTester, hull, cone, hyperplane, relint, "norm-ball": normBall, ellipsoid, polyhedron, psd2, columns, rowops, span2, linmap2, inner2, fninner, proj2 };

export function mountWidget(container, name, params = {}) {
  const fn = WIDGETS[name];
  container.classList.add("widget");
  if (!fn) { container.textContent = `Unknown widget “${name}”.`; return; }
  fn(container, params);
}
