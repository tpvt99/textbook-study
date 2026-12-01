"""The static site's browser engine must behave exactly like the Python service.

1. FSRS: the JavaScript port (engine/fsrs.js) must match py-fsrs on fixed review sequences.
2. Engine: the same request sequence, sent to the Python app and to the browser engine with the same frozen
   clock, must produce the same JSON (timestamps compared as instants).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone

import fsrs
import pytest
import yaml
from fastapi.testclient import TestClient

from studyengine.static_build import build
from studyengine.tutor import UnavailableTutor
from studyengine.web.reference_api import create_reference_app as create_app
from _chrome import CHROME, Browser, StaticServer
from conftest import BOOK, REPO, TOPIC

pytestmark = pytest.mark.skipif(CHROME is None, reason="needs Chrome for the browser engine")

T0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = build(REPO, tmp_path_factory.mktemp("site") / "dist")
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/parity")
        try:
            b.js("""(async () => {
                window.fsrsMod = await import('/static/engine/fsrs.js');
                window.engineMod = await import('/static/engine/engine.js');
                window.LIB = await (await fetch('/data/library.json')).json();
                return true; })()""")
            yield b
        finally:
            b.close()


# ---------------------------------------------------------------- 1. FSRS port

SEQUENCES = [
    [(3, 0), (3, 10), (3, 60 * 24), (3, 60 * 24 * 3), (3, 60 * 24 * 9), (3, 60 * 24 * 30)],
    [(1, 0), (2, 1), (3, 10), (4, 60 * 24), (1, 60 * 24 * 5), (3, 10), (3, 60 * 24 * 2), (2, 60 * 24 * 7)],
    [(4, 0), (4, 60 * 24 * 8), (1, 60 * 24 * 40), (1, 10), (3, 10), (4, 60 * 24), (2, 60 * 24 * 365)],
    [(2, 0), (2, 5), (2, 60 * 24 * 2), (3, 60 * 12), (1, 60 * 24 * 100), (4, 60 * 24 * 1)],
]


@pytest.mark.parametrize("retention", [0.9, 0.85, 0.95])
@pytest.mark.parametrize("seq", range(len(SEQUENCES)))
def test_fsrs_port_matches_py_fsrs(page, seq, retention):
    steps = SEQUENCES[seq]
    sched = fsrs.Scheduler(desired_retention=retention, enable_fuzzing=False)
    card, t = fsrs.Card(card_id=1, due=T0), T0
    expected = []
    for rating, minutes in steps:
        t = t + timedelta(minutes=minutes)
        card, _ = sched.review_card(card, fsrs.Rating(rating), review_datetime=t)
        expected.append([card.state.value, card.step, card.stability, card.difficulty,
                         int(card.due.timestamp() * 1000), int(card.last_review.timestamp() * 1000)])
    got = page.js(f"""(() => {{
        const {{ Scheduler, newCard }} = window.fsrsMod;
        const s = new Scheduler({{ desiredRetention: {retention}, enableFuzzing: false }});
        let t = {int(T0.timestamp() * 1000)}, c = newCard(t, 1); const out = [];
        for (const [r, m] of {json.dumps(steps)}) {{
            t += m * 60000; c = s.review(c, r, t);
            out.push([c.state, c.step, c.stability, c.difficulty, c.due, c.last_review]);
        }}
        return out; }})()""")
    assert len(got) == len(expected)
    for g, e in zip(got, expected):
        assert g[0] == e[0] and g[1] == e[1] and g[4] == e[4] and g[5] == e[5], (g, e)
        assert g[2] == pytest.approx(e[2], rel=1e-12) and g[3] == pytest.approx(e[3], rel=1e-12)


@pytest.mark.parametrize("retention", [0.9, 0.8])
def test_interval_rounding_at_half_days(page, retention):
    # at retention 0.9 the interval equals the stability, so x.5 stabilities hit the rounding rule exactly
    stabilities = [0.5, 1.5, 2.5, 3.5, 4.5, 10.5, 2.4999, 2.5001, 99.5]
    sched = fsrs.Scheduler(desired_retention=retention, enable_fuzzing=False)
    expected = [sched._next_interval(stability=x) for x in stabilities]
    got = page.js(f"(() => {{ const s = new window.fsrsMod.Scheduler({{ desiredRetention: {retention} }}); "
                  f"return {json.dumps(stabilities)}.map((x) => s._nextInterval(x)); }})()")
    assert got == expected


@pytest.mark.parametrize("seed", range(4))
def test_queue_interleaving_matches_python(page, seed):
    import random
    from studyengine.review import build_queue
    from studyengine.store import CardRow

    rng = random.Random(seed)
    for _ in range(50):
        n = rng.randint(1, 14)
        rows = [CardRow(f"b:c{i}", "b", rng.choice("ABCD"[: rng.randint(1, 4)]), "{}",
                        T0 + timedelta(minutes=rng.randint(0, 50)), T0, rng.choice([None, None, "hypercorrect"]))
                for i in range(n)]
        dep = frozenset(rng.sample("ABCD", rng.randint(0, 2)))
        limit = rng.randint(1, 16)
        expected = [r.card_uid for r in build_queue(rows, limit=limit, deprioritised_topics=dep)]
        cards = [{"uid": r.card_uid, "topic": r.topic, "due": int(r.due.timestamp() * 1000), "flag": r.flag} for r in rows]
        got = page.js(f"window.engineMod.buildQueue({json.dumps(cards)}, {limit}, new Set({json.dumps(sorted(dep))})).map((c) => c.uid)")
        assert got == expected


def test_python_rounding_is_reproduced(page):
    vals = [0.5, 1.5, 2.5, 3.5, 2.4999, 2.5001, 7.5, 10.0]
    assert page.js(f"{json.dumps(vals)}.map(window.fsrsMod.pyRound)") == [round(v) for v in vals]


# ---------------------------------------------------------------- 2. engine vs Python service

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")


def norm(x):
    """Make the two implementations' JSON comparable: instants as epoch ms, floats rounded."""
    if isinstance(x, dict):
        return {k: norm(v) for k, v in x.items() if k != "backup"}
    if isinstance(x, list):
        return [norm(v) for v in x]
    if isinstance(x, str) and ISO.match(x):
        return int(datetime.fromisoformat(x.replace("Z", "+00:00")).timestamp() * 1000)
    if isinstance(x, float):
        return round(x, 9)
    return x


def exit_answers(topic):
    lesson = yaml.safe_load((REPO / "books" / BOOK / "lessons" / f"{topic}.yaml").read_text())
    out = {}
    for q in lesson["steps"][-1]["questions"]:
        resp = {"text": "proof", "checked": list(range(len(q["rubric"])))} if q["kind"] == "proof" else q["answer"]
        out[q["id"]] = {"response": resp, "confidence": "medium"}
    return out


def scenario():
    """(minutes to advance, method, path, body). Cards are reviewed by position in the current queue ('#0')."""
    A = f"/api/books/{BOOK}"
    proof = {"text": "Let x1, x2 be in both sets...", "checked": [0, 1]}
    s = [
        (0, "PUT", "/api/plan", {"days": ["MO", "WE"], "start": "19:00", "session_minutes": 60, "timezone": "Asia/Ho_Chi_Minh",
                                 "target_date": "2027-03-01", "daily_review_limit": 40, "desired_retention": 0.9, "alarm_minutes": 10}),
        (0, "GET", "/api/books", None),
        (0, "GET", f"{A}/graph", None),
        (0, "GET", f"{A}/lessons/cs.cones", None),                       # locked -> 403
        (0, "GET", f"{A}/lessons/{TOPIC}", None),
        (1, "POST", f"{A}/lessons/{TOPIC}/progress", {"step_index": 3}),
        (0, "POST", f"{A}/lessons/{TOPIC}/progress", {"step_index": 99}),  # 422
        (1, "POST", "/api/hint", {"book": BOOK, "question_id": "ac-theta-value"}),
        (1, "POST", "/api/hint", {"book": BOOK, "question_id": "ac-theta-value"}),
        (1, "POST", "/api/hint", {"book": BOOK, "question_id": "ac-theta-value"}),
        (1, "POST", "/api/check", {"book": BOOK, "question_id": "ac-theta-value", "response": "1/4", "confidence": "high"}),
        (1, "POST", "/api/check", {"book": BOOK, "question_id": "ac-theta-value", "response": "abc", "confidence": "high"}),  # 422
        (1, "POST", "/api/check", {"book": BOOK, "question_id": "ac-pre-union", "response": "a", "confidence": "high"}),
        (1, "POST", "/api/check", {"book": BOOK, "question_id": "ac-which-convex", "response": ["disk"], "confidence": "low"}),
        (1, "POST", "/api/rubric", {"book": BOOK, "question_id": "ac-intersection-proof", "text": "Let x1..."}),
        (1, "POST", "/api/check", {"book": BOOK, "question_id": "ac-intersection-proof", "response": proof, "confidence": "medium"}),
        (0, "GET", f"{A}/lessons/{TOPIC}", None),
        (0, "POST", "/api/review/convex-optimization:ac.def-convex", {"rating": 3}),  # not scheduled -> 403
        (5, "POST", f"{A}/lessons/{TOPIC}/exit", {"answers": exit_answers(TOPIC)}),
        (0, "GET", f"{A}/graph", None),
        (2, "POST", f"{A}/lessons/cs.cones/exit", {"answers": exit_answers("cs.cones")}),
        (2, "POST", f"{A}/lessons/cs.hyperplanes/exit", {"answers": exit_answers("cs.hyperplanes")}),
        (0, "GET", "/api/stats", None),
        (0, "GET", "/api/review/queue", None),
    ]
    ratings, confs = [3, 1, 4, 2, 3], ["medium", "high", "low", "medium", "high"]
    for i in range(5):
        s += [(1, "POST", "/api/review/#0/reveal", None),
              (1, "POST", "/api/review/#0", {"rating": ratings[i], "confidence": confs[i], "duration_s": 5 + i})]
    s += [(0, "GET", "/api/review/queue", None), (0, "GET", "/api/stats", None)]
    # a day later: reviews, a hinted review, a second exit pass -> mastered
    s += [(60 * 24, "GET", "/api/review/queue", None)]
    for i in range(6):
        s += [(1, "POST", "/api/review/#0", {"rating": [3, 3, 4, 4, 1, 3][i], "confidence": "medium",
                                             "hints": 1 if i == 2 else 0, "duration_s": 12})]
    s += [(1, "POST", f"{A}/lessons/{TOPIC}/exit", {"answers": exit_answers(TOPIC)}),
          (0, "GET", f"{A}/graph", None), (0, "GET", "/api/stats", None),
          (60 * 24 * 4, "GET", "/api/review/queue", None)]
    for i in range(4):
        s += [(1, "POST", "/api/review/#0", {"rating": 3, "confidence": "high", "duration_s": 8})]
    s += [(0, "GET", "/api/review/queue", None), (0, "GET", "/api/stats", None),
          (0, "GET", "/api/plan", None), (0, "GET", "/api/plan.ics", None),
          (0, "POST", "/api/tutor/chat-prompt", {"message": "help", "book": BOOK, "topic": TOPIC, "question_id": "ac-theta-value"}),
          (0, "POST", "/api/tutor/terminal-prompt", {"message": "help", "book": BOOK, "topic": "cs.cones", "question_id": "co-exit-zero"}),
          (0, "GET", f"{A}/lessons/cs.cones", None),
          (0, "POST", f"{A}/lessons/{TOPIC}/reset", None),
          (0, "GET", f"{A}/graph", None), (0, "GET", "/api/review/queue", None), (0, "GET", "/api/stats", None),
          (0, "POST", "/api/reset-all", {"confirm": "no"}),  # 422
          (0, "POST", "/api/reset-all", {"confirm": "ERASE"}),
          (0, "GET", "/api/stats", None)]
    return s


def test_engine_matches_python_service(page, service, repo_copy, clock):
    client = TestClient(create_app(repo_copy, service=service, tutor=UnavailableTutor()))
    clock.t = T0
    page.js(f"""(() => {{ let t = {int(T0.timestamp() * 1000)};
        window.setT = (v) => {{ t = v; }};
        window.E = window.engineMod.createEngine({{ library: window.LIB, storage: window.engineMod.memoryStorage(),
            now: () => t, fuzz: false, baseUrl: 'http://testserver' }});
        window.call = (m, p, b) => {{ try {{ return {{ status: 200, body: window.E.handle(m, p, b) }}; }}
            catch (e) {{ return {{ status: e.status || 500, body: String(e.message) }}; }} }};
        return true; }})()""")

    py_queue, js_queue = [], []
    for step, (minutes, method, path, body) in enumerate(scenario()):
        clock.advance(minutes=minutes)
        page.js(f"window.setT({int(clock().timestamp() * 1000)})")
        py_path, js_path = path, path
        if "/#0" in path:  # first card of each side's current queue (must be the same card)
            assert py_queue and js_queue and py_queue[0]["uid"] == js_queue[0]["uid"], f"step {step}: queues differ"
            py_path = path.replace("#0", py_queue[0]["uid"])
            js_path = path.replace("#0", js_queue[0]["uid"])
        r = client.request(method, py_path, json=body)
        py = {"status": r.status_code, "body": r.json() if "json" in r.headers.get("content-type", "") else r.text}
        js = page.js(f"window.call({json.dumps(method)}, {json.dumps(js_path)}, {json.dumps(body)})")
        assert py["status"] == js["status"], f"step {step} {method} {path}: status {py['status']} vs {js['status']}: {js['body']}"
        if py["status"] == 200:
            assert norm(py["body"]) == norm(js["body"]), f"step {step} {method} {path} differs"
        if path == "/api/review/queue" or path.startswith("/api/review/#0") and method == "POST" and "reveal" not in path:
            py_queue = client.get("/api/review/queue").json()
            js_queue = page.js("window.call('GET', '/api/review/queue').body")


def test_export_import_roundtrip(page):
    out = page.js("""(() => {
        const m = window.engineMod, lib = window.LIB;
        const a = m.createEngine({ library: lib, storage: m.memoryStorage(), now: () => 1764612000000, fuzz: false });
        a.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-pre-union', response: 'c', confidence: 'high' });
        const text = a.exportProgress();
        const b = m.createEngine({ library: lib, storage: m.memoryStorage(), now: () => 1764612000000, fuzz: false });
        const counts = b.importProgress(text);
        let bad = null; try { b.importProgress('{"app":"other"}'); } catch (e) { bad = e.status; }
        return { counts, attempts: b.handle('GET', '/api/books/convex-optimization/lessons/cs.affine-convex').attempts, bad };
    })()""")
    assert out["counts"]["attempts"] == 1 and out["attempts"]["ac-pre-union"]["correct"] is True and out["bad"] == 422
