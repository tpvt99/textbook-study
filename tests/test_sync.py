"""Progress sync: one protocol, two servers (local Python, Cloudflare Pages Function), and the browser merge."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from studyengine.static_build import build
from studyengine.tutor import UnavailableTutor
from studyengine.web.app import create_app
from _chrome import CHROME, Browser, StaticServer
from conftest import REPO

KEY = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KEY2 = "234567ABCDEFGHIJKLMNOPQRST"

# (method, key, body, expected status, check) -- run against both servers
CONTRACT = [
    ("GET", "health", None, 200, lambda d: d["ok"] is True),
    ("GET", "not-a-key", None, 400, None),
    ("GET", KEY, None, 404, None),
    ("PUT", KEY, {"state": {"v": 1, "attempts": []}, "base_version": 1}, 409, None),    # nothing to update yet
    ("PUT", KEY, {"state": {"v": 1, "attempts": [1]}, "base_version": 0}, 200, lambda d: d["version"] == 1),
    ("PUT", KEY, {"state": {"v": 1, "attempts": [2]}, "base_version": 0}, 409, lambda d: d["state"]["attempts"] == [1] and d["version"] == 1),
    ("GET", KEY, None, 200, lambda d: d["state"]["attempts"] == [1] and d["version"] == 1),
    ("PUT", KEY, {"state": {"v": 1, "attempts": [1, 2]}, "base_version": 1}, 200, lambda d: d["version"] == 2),
    ("PUT", KEY, {"state": {"v": 1, "attempts": [9]}, "base_version": 1}, 409, lambda d: d["version"] == 2),  # stale
    ("PUT", KEY, {"state": {"v": 2}, "base_version": 2}, 400, None),
    ("PUT", KEY, {"base_version": 2}, 400, None),
    ("PUT", KEY, "not json", 400, None),
    ("GET", KEY2, None, 404, None),                                              # keys are independent
    ("GET", KEY, None, 200, lambda d: d["state"]["attempts"] == [1, 2] and d["version"] == 2),
]


def test_local_sync_contract(repo_copy, tmp_path):
    client = TestClient(create_app(repo_copy, tutor=UnavailableTutor(), sync_db=tmp_path / "sync.db"))
    for method, key, body, status, check in CONTRACT:
        content = body if isinstance(body, str) else (json.dumps(body) if body is not None else None)
        r = client.request(method, f"/api/sync/{key}", content=content)
        assert r.status_code == status, (method, key, body, r.text)
        if check:
            assert check(r.json()), (method, key, r.json())
    assert client.options(f"/api/sync/{KEY}").status_code == 204
    # the raw key is never stored
    assert KEY not in (tmp_path / "sync.db").read_bytes().decode("latin-1")


pytestmark_chrome = pytest.mark.skipif(CHROME is None, reason="needs Chrome")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    if CHROME is None:
        pytest.skip("needs Chrome")
    root = tmp_path_factory.mktemp("site")
    out = build(REPO, root / "dist")
    fn = out / "functions" / "api" / "sync"
    fn.mkdir(parents=True)
    (fn / "key.js").write_text((REPO / "functions" / "api" / "sync" / "[key].js").read_text())
    (out / "worker").mkdir()
    for f in ("sync.js", "index.js"):
        (out / "worker" / f).write_text((REPO / "worker" / f).read_text())
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            b.js("""(async () => {
              window.fn = await import('/functions/api/sync/key.js');
              window.workerMod = await import('/worker/index.js');
              window.eng = await import('/static/engine/engine.js');
              window.syncMod = await import('/static/sync.js');
              window.LIB = await (await fetch('/data/library.json')).json();
              // a fake D1 database with the two statements the function uses
              window.fakeD1 = () => {
                const rows = new Map();
                const stmt = (sql) => ({ bind: (...a) => ({
                  async first() { const r = rows.get(a[0]); return r ? { ...r } : null; },
                  async run() {
                    if (sql.startsWith('INSERT')) {
                      if (rows.has(a[0])) return { meta: { changes: 0 } };
                      rows.set(a[0], { state: a[1], version: 1, updated_at: a[2] }); return { meta: { changes: 1 } };
                    }
                    const r = rows.get(a[2]);
                    if (!r || r.version !== a[3]) return { meta: { changes: 0 } };
                    rows.set(a[2], { state: a[0], version: r.version + 1, updated_at: a[1] }); return { meta: { changes: 1 } };
                  } }) });
                return { prepare: stmt, rows };
              };
              return true; })()""")
            yield b
        finally:
            b.close()


def test_pages_function_contract(page):
    results = page.js(f"""(async () => {{
        const db = window.fakeD1(), out = [];
        for (const [m, k, body] of {json.dumps([[m, k, b] for m, k, b, _, _ in CONTRACT])}) {{
            const init = {{ method: m }};
            if (body !== null) init.body = typeof body === 'string' ? body : JSON.stringify(body);
            const res = await window.fn.handleSync(new Request('https://x/api/sync/' + k, init), k, db);
            let data = null; try {{ data = await res.json(); }} catch {{}}
            out.push([res.status, data]);
        }}
        const opt = await window.fn.handleSync(new Request('https://x', {{ method: 'OPTIONS' }}), '{KEY}', db);
        const stored = JSON.stringify([...db.rows.keys()]);
        const noDb = await window.fn.handleSync(new Request('https://x', {{ method: 'GET' }}), '{KEY}', undefined);
        return {{ out, opt: opt.status, cors: opt.headers.get('access-control-allow-origin'), stored, noDb: noDb.status }};
    }})()""")
    for (method, key, body, status, check), (got_status, data) in zip(CONTRACT, results["out"]):
        assert got_status == status, (method, key, body, data)
        if check:
            assert check(data), (method, key, data)
    assert results["opt"] == 204 and results["cors"] == "*" and results["noDb"] == 503
    assert KEY not in results["stored"]


def test_merge_rules(page):
    r = page.js("""(() => {
      const { mergeStates } = window.eng;
      const base = { v: 1, attempts: [], hints: [], lessons: {}, exits: [], cards: {}, reviews: [], code: {}, runs: {}, plan: {}, plan_updated: 0, resets: [] };
      const A = { ...base, attempts: [{ id: 'a1', book: 'b', topic: 't', ts: 10 }, { id: 'a2', book: 'b', topic: 'u', ts: 30 }],
                  lessons: { 'b|t': { step_index: 3, started: 5, completed: null } },
                  cards: { 'b:c': { book: 'b', topic: 't', introduced: 5, flag: null, card: { last_review: 20, due: 100 } } },
                  code: { 'b|e': { text: 'old', ts: 1 } }, plan: { days: ['MO'] }, plan_updated: 50 };
      const B = { ...base, attempts: [{ id: 'a1', book: 'b', topic: 't', ts: 10 }, { id: 'b1', book: 'b', topic: 't', ts: 20 }],
                  lessons: { 'b|t': { step_index: 7, started: 8, completed: 40 } },
                  cards: { 'b:c': { book: 'b', topic: 't', introduced: 6, flag: 'hypercorrect', card: { last_review: 25, due: 90 } } },
                  code: { 'b|e': { text: 'new', ts: 2 } }, plan: { days: ['TU'] }, plan_updated: 40 };
      const m = mergeStates(A, B), m2 = mergeStates(B, A);
      const reset = { ...B, resets: [{ id: 'r1', book: 'b', topic: 't', ts: 35 }], attempts: [] , lessons: {}, cards: {} };
      const afterReset = mergeStates(A, reset);
      const later = { ...base, attempts: [{ id: 'a9', book: 'b', topic: 't', ts: 60 }] };
      const afterResetThenStudy = mergeStates(afterReset, later);
      return {
        ids: m.attempts.map((a) => a.id), symmetric: JSON.stringify(m) === JSON.stringify(m2),
        lesson: m.lessons['b|t'], card: m.cards['b:c'], code: m.code['b|e'].text, plan: m.plan.days[0],
        resetIds: afterReset.attempts.map((a) => a.id), resetLessons: Object.keys(afterReset.lessons), resetCards: Object.keys(afterReset.cards),
        studyAfterReset: afterResetThenStudy.attempts.map((a) => a.id),
        idempotent: JSON.stringify(mergeStates(m, m)) === JSON.stringify(m),
      };
    })()""")
    assert r["ids"] == ["a1", "b1", "a2"]                       # union by id, ordered by time
    assert r["symmetric"] and r["idempotent"]
    assert r["lesson"] == {"step_index": 7, "started": 5, "completed": 40}
    assert r["card"]["card"]["last_review"] == 25 and r["card"]["introduced"] == 5   # newest review wins
    assert r["code"] == "new" and r["plan"] == "MO"             # last writer wins
    assert r["resetIds"] == ["a2"]                              # the reset erased topic t everywhere, kept topic u
    assert r["resetLessons"] == [] and r["resetCards"] == []
    assert r["studyAfterReset"] == ["a2", "a9"]                 # studying after the reset is kept


def test_two_devices_sync(page):
    r = page.js(r"""(async () => {
      const { createEngine, memoryStorage } = window.eng, { createSync } = window.syncMod;
      const db = window.fakeD1();
      const fetchFn = async (url, init = {}) => {             // route the sync client straight into the Pages Function
        const key = url.split('/api/sync/')[1];
        return window.fn.handleSync(new Request('https://x' + url.slice(url.indexOf('/api/')), init), key, db);
      };
      const memStore = () => { const m = new Map(); return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, v) }; };
      let t = Date.UTC(2026, 11, 1, 10);
      const mk = () => createEngine({ library: window.LIB, storage: memoryStorage(), now: () => t, fuzz: false, baseUrl: 'http://x' });
      const A = mk(), B = mk();
      const sA = createSync({ engine: A, fetchFn, store: memStore(), debounceMs: 1e9 });
      const sB = createSync({ engine: B, fetchFn, store: memStore(), debounceMs: 1e9 });
      const lesson = (E) => E.handle('GET', '/api/books/convex-optimization/lessons/cs.affine-convex');
      const exit = (E) => {
        const q = window.LIB.books['convex-optimization'].lessons['cs.affine-convex'].steps.at(-1).questions;
        const answers = Object.fromEntries(q.map((x) => [x.id, { response: x.answer, confidence: 'medium' }]));
        return E.handle('POST', '/api/books/convex-optimization/lessons/cs.affine-convex/exit', { answers });
      };
      // device A studies, turns sync on
      t += 1000; A.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-pre-union', response: 'c', confidence: 'high' });
      t += 1000; exit(A);
      const key = window.syncMod.makeKey();
      await sA.useKey(key);
      // device B joins with the same key and sees A's progress
      await sB.useKey(window.syncMod.formatKey(key).toLowerCase());
      const bSees = { attempt: !!lesson(B).attempts['ac-pre-union'], cards: B.handle('GET', '/api/stats').cards_total,
                      status: B.handle('GET', '/api/books/convex-optimization/graph').topics[0].status };
      // both study offline at the same time, then sync: nothing is lost
      t += 60000;
      A.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-theta-value', response: '0.25', confidence: 'medium' });
      B.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-affine-combo', response: 'b', confidence: 'medium' });
      const uid = B.handle('GET', '/api/review/queue')[0].uid;
      B.handle('POST', '/api/review/' + uid, { rating: 3, confidence: 'medium' });
      await sB.syncNow(); await sA.syncNow(); await sB.syncNow();
      const both = [A, B].map((E) => Object.keys(lesson(E).attempts).sort().join(','));
      const reviewsEqual = JSON.stringify(A.getState().reviews) === JSON.stringify(B.getState().reviews);
      // a reset on B reaches A
      t += 60000; B.handle('POST', '/api/books/convex-optimization/lessons/cs.affine-convex/reset');
      await sB.syncNow(); await sA.syncNow();
      const afterReset = { aAttempts: Object.keys(lesson(A).attempts).length, aCards: A.handle('GET', '/api/stats').cards_total };
      return { bSees, both, reviewsEqual, afterReset, statusA: sA.status.state, statusB: sB.status.state,
               sameState: JSON.stringify(A.getState()) === JSON.stringify(B.getState()) };
    })()""")
    assert r["bSees"] == {"attempt": True, "cards": 10, "status": "practising"}
    assert r["both"][0] == r["both"][1] and "ac-affine-combo" in r["both"][0] and "ac-theta-value" in r["both"][0]
    assert r["reviewsEqual"]
    assert r["afterReset"] == {"aAttempts": 0, "aCards": 0}
    assert r["statusA"] == "ok" and r["statusB"] == "ok" and r["sameState"]


def test_simultaneous_saves_conflict_and_merge(page):
    """B writes between A's read and A's write: A gets 409, re-reads, merges, and nothing is lost."""
    r = page.js(r"""(async () => {
      const { createEngine, memoryStorage } = window.eng, { createSync, makeKey } = window.syncMod;
      const db = window.fakeD1();
      let puts = [];
      const base = async (url, init = {}) => {
        const key = url.split('/api/sync/')[1];
        const res = await window.fn.handleSync(new Request('https://x' + url.slice(url.indexOf('/api/')), init), key, db);
        if ((init.method || 'GET') === 'PUT') puts.push(res.status);
        return res;
      };
      const memStore = () => { const m = new Map(); return { getItem: (k) => m.get(k) ?? null, setItem: (k, v) => m.set(k, v) }; };
      let t = Date.UTC(2026, 11, 1, 10);
      const mk = () => createEngine({ library: window.LIB, storage: memoryStorage(), now: () => t, fuzz: false });
      const A = mk(), B = mk(), key = makeKey();
      const sB = createSync({ engine: B, fetchFn: base, store: memStore(), debounceMs: 1e9 });
      let raced = false;
      const fetchA = async (url, init = {}) => {
        if ((init.method || 'GET') === 'PUT' && !raced) { raced = true; await sB.syncNow(); }   // B sneaks in
        return base(url, init);
      };
      const sA = createSync({ engine: A, fetchFn: fetchA, store: memStore(), debounceMs: 1e9 });
      await sB.useKey(key);
      t += 1000; A.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-pre-union', response: 'c', confidence: 'high' });
      t += 1000; B.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-theta-value', response: '1/4', confidence: 'low' });
      await sA.useKey(key);
      await sB.syncNow();
      const ids = (E) => E.getState().attempts.map((a) => a.question_id).sort().join(',');
      return { puts, a: ids(A), b: ids(B), status: sA.status.state };
    })()""")
    assert 409 in r["puts"], r["puts"]                     # the race really happened
    assert r["a"] == r["b"] == "ac-pre-union,ac-theta-value"
    assert r["status"] == "ok"


def test_worker_routes(page):
    """The Workers entry: /api/sync/* goes to the sync handler, other /api/* is 404, everything else is static assets."""
    r = page.js(f"""(async () => {{
        const env = {{ DB: window.fakeD1(), ASSETS: {{ fetch: async (req) => new Response('asset:' + new URL(req.url).pathname) }} }};
        const w = window.workerMod.default;
        const get = async (path, init) => {{ const res = await w.fetch(new Request('https://site' + path, init), env); return [res.status, await res.text()]; }};
        return {{
          health: await get('/api/sync/health'),
          put: await get('/api/sync/{KEY}', {{ method: 'PUT', body: JSON.stringify({{ state: {{ v: 1 }}, base_version: 0 }}) }}),
          got: await get('/api/sync/{KEY}'),
          other: await get('/api/nope'),
          page: await get('/lesson/convex-optimization/cs.cones'),
          asset: await get('/static/app.js'),
        }};
    }})()""")
    assert r["health"][0] == 200 and json.loads(r["health"][1])["storage"] is True
    assert r["put"][0] == 200 and r["got"][0] == 200 and json.loads(r["got"][1])["version"] == 1
    assert r["other"][0] == 404
    assert r["page"] == [200, "asset:/lesson/convex-optimization/cs.cones"] and r["asset"] == [200, "asset:/static/app.js"]


def test_erase_all_keeps_other_books_progress(page):
    """Two book sites sharing one sync key: 'Erase all progress' on one must not erase the other book."""
    r = page.js("""(() => {
      const { createEngine, memoryStorage, mergeStates } = window.eng;
      const E = createEngine({ library: window.LIB, storage: memoryStorage(), now: () => 5000, fuzz: false });
      E.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-pre-union', response: 'c', confidence: 'high' });
      const other = { id: 'x1', book: 'linear-algebra', topic: 'la.vectors', question_id: 'la-q', ts: 4000, correct: true,
                      score: 1, confidence: 'high', hints: 0, response: 'a' };
      const shared = mergeStates(E.getState(), { ...E.getState(), attempts: [other] });   // the other site's progress, synced in
      E.replaceState(shared, { silent: true });
      E.handle('POST', '/api/reset-all', { confirm: 'ERASE' });
      const after = E.getState();
      const merged = mergeStates(after, shared);    // the other device still has both; merging must keep the other book only
      return { local: after.attempts.map((a) => a.book), merged: merged.attempts.map((a) => a.book),
               resets: after.resets.map((x) => x.book) };
    })()""")
    assert r["local"] == ["linear-algebra"]
    assert r["merged"] == ["linear-algebra"]
    assert r["resets"] == sorted(page.js("Object.keys(window.LIB.books)")), "only this site's own books are erased"
