"""Study depth: master (2 passes on different days), working (1 pass), aware (read through), set by goal or by hand."""

from __future__ import annotations

import json

import pytest
import yaml

from studyengine.content import ContentError, load_library
from studyengine.static_build import build
from _chrome import CHROME, Browser, StaticServer
from conftest import BOOK, REPO

DAY = 86_400_000
T0 = 1764612000000          # a fixed instant; the engine's clock is controlled by the test


# ---------------------------------------------------------------- content rules

def _copy_books(tmp_path):
    import shutil
    shutil.copytree(REPO / "books", tmp_path / "books", ignore=shutil.ignore_patterns("source"))
    return tmp_path / "books"


def test_master_topic_on_an_aware_prerequisite_is_rejected(tmp_path):
    books = _copy_books(tmp_path)
    g = books / BOOK / "curriculum" / "graph.yaml"
    data = yaml.safe_load(g.read_text())
    for t in data["topics"]:
        if t["id"] == "cs.hyperplanes":            # robotics masters polyhedra, which requires hyperplanes
            t["levels"]["robotics"] = {"level": "aware", "why": "test"}
    g.write_text(yaml.safe_dump(data))
    with pytest.raises(ContentError) as e:
        load_library(books)
    assert any("'robotics'" in p and "cs.hyperplanes" in p and "at least working" in p for p in e.value.problems)


def test_unknown_goal_is_rejected(tmp_path):
    books = _copy_books(tmp_path)
    g = books / BOOK / "curriculum" / "graph.yaml"
    g.write_text(g.read_text().replace("      optimization: {level: master, why: \"The foundation of the whole book.\"}",
                                       "      astrology: {level: master, why: \"x\"}"))
    with pytest.raises(ContentError) as e:
        load_library(books)
    assert any("unknown goal 'astrology'" in p for p in e.value.problems)


def test_every_topic_has_a_reason_for_every_goal():
    lib = load_library(REPO / "books")
    goals = yaml.safe_load((REPO / "books" / "goals.yaml").read_text())
    fields = {f["id"] for f in goals["fields"]} - {"general"}
    for t in lib[BOOK].topics.values():
        assert set(t.levels) == fields, (t.id, set(t.levels) ^ fields)


# ---------------------------------------------------------------- engine behaviour

pytestmark_browser = pytest.mark.skipif(CHROME is None, reason="needs Chrome")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    if CHROME is None:
        pytest.skip("needs Chrome")
    out = build(REPO, tmp_path_factory.mktemp("site") / "dist")
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            b.js("""(async () => {
              window.M = await import('/static/engine/engine.js');
              window.LIB = await (await fetch('/data/library.json')).json();
              return true; })()""")
            yield b
        finally:
            b.close()


def fresh(page):
    page.js(f"""window.CLOCK = {T0};
      window.E = M.createEngine({{ library: LIB, storage: M.memoryStorage(), now: () => CLOCK, fuzz: false }});
      window.H = (m, p, body) => E.handle(m, p, body);
      window.A = '/api/books/{BOOK}';
      window.pass = (t) => {{ const q = LIB.books['{BOOK}'].lessons[t].steps.at(-1).questions;
        return H('POST', A + '/lessons/' + t + '/exit', {{ answers: Object.fromEntries(q.map((x) => [x.id, {{ response: x.answer }}])) }}); }};
      window.node = (t) => H('GET', A + '/graph').topics.find((x) => x.id === t);
      true""")


def test_default_is_master_with_two_passes(page):
    fresh(page)
    assert page.js("node('cs.affine-convex').study") == {"level": "master", "source": "default", "recommended": None, "path": None}
    page.js("pass('cs.affine-convex')")
    assert page.js("node('cs.affine-convex').status") == "practising"
    assert page.js("node('cs.cones').status") == "available"             # one pass unlocks what follows
    page.js(f"CLOCK += {DAY}; pass('cs.affine-convex')")
    assert page.js("node('cs.affine-convex').status") == "mastered"


def test_goal_recommends_and_working_needs_one_pass(page):
    fresh(page)
    page.js("H('PUT', '/api/profile', { field: 'ml-engineering', path: 'engineering' })")
    s = page.js("node('cs.hyperplanes').study")
    assert s["level"] == "working" and s["source"] == "goal" and "classifier" in s["recommended"]["why"]
    page.js("pass('cs.affine-convex'); pass('cs.affine-convex')")
    page.js(f"CLOCK += {DAY}; pass('cs.affine-convex')")
    page.js("pass('cs.hyperplanes')")
    assert page.js("node('cs.hyperplanes').status") == "mastered"         # complete at Working after one pass
    kinds = page.js(f"Object.keys(E.getState().cards).filter((u) => u.startsWith('{BOOK}:hp.')).map((u) => LIB.books['{BOOK}'].cards[u.split(':')[1]].kind)")
    assert kinds and set(kinds) == {"recall"}                              # working keeps recall cards only


def test_your_choice_overrides_the_goal_and_can_be_cleared(page):
    fresh(page)
    page.js("H('PUT', '/api/profile', { field: 'robotics', path: 'research' })")
    assert page.js("node('cs.affine-dimension').study.level") == "working"
    page.js("H('PUT', A + '/topics/cs.affine-dimension/level', { level: 'aware' })")
    assert page.js("node('cs.affine-dimension').study") ["source"] == "you"
    assert page.js("node('cs.affine-dimension').study.level") == "aware"
    page.js("H('PUT', A + '/topics/cs.affine-dimension/level', { level: null })")
    assert page.js("node('cs.affine-dimension').study.level") == "working"
    with pytest.raises(Exception):
        page.js("H('PUT', A + '/topics/cs.affine-dimension/level', { level: 'expert' })")
    with pytest.raises(Exception):
        page.js("H('PUT', '/api/profile', { field: 'astrology', path: null })")


def test_aware_is_done_by_reading_and_unlocks_dependents(page):
    fresh(page)
    page.js("pass('cs.affine-convex')")
    page.js("H('PUT', A + '/topics/cs.hyperplanes/level', { level: 'aware' })")
    with pytest.raises(Exception):                                           # only at Aware
        page.js("H('POST', A + '/lessons/cs.cones/skim')")
    r = page.js("H('POST', A + '/lessons/cs.hyperplanes/skim')")
    assert r["status"] == "mastered"
    assert page.js("node('cs.polyhedra').status") == "locked"                 # still needs cones
    page.js("pass('cs.cones')")
    assert page.js("node('cs.polyhedra').status") == "available"              # hyperplanes (read) + cones (passed)
    assert not page.js(f"Object.keys(E.getState().cards).some((u) => u.startsWith('{BOOK}:hp.'))")   # aware: no cards


def test_lesson_marks_optional_steps_by_depth_and_path(page):
    fresh(page)
    page.js("pass('cs.affine-convex')")
    def plan(level, path):
        page.js(f"H('PUT', '/api/profile', {{ field: 'general', path: {json.dumps(path)} }})")
        page.js(f"H('PUT', A + '/topics/cs.hyperplanes/level', {{ level: {json.dumps(level)} }})")
        les = page.js("H('GET', A + '/lessons/cs.hyperplanes')")
        return {s["id"]: p for s, p in zip(les["lesson"]["steps"], les["study"]["steps"])}
    m = plan("master", None)
    assert not any(p["optional"] for p in m.values()) and m["pre"]["nudge"] and m["voronoi-faded"]["nudge"]
    w = plan("working", "engineering")
    assert w["voronoi-faded"]["optional"] and w["parallel-proof"]["optional"] and not w["code"]["optional"]
    w = plan("working", "research")
    assert not w["parallel-proof"]["optional"] and w["code"]["optional"]
    a = plan("aware", "research")
    assert not a["pre"]["optional"] and not a["hyperplanes"]["optional"] and not a["hp-widget"]["optional"]
    assert a["exit"]["optional"] and a["parallel-proof"]["optional"] and a["hs-membership"]["optional"]
    assert a["pre"]["nudge"] and not a["hp-widget"]["nudge"]                  # aware: only the guess is nudged


def test_profile_and_depths_sync_last_writer_wins(page):
    fresh(page)
    out = page.js(f"""(() => {{
      const a = M.createEngine({{ library: LIB, storage: M.memoryStorage(), now: () => {T0}, fuzz: false }});
      const b = M.createEngine({{ library: LIB, storage: M.memoryStorage(), now: () => {T0 + 1000}, fuzz: false }});
      a.handle('PUT', '/api/profile', {{ field: 'robotics', path: 'research' }});
      b.handle('PUT', '/api/profile', {{ field: 'ml-theory', path: 'engineering' }});
      a.handle('PUT', '/api/books/{BOOK}/topics/cs.cones/level', {{ level: 'aware' }});
      b.handle('PUT', '/api/books/{BOOK}/topics/cs.cones/level', {{ level: null }});   // later: follow the goal again
      const m1 = M.mergeStates(a.getState(), b.getState()), m2 = M.mergeStates(b.getState(), a.getState());
      return [m1.profile.field, m2.profile.field, m1.levels['{BOOK}|cs.cones'].level, JSON.stringify(m1) === JSON.stringify(m2)];
    }})()""")
    assert out == ["ml-theory", "ml-theory", None, True]


# ---------------------------------------------------------------- the real pages

def test_nudge_then_skip_and_aware_mark_as_read(tmp_path):
    if CHROME is None:
        pytest.skip("needs Chrome")
    import time
    out = build(REPO, tmp_path / "dist")
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/")
        try:
            b.wait("document.querySelector('main .page')")
            b.call("Page.navigate", url=srv.url + f"/lesson/{BOOK}/cs.affine-convex")
            b.wait("document.querySelector('[data-next]') && document.querySelector('.seg')", timeout=20)
            b.js("document.querySelector('[data-next]').click()")
            assert b.js("!document.querySelector('[data-nudge]').hidden"), "Next on an untried guess shows the nudge"
            assert "Step 1 of" in b.js("document.querySelector('.step-kicker').textContent")
            b.js("document.querySelector('[data-skip]').click()")
            b.wait("document.querySelector('.step-kicker').textContent.includes('Step 2 of')")
            # choose Aware in the lesson; jump to the last step; mark as read
            b.js("document.querySelector('.seg [data-level=aware]').click()")
            b.wait("document.querySelector('.seg [aria-checked=true]')?.dataset.level === 'aware'", timeout=10)
            b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                e.handle('POST', '/api/books/{BOOK}/lessons/cs.affine-convex/progress', {{ step_index: 12 }}); return 1; }})()""")
            b.call("Page.navigate", url=srv.url + f"/lesson/{BOOK}/cs.affine-convex")
            b.wait("document.querySelector('[data-skim]')", timeout=20)
            assert "Optional at Aware" in b.js("document.querySelector('.step-kicker').textContent")
            b.js("document.querySelector('[data-skim]').click()")
            b.wait("document.querySelector('[data-aware]')?.textContent.includes('Marked as read')", timeout=10)
            status = b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                return e.handle('GET', '/api/books/{BOOK}/graph').topics.filter((t) => ['cs.affine-convex', 'cs.cones'].includes(t.id)).map((t) => t.status); }})()""")
            assert status == ["mastered", "available"]
        finally:
            b.close()
