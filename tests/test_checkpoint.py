"""Labs and checkpoints: content rules, the Chapter 2 lab and checkpoint content, and the engine's timing rules.

A checkpoint opens `delay_days` local days after the last of its prerequisites is first passed; a failed attempt's fresh
problem set opens `retake_days` later; a missed problem brings its topics' cards back; one pass completes labs and
checkpoints; and nothing ever requires them.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from studyengine import exercises as ex
from studyengine.content import ContentError, load_library
from studyengine.static_build import build
from _chrome import CHROME, Browser, StaticServer
from conftest import REPO

MML = "mathematics-for-ml"
DAY = 86_400_000
HOUR = 3_600_000
T0 = 1764612000000            # 2025-12-01 18:00 UTC; the tests pin the plan's time zone to UTC
CH2 = ["la.systems-matrices", "la.solving", "la.vector-spaces", "la.basis-rank", "la.linear-maps", "la.kernel-image-affine"]
LIB = load_library(REPO / "books")
B = LIB[MML]


def lesson(tid):
    return B.lessons[tid]


def qmap(tid):
    quiz = lesson(tid).exit_quiz()
    return {q.id: q for q in [*quiz.questions, *quiz.retake_questions]}


def step_q(tid, qid):
    from studyengine.content import iter_questions
    return next(q for q in iter_questions(lesson(tid)) if q.id == qid)


# ---------------------------------------------------------------- content rules

def _copy_books(tmp_path):
    shutil.copytree(REPO / "books", tmp_path / "books", ignore=shutil.ignore_patterns("source"))
    return tmp_path / "books"


def _problems(books):
    with pytest.raises(ContentError) as e:
        load_library(books)
    return e.value.problems


def _edit_graph(books, fn):
    g = books / MML / "curriculum" / "graph.yaml"
    data = yaml.safe_load(g.read_text())
    fn({t["id"]: t for t in data["topics"]})
    g.write_text(yaml.safe_dump(data, allow_unicode=True))


def _edit_lesson(books, tid, fn):
    f = books / MML / "lessons" / f"{tid}.yaml"
    data = yaml.safe_load(f.read_text())
    fn(data)
    f.write_text(yaml.safe_dump(data, allow_unicode=True))


def test_nothing_may_require_a_lab_or_checkpoint(tmp_path):
    books = _copy_books(tmp_path)
    _edit_graph(books, lambda t: t["ag.norms-inner"]["requires"].append("la.ch2-checkpoint"))
    assert any("ag.norms-inner" in p and "must never block" in p for p in _problems(books))


def test_checkpoint_needs_a_retake_set_of_the_same_size(tmp_path):
    books = _copy_books(tmp_path)
    _edit_lesson(books, "la.ch2-checkpoint", lambda d: d["steps"][-1].pop("retake_questions"))
    assert any("needs retake_questions" in p for p in _problems(books))
    books = _copy_books(tmp_path / "b")
    _edit_lesson(books, "la.ch2-checkpoint", lambda d: d["steps"][-1]["retake_questions"].pop())
    assert any("as many questions" in p for p in _problems(books))


def test_checkpoint_questions_must_say_what_they_cover(tmp_path):
    books = _copy_books(tmp_path)
    _edit_lesson(books, "la.ch2-checkpoint", lambda d: d["steps"][-1]["questions"][0].pop("covers"))
    assert any("must list the topics it covers" in p for p in _problems(books))
    books = _copy_books(tmp_path / "b")
    _edit_lesson(books, "la.ch2-checkpoint", lambda d: d["steps"][-1]["questions"][0].__setitem__("covers", ["ag.norms-inner"]))
    assert any("doesn't build on" in p for p in _problems(books))


def test_retakes_and_delays_are_only_for_checkpoints(tmp_path):
    books = _copy_books(tmp_path)
    _edit_lesson(books, "la.solving", lambda d: d["steps"][-1].__setitem__(
        "retake_questions", [{**q, "id": q["id"] + "-copy"} for q in d["steps"][-1]["questions"]]))
    assert any("only for checkpoints" in p for p in _problems(books))
    books = _copy_books(tmp_path / "b")
    _edit_graph(books, lambda t: t["la.ch2-lab"].__setitem__("delay_days", 2))
    assert any("only for checkpoints" in p for p in _problems(books))


# ---------------------------------------------------------------- the Chapter 2 content

def test_chapter_2_shape():
    lab, cp = B.topics["la.ch2-lab"], B.topics["la.ch2-checkpoint"]
    assert lab.kind == "lab" and cp.kind == "checkpoint" and cp.delay_days == 3 and cp.retake_days == 2
    ch2_lessons = sorted(t.id for t in B.topics.values() if t.chapter == 2 and t.kind == "lesson")
    assert sorted(cp.requires) == ch2_lessons == sorted(CH2), "the checkpoint waits for every Chapter 2 lesson"
    assert not any(r in ("la.ch2-lab", "la.ch2-checkpoint") for t in B.topics.values() for r in t.requires)
    quiz = lesson("la.ch2-checkpoint").exit_quiz()
    for qs in (quiz.questions, quiz.retake_questions):
        assert len(qs) == 6 and set().union(*(q.covers for q in qs)) == set(CH2), "each set touches every lesson"
    for a, b in zip(quiz.questions, quiz.retake_questions):
        assert a.covers == b.covers and a.kind == b.kind, "the two sets are parallel, problem by problem"
        assert a.id.startswith("ck2-a-") and b.id.startswith("ck2-b-") and a.id[6:] == b.id[6:]
    order = [q.covers[0] for q in quiz.questions]
    assert order != sorted(order, key=CH2.index), "mixed, not in lesson order"


def _rank(M):
    return np.linalg.matrix_rank(np.array(M, dtype=float))


def _in_span(cols, v):
    M = np.array(cols, dtype=float).T
    return _rank(M) == _rank(np.column_stack([M, v]))


def test_checkpoint_answer_keys():
    Q = qmap("la.ch2-checkpoint")
    for qid, A, b12 in [("ck2-a-solvable", [[1, 2, 1], [2, 5, 3], [1, 3, 2]], [1, 4]), ("ck2-b-solvable", [[1, 1, 2], [3, 4, 7], [2, 3, 5]], [2, 7])]:
        ok = [c for c in range(-20, 21) if _rank(np.column_stack([A, b12 + [c]])) == _rank(A)]
        assert _rank(A) == 2 and ok == [Q[qid].answer]
    for qid, A, Bm, (i, j) in [("ck2-a-inverse", [[2, 1], [5, 3]], [[1, 0], [1, 1]], (1, 0)), ("ck2-b-inverse", [[3, 2], [4, 3]], [[1, 1], [0, 1]], (0, 1))]:
        assert np.isclose(np.linalg.inv(A) @ np.array(Bm), np.linalg.inv(A) @ np.array(Bm)).all()
        assert np.isclose((np.linalg.inv(A) @ np.array(Bm))[i, j], Q[qid].answer)
    for qid, M, claims in [
        ("ck2-a-kerim", [[1, 0, 2, 1], [0, 1, 1, -1], [1, 1, 3, 0]],
         {"dimker": lambda M: 4 - _rank(M) == 2, "surj": lambda M: _rank(M) == 3, "inker": lambda M: not (np.array(M) @ [2, 1, -1, 0]).any(),
          "im111": lambda M: _in_span(np.array(M).T, [1, 1, 1]), "im123": lambda M: _in_span(np.array(M).T, [1, 2, 3])}),
        ("ck2-b-kerim", [[1, 2, 0, 1], [0, 0, 1, 1], [1, 2, 1, 2]],
         {"dimker1": lambda M: 4 - _rank(M) == 1, "inj": lambda M: _rank(M) == 4, "inker": lambda M: not (np.array(M) @ [1, 0, 1, -1]).any(),
          "im213": lambda M: _in_span(np.array(M).T, [2, 1, 3]), "im111": lambda M: _in_span(np.array(M).T, [1, 1, 1])}),
    ]:
        assert {k for k, f in claims.items() if f(M)} == set(Q[qid].answer), qid
    for qid, A, basis, right in [("ck2-a-change", [[1, 2], [0, 3]], [[1, 0], [1, 1]], [[1, 0], [0, 3]]),
                                 ("ck2-b-change", [[2, 0], [1, 1]], [[1, 0], [1, 1]], [[1, 0], [1, 2]])]:
        S = np.array(basis, dtype=float).T
        At = np.linalg.solve(S, np.array(A) @ S)
        assert np.allclose(At, right) and Q[qid].answer == "right"
        opts = {o.id: o.text for o in Q[qid].options}
        assert sum(1 for t in opts.values() if all(str(x) in t for x in np.array(right).ravel())) >= 1
    for qid, M, b, sols in [("ck2-a-general", [[1, 2, -1], [2, 4, 1]], [3, 3],
                             {"right1": ([2, 0, -1], [-2, 1, 0]), "right2": ([0, 1, -1], [-2, 1, 0]), "sign": ([2, 0, -1], [2, 1, 0]), "wrongp": ([3, 0, 0], [-2, 1, 0])}),
                            ("ck2-b-general", [[1, -1, 2], [3, -3, 7]], [1, 4],
                             {"right1": ([-1, 0, 1], [1, 1, 0]), "right2": ([0, 1, 1], [1, 1, 0]), "sign": ([-1, 0, 1], [1, -1, 0]), "wrongp": ([1, 0, 0], [1, 1, 0])})]:
        M = np.array(M)
        null_dim = 3 - _rank(M)
        good = {k for k, (p, d) in sols.items() if np.allclose(M @ p, b) and not (M @ np.array(d)).any() and null_dim == 1}
        assert good == set(Q[qid].answer), qid       # "unique" is wrong: there is a free variable (null_dim == 1)
    subsets = {   # by the subspace test, checked on concrete vectors
        "ck2-a-subspace": {"plane": True, "affine": False, "union": False, "span": True},
        "ck2-b-subspace": {"line": True, "half": False, "shifted": False, "diag": True},
    }
    for qid, truth in subsets.items():
        assert {k for k, v in truth.items() if v} == set(Q[qid].answer)
    assert (np.array([1, 0, 0]) * np.array([0, 1, 0])).sum() == 0 and 1 * 1 != 0   # x1x2=0 holds for both, not for the sum


def test_lab_answer_keys():
    X = np.array([[1, 1, 0, 3, 3], [0, 1, 0, 2, 1], [1, 0, 1, 2, 3]])
    y = np.array([2, 1, 2])
    w0, k1, k2 = np.array([1, 1, 1, 0, 0]), np.array([1, 2, 1, -1, 0]), np.array([2, 1, 1, 0, -1])
    assert np.array_equal(X @ w0, y) and not (X @ k1).any() and not (X @ k2).any() and _rank(X) == 3
    assert np.array_equal(X @ (w0 - k1), y) and np.array_equal(w0 - k1, [0, -1, 0, 1, 0])
    inputs = {"r12": [1, 2, 0, 5, 4], "e1": [1, 0, 0, 0, 0], "r3x2": [2, 0, 2, 4, 6], "e4": [0, 0, 0, 1, 0], "r2m3": [-1, 1, -1, 0, -2]}
    det = {k for k, x in inputs.items() if _rank(np.vstack([X, x])) == 3}
    assert det == set(step_q("la.ch2-lab", "lab2-determined").answer)
    for k in det:                                              # all fits agree there
        x = np.array(inputs[k])
        assert x @ w0 == x @ (w0 + 3 * k1 - 2 * k2)
    Xc, yc = np.array([[1, 2, 1], [2, 4, 0], [3, 6, 1]]), np.array([4, 6, 10])
    fits = {k for k, w in {"w301": [3, 0, 1], "wm121": [-1, 2, 1], "w311": [3, 1, 1], "w110": [1, 1, 0]}.items() if np.array_equal(Xc @ w, yc)}
    assert fits == set(step_q("la.ch2-lab", "lab2-collinear").answer)
    assert step_q("la.ch2-lab", "lab2-lora-count").answer == 16 * (768 + 3072)
    dW = np.outer([1, 2, 0], [1, -1, 0, 2])
    unt = {k for k, x in {"x1100": [1, 1, 0, 0], "x0050": [0, 0, 5, 0], "x200m1": [2, 0, 0, -1], "x1000": [1, 0, 0, 0]}.items() if not (dW @ x).any()}
    assert unt == set(step_q("la.ch2-lab", "lab2-lora-untouched").answer)
    reach = {k for k, v in {"o240": [2, 4, 0], "o001": [0, 0, 1], "o121": [1, 2, 1], "om1m20": [-1, -2, 0]}.items() if _in_span(dW.T, v)}
    assert reach == set(step_q("la.ch2-lab", "lab2-lora-image").answer)
    Q = qmap("la.ch2-lab")
    assert Q["lab2-exit-dim"].answer == 200 - 50 and Q["lab2-exit-predict"].answer == 3 * 2 - 5
    assert Q["lab2-exit-dup"].answer == "sum" and set(Q["lab2-exit-lora"].answer) == {"rank", "image", "kernel"}
    assert 8 * (4096 + 4096) == 65536 and Fraction(65536, 4096 * 4096) < Fraction(4, 1000)   # "65,536 ... under 0.4%"
    assert abs(61440 / (768 * 3072) - 0.026) < 0.001                                # "about 2.6%"


# ---------------------------------------------------------------- the lab's exercises

EXDIR = REPO / "books" / MML / "exercises" / "code"
REF7 = (EXDIR / "la07-perfect-fits" / "solution_reference.py").read_text()
REF8 = (EXDIR / "la08-low-rank" / "solution_reference.py").read_text()
MISTAKES = {
    ("la07-perfect-fits", "always says determined"): (
        "    return _rank(np.vstack([X, np.asarray(x_new, dtype=float)]), tol) == _rank(X, tol)", "    return True"),
    ("la07-perfect-fits", "prediction even when not determined"): (
        "    if fits is None or not determined(X, x_new, tol):\n        return None\n    return float",
        "    if fits is None:\n        return None\n    return float"),
    ("la07-perfect-fits", "disagreeing fits are the same fit"): ("    return w0, w0 + k", "    return w0, w0.copy()"),
    ("la07-perfect-fits", "kernel sign error"): ("        N[j, k] = -1.0", "        N[j, k] = 1.0"),
    ("la07-perfect-fits", "never reports inconsistent data"): ("    if d in piv:\n        return None\n", ""),
    ("la08-low-rank", "params counted as r*m*n"): ("    return m * n, r * (m + n)", "    return m * n, r * m * n"),
    ("la08-low-rank", "image basis is all of B"): ("    D = update(B, A)\n    return D[:, _rref(D, tol)[1]]",
                                                   "    return np.asarray(B, dtype=float)"),
    ("la08-low-rank", "kernel of A instead of BA"): ("    return _kernel(update(B, A), tol)", "    return _kernel(np.asarray(A, dtype=float), tol)"),
    ("la08-low-rank", "can_change ignores v"): (
        "    return _rank(np.column_stack([D, np.asarray(v, dtype=float)]), tol) == _rank(D, tol)", "    return True"),
}


@pytest.mark.parametrize("key", MISTAKES, ids=[f"{e}:{l}" for e, l in MISTAKES])
def test_lab_exercises_reject_mistakes(tmp_path, key):
    ex_id, label = key
    ref = REF7 if ex_id.startswith("la07") else REF8
    old, new = MISTAKES[key]
    assert old in ref, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    assert not ex.run(B.exercises[ex_id], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


@pytest.mark.parametrize("ex_id,expect", [
    ("la07-perfect-fits", ["differ by 2 free directions", "X @ (w0 + K @ [3, -1]) == y: True", "determined? True  prediction: 3.0",
                           "determined? False  prediction: None"]),
    ("la08-low-rank", ["(16777216, 65536)", "inputs it leaves alone: (4, 3)", "True False"]),
])
def test_lab_reference_starter_and_example(tmp_path, ex_id, expect):
    d, e = EXDIR / ex_id, B.exercises[ex_id]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in expect:
        assert s in out, (s, out)
    if ex_id.startswith("la07"):
        a, b = out.strip().splitlines()[-1].removeprefix("two perfect fits predict ").split(" and ")
        assert float(a) != float(b)


# ---------------------------------------------------------------- engine behaviour

@pytest.fixture(scope="module")
def page(tmp_path_factory):
    if CHROME is None:
        pytest.skip("needs Chrome")
    out = build(REPO, tmp_path_factory.mktemp("site") / "dist", [MML])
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
      window.A = '/api/books/{MML}';
      H('PUT', '/api/plan', {{ timezone: 'UTC' }});
      window.answersFor = (qs, wrong = {{}}) => Object.fromEntries(qs.map((x) => [x.id,
        {{ response: x.id in wrong ? wrong[x.id] : x.kind === 'proof' ? {{ text: 'p', checked: x.rubric.map((_, i) => i) }} : x.answer }}]));
      window.pass = (t) => H('POST', A + '/lessons/' + t + '/exit', {{ answers: answersFor(LIB.books['{MML}'].lessons[t].steps.at(-1).questions) }});
      window.node = (t) => H('GET', A + '/graph').topics.find((x) => x.id === t);
      window.err = (f) => {{ try {{ f(); return null; }} catch (e) {{ return [e.status, e.message]; }} }};
      window.served = () => H('GET', A + '/lessons/la.ch2-checkpoint').lesson.steps.at(-1).questions.map((q) => q.id);
      window.set = (prefix) => LIB.books['{MML}'].lessons['la.ch2-checkpoint'].steps.at(-1)[prefix === 'b' ? 'retake_questions' : 'questions'];
      true""")


def finish_chapter(page):
    page.js(f"{json.dumps(CH2)}.forEach((t) => pass(t))")


def test_checkpoint_waits_three_days_and_never_blocks(page):
    fresh(page)
    assert page.js("node('la.ch2-checkpoint').status") == "locked"
    assert page.js("node('la.ch2-checkpoint').study.checkpoint.opens_on") is None
    finish_chapter(page)                                                   # all six passed on 2025-12-01
    assert page.js("node('la.ch2-lab').status") == "available"
    assert page.js("node('ag.norms-inner').status") == "available"         # Chapter 3 is never held back
    cp = page.js("node('la.ch2-checkpoint')")
    assert cp["status"] == "locked" and cp["study"]["checkpoint"]["opens_on"] == "2025-12-04" and cp["passes_needed"] == 1
    st, msg = page.js("err(() => H('GET', A + '/lessons/la.ch2-checkpoint'))")
    assert st == 403 and "opens on 2025-12-04" in msg
    assert page.js("H('GET', '/api/stats').next_topic['mathematics-for-ml']") == "la.ch2-lab"   # the lab comes first
    page.js(f"CLOCK = {T0} + 2 * {DAY} + 5 * {HOUR} + 59 * 60000")         # 2025-12-03 23:59 UTC
    assert page.js("node('la.ch2-checkpoint').status") == "locked"
    page.js(f"CLOCK += 2 * 60000")                                          # 2025-12-04 00:01 UTC
    cp = page.js("node('la.ch2-checkpoint')")
    assert cp["status"] == "available" and cp["study"]["checkpoint"]["open"]
    assert page.js("H('GET', '/api/stats').next_topic['mathematics-for-ml']") != "la.ch2-checkpoint"  # offered on Today instead
    assert page.js("served()") == [q.id for q in lesson("la.ch2-checkpoint").exit_quiz().questions]


def test_opening_waits_for_the_last_lesson(page):
    fresh(page)
    page.js(f"{json.dumps(CH2[:-1])}.forEach((t) => pass(t))")
    page.js(f"CLOCK += 5 * {DAY}; pass('{CH2[-1]}')")                     # the last lesson five days later
    assert page.js("node('la.ch2-checkpoint').study.checkpoint.opens_on") == "2025-12-09"


def test_a_missed_problem_brings_cards_back_and_a_fresh_set_opens_later(page):
    fresh(page)
    finish_chapter(page)
    page.js(f"""CLOCK = {T0} + 3 * {DAY};
      const s = E.getState(); for (const c of Object.values(s.cards)) c.card.due = CLOCK + 30 * {DAY}; E.replaceState(s); true""")
    wrong = {"ck2-a-change": "same", "ck2-a-general": ["sign", "unique"]}
    r = page.js(f"H('POST', A + '/lessons/la.ch2-checkpoint/exit', {{ answers: answersFor(set('a'), {json.dumps(wrong)}) }})")
    assert not r["passed"] and r["score"] == pytest.approx((4 + 0.2) / 6)
    assert r["checkpoint"]["revisit"] == ["la.linear-maps", "la.solving"]
    assert r["checkpoint"]["retake_on"] == "2025-12-06" and not r["checkpoint"]["retake_open"]
    due = page.js("Object.values(E.getState().cards).map((c) => [c.topic, c.card.due <= CLOCK])")
    assert {t for t, d in due if d} == {"la.linear-maps", "la.solving"}, "only the missed topics' cards come back"
    assert page.js("node('la.ch2-checkpoint').status") == "practising"
    assert page.js("served()")[0].startswith("ck2-a-"), "the attempted set (with its answers) stays until the retake opens"
    st, msg = page.js("err(() => H('POST', A + '/lessons/la.ch2-checkpoint/exit', { answers: answersFor(set('b')) }))")
    assert st == 403 and "2025-12-06" in msg
    page.js(f"CLOCK += 2 * {DAY}")
    assert all(q.startswith("ck2-b-") for q in page.js("served()")), "fresh numbers"
    st, _ = page.js("err(() => H('POST', A + '/lessons/la.ch2-checkpoint/exit', { answers: answersFor(set('a')) }))")
    assert st == 422, "only the served set is accepted"
    r = page.js("H('POST', A + '/lessons/la.ch2-checkpoint/exit', { answers: answersFor(set('b')) })")
    assert r["passed"] and r["status"] == "mastered" and r["checkpoint"]["revisit"] == []


def test_one_pass_completes_the_lab(page):
    fresh(page)
    finish_chapter(page)
    r = page.js("pass('la.ch2-lab')")
    assert r["passed"] and r["status"] == "mastered" and r["passes_needed"] == 1 and r["cards_introduced"] == 3
    assert "checkpoint" not in r


def test_depth_follows_the_chapter_and_can_be_overridden(page):
    fresh(page)
    assert page.js("node('la.ch2-lab').study") | {} == {
        "level": "master", "source": "chapter", "recommended": None, "path": None, "kind": "lab", "required": True}
    page.js(f"{json.dumps(CH2)}.forEach((t) => H('PUT', A + '/topics/' + t + '/level', {{ level: 'working' }}))")
    lab, cp = page.js("node('la.ch2-lab').study"), page.js("node('la.ch2-checkpoint').study")
    assert lab["level"] == "working" and lab["required"] is False, "at Working the lab is only suggested"
    assert cp["level"] == "working" and cp["required"] is True, "at Working the checkpoint still counts"
    finish_chapter(page)
    assert page.js("H('GET', '/api/stats').next_topic['mathematics-for-ml']") != "la.ch2-lab"
    page.js("H('PUT', A + '/topics/la.basis-rank/level', { level: 'master' })")      # the deepest lesson level wins
    assert page.js("node('la.ch2-lab').study.level") == "master"
    page.js(f"{json.dumps(CH2)}.forEach((t) => H('PUT', A + '/topics/' + t + '/level', {{ level: 'aware' }}))")
    assert page.js("node('la.ch2-checkpoint').study.required") is False
    page.js("H('PUT', A + '/topics/la.ch2-checkpoint/level', { level: 'master' })")
    cp = page.js("node('la.ch2-checkpoint').study")
    assert cp["source"] == "you" and cp["required"] is True


def test_reset_starts_the_checkpoint_over(page):
    fresh(page)
    finish_chapter(page)
    page.js(f"CLOCK += 3 * {DAY}; H('POST', A + '/lessons/la.ch2-checkpoint/exit', {{ answers: answersFor(set('a'), {{ 'ck2-a-change': 'same', 'ck2-a-inverse': 0 }}) }})")
    page.js("H('POST', A + '/lessons/la.ch2-checkpoint/reset')")
    c = page.js("node('la.ch2-checkpoint').study.checkpoint")
    assert c["attempts"] == 0 and c["retake_open"] and page.js("served()")[0].startswith("ck2-a-")


# ---------------------------------------------------------------- the real site

@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_today_and_lessons_in_the_browser(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/plan")
        try:
            b.call("Emulation.setDeviceMetricsOverride", width=1280, height=900, deviceScaleFactor=1, mobile=False)
            b.wait("document.querySelector('main .page')")
            b.js("localStorage.setItem('textbook-study-welcomed', '1')")
            drive = lambda shift_days: b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                const lib = await (await fetch('/data/library.json')).json();
                for (const t of {json.dumps(CH2)}) {{ const q = lib.books['{MML}'].lessons[t].steps.at(-1).questions;
                  try {{ e.handle('POST', '/api/books/{MML}/lessons/' + t + '/exit', {{ answers: Object.fromEntries(q.map((x) => [x.id,
                    {{ response: x.kind === 'proof' ? {{ text: 'p', checked: x.rubric.map((_, i) => i) }} : x.answer, confidence: 'medium' }}])) }}); }} catch (err) {{}} }}
                const s = e.getState(), d = {shift_days} * 86400000;
                for (const x of s.exits) x.ts -= d; for (const l of Object.values(s.lessons)) {{ l.started -= d; if (l.completed) l.completed -= d; }}
                e.replaceState(s); return 1; }})()""")
            drive(0)
            b.call("Page.navigate", url=srv.url + "/"); time.sleep(1.2)
            assert "Opens on" in b.js("document.querySelector('[data-checkpoint-wait]')?.textContent || ''")
            assert b.js("document.querySelectorAll('.checkpoint-card').length") == 0
            drive(4)                                                       # pretend the chapter was finished 4 days ago
            b.call("Page.navigate", url=srv.url + "/"); time.sleep(1.2)
            card = b.js("document.querySelector('.checkpoint-card')?.textContent || ''")
            assert "Chapter 2 checkpoint is ready" in card and "25 minutes" in card
            assert "Start the lab" in b.js("document.querySelector('.sheet.next:not(.checkpoint-card)').textContent")
            Path(tmp_path / "today.png").write_bytes(base64.b64decode(b.call("Page.captureScreenshot")["data"]))
            for topic, n in [("la.ch2-lab", len(lesson("la.ch2-lab").steps)), ("la.ch2-checkpoint", 2)]:
                for i in range(n):
                    b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
                        try {{ e.handle('POST', '/api/books/{MML}/lessons/{topic}/progress', {{ step_index: {i} }}); }} catch (err) {{}} return 1; }})()""")
                    b.call("Page.navigate", url=srv.url + f"/lesson/{MML}/{topic}"); time.sleep(1.0)
                    assert b.js("document.querySelectorAll('.katex-error').length") == 0, (topic, i, b.js(
                        "[...document.querySelectorAll('.katex-error')].map((e) => e.textContent.slice(0, 80))"))
                    assert not b.js("document.documentElement.scrollWidth > document.documentElement.clientWidth"), (topic, i)
            assert "One pass completes the checkpoint" in b.js("document.querySelector('#step').textContent")
            assert b.js("document.querySelectorAll('#step [data-submit]').length") == 1
            b.call("Page.navigate", url=srv.url + f"/roadmap/{MML}"); time.sleep(1.2)
            assert b.js("document.querySelector('.map-node[data-id=\"la.ch2-checkpoint\"]').dataset.kind") == "checkpoint"
            assert b.js("document.querySelector('.map-node[data-id=\"la.ch2-lab\"] .map-badge').textContent") == "Lab"
        finally:
            b.close()


# ---------------------------------------------------------------- Chapter 3 lab and checkpoint

CH3 = ["ag.norms-inner", "ag.orthogonality", "ag.projections", "ag.rotations"]


def test_chapter_3_shape():
    lab, cp = B.topics["ag.ch3-lab"], B.topics["ag.ch3-checkpoint"]
    assert lab.kind == "lab" and cp.kind == "checkpoint" and cp.delay_days == 3 and cp.retake_days == 2
    ch3_lessons = sorted(t.id for t in B.topics.values() if t.chapter == 3 and t.kind == "lesson")
    assert sorted(cp.requires) == ch3_lessons == sorted(CH3), "the checkpoint waits for every Chapter 3 lesson"
    assert not any(r in ("ag.ch3-lab", "ag.ch3-checkpoint") for t in B.topics.values() for r in t.requires)
    quiz = lesson("ag.ch3-checkpoint").exit_quiz()
    for qs in (quiz.questions, quiz.retake_questions):
        assert len(qs) == 6 and set().union(*(q.covers for q in qs)) == set(CH3), "each set touches every lesson"
    for a, b in zip(quiz.questions, quiz.retake_questions):
        assert a.covers == b.covers and a.kind == b.kind, "the two sets are parallel, problem by problem"
        assert a.id.startswith("ck3-a-") and b.id.startswith("ck3-b-") and a.id[6:] == b.id[6:]
    order = [q.covers[0] for q in quiz.questions]
    assert order != sorted(order, key=CH3.index), "mixed, not in lesson order"


def _angle(x, y, A):
    x, y, A = (np.asarray(v, float) for v in (x, y, A))
    return np.degrees(np.arccos(x @ A @ y / np.sqrt((x @ A @ x) * (y @ A @ y))))


def _opts(qq, parse):
    return {o.id: parse(o.text) for o in qq.options}


def _vec(text):
    import re
    m = re.search(r"\(([-0-9., ]+)\)", text)
    v = np.array([float(t) for t in m.group(1).split(",")])
    if "\\tfrac13" in text:
        v = v / 3
    elif "3\\sqrt2" in text:
        v = v / (3 * np.sqrt(2))
    elif "\\sqrt{66}" in text:
        v = v / np.sqrt(66)
    elif "\\sqrt5" in text:
        v = v / np.sqrt(5)
    elif "\\sqrt2" in text:
        v = v / np.sqrt(2)
    return v


def test_ch3_checkpoint_answer_keys():
    Q = qmap("ag.ch3-checkpoint")
    assert np.isclose(_angle([1, 0], [0, 1], [[2, 1], [1, 2]]), Q["ck3-a-angle"].answer)
    assert np.isclose(_angle([1, 0], [1, 1], [[1, -1], [-1, 4]]), Q["ck3-b-angle"].answer) and np.isclose(_angle([1, 0], [1, 1], np.eye(2)), 45)
    assert np.linalg.eigvalsh([[1, -1], [-1, 4]]).min() > 0 and np.linalg.eigvalsh([[2, 1], [1, 2]]).min() > 0
    for qid, n, x in [("ck3-a-distance", [1, -2, 2], [3, 1, 4]), ("ck3-b-distance", [2, 1, -2], [1, 2, -1])]:
        n, x = np.array(n, float), np.array(x, float)
        Ub = np.linalg.svd(n[None])[2][1:].T                     # a basis of the plane, independent of the lesson's method
        p = Ub @ np.linalg.lstsq(Ub, x, rcond=None)[0]
        assert np.isclose(np.linalg.norm(x - p), Q[qid].answer)
    R1 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]); R2 = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]); R3 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    v = np.array([1, 2, 3])
    for qid, R in [("ck3-a-rotate", R2), ("ck3-b-rotate", R1)]:
        hits = {k for k, w in _opts(Q[qid], _vec).items() if np.allclose(w, R @ v)}
        assert hits == {Q[qid].answer}
    assert np.allclose(_vec("$(-3, 2, 1)$"), R2.T @ v) and np.allclose(_vec("$(1, 3, -2)$"), R1.T @ v)
    assert np.allclose(R1 @ v, [1, -3, 2]) and np.allclose(R3 @ v, [-2, 1, 3])
    for qid, Bm, x, k in [("ck3-a-coords", [[1, 1, 1], [1, -1, 0], [1, 1, -2]], [2, 0, 4], 2),
                          ("ck3-b-coords", [[1, 0, 1], [1, 1, -1], [-1, 2, 1]], [2, 3, -1], 1)]:
        Bm = np.array(Bm, float).T
        G = Bm.T @ Bm
        assert np.allclose(G, np.diag(np.diag(G))), "pairwise orthogonal"
        assert np.isclose(np.linalg.solve(Bm, x)[k], Q[qid].answer)
    pd = lambda M: np.allclose(M, M.T) and np.linalg.eigvalsh(M).min() > 0
    for qid in ("ck3-a-inner", "ck3-b-inner"):
        mats = {o.id: np.array([[float(t) for t in row.split("&")] for row in
                                o.text.split("bmatrix}")[1].rsplit("\\end", 1)[0].split("\\\\")]) for o in Q[qid].options}
        assert {k for k, M in mats.items() if pd(M)} == set(Q[qid].answer)
    for qid, b1, b2 in [("ck3-a-gs", [2, 1, 2], [1, 1, 0]), ("ck3-b-gs", [1, 2, 2], [0, 1, 1])]:
        b1, b2 = np.array(b1, float), np.array(b2, float)
        u = b2 - (b2 @ b1) / (b1 @ b1) * b1
        c2 = u / np.linalg.norm(u)
        opts = _opts(Q[qid], _vec)
        assert {k for k, w in opts.items() if np.allclose(w, c2)} == {Q[qid].answer}
        assert all(np.isclose(np.linalg.norm(w), 1) for w in opts.values()), "every option is a unit vector"
        w = b2 - (b2 @ b1) / np.linalg.norm(b1) * b1
        assert np.allclose(opts["nodiv"], w / np.linalg.norm(w)) and np.allclose(opts["sign"], -c2)


def test_ch3_lab_answer_keys():
    from studyengine.content import iter_questions
    Q = {qq.id: qq for qq in iter_questions(lesson("ag.ch3-lab"))}
    fit = lambda t, y: np.linalg.lstsq(np.c_[np.ones(len(t)), t], np.asarray(y, float), rcond=None)[0]
    assert np.allclose(fit([0, 1, 2], [1, 2, 4]), [5 / 6, 1.5])
    assert np.isclose(fit([0, 1, 2, 3], [1, 1, 2, 4])[1], Q["lab3-slope"].answer)
    assert np.isclose(fit([0, 1, 2], [2, 1, 3])[1], Q["lab3-exit-slope"].answer)
    rng = np.random.default_rng(4)
    for _ in range(20):                                       # the residual facts, on random data
        t, y = rng.normal(size=8), rng.normal(size=8)
        X = np.c_[np.ones(8), t]
        w = fit(t, y); r = y - X @ w
        assert abs(r.sum()) < 1e-9 and np.allclose(X.T @ r, 0) and np.any(np.abs(r) > 1e-6)
        X2 = np.c_[X, t ** 2]
        r2 = y - X2 @ np.linalg.lstsq(X2, y, rcond=None)[0]
        assert r2 @ r2 <= r @ r + 1e-12
    assert set(Q["lab3-residual"].answer) == {"sum", "orth", "more"} and Q["lab3-pre"].answer == "zero"
    P = np.array([[-3, -1], [-1, -1], [1, 0], [3, 2.]])
    assert np.allclose(P.sum(0), 0) and np.sum(P * P) == 26
    lost = lambda deg: np.sum(P * P) - np.sum((P @ [np.cos(np.radians(deg)), np.sin(np.radians(deg))]) ** 2)
    choices = {"a0": 0, "a30": 30, "a45": 45, "a90": 90}
    assert min(choices, key=lambda k: lost(choices[k])) == Q["lab3-best-angle"].answer
    assert np.allclose([lost(0), lost(30), lost(45), lost(90)], [6, 0.8397, 3, 20], atol=1e-3)
    best = min(np.arange(0, 180, 0.01), key=lost)
    assert abs(best - 27.5) < 0.05 and abs(lost(best) - 0.79) < 0.01
    lam = P @ np.array([1, 1]) / np.sqrt(2)
    assert np.allclose(lam, np.array([-4, -2, 1, 5]) / np.sqrt(2)) and np.isclose(26 - lam @ lam, Q["lab3-lost"].answer)
    # regression line and compression line differ for these points
    w = fit(P[:, 0], P[:, 1])
    assert abs(np.degrees(np.arctan(w[1])) - best) > 0.5          # 26.57° vs 27.50°
    assert 20 - (4 + 9 + 1) == Q["lab3-exit-lost"].answer
    cos = lambda x, y: np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y)
    q = np.array([1, 1.]); items = {"a": [3, 3.], "b": [1, 0.], "c": [0, 2.]}
    cs = {k: cos(q, v) for k, v in items.items()}; ds = {k: np.linalg.norm(q - v) for k, v in items.items()}
    assert max(cs, key=cs.get) == "a" and min(ds, key=ds.get) == "b" and q @ items["c"] != 0
    un = {k: np.array(v) / np.linalg.norm(v) for k, v in items.items()}
    assert min(un, key=lambda k: np.linalg.norm(q / np.linalg.norm(q) - un[k])) == "a"
    assert set(Q["lab3-similar"].answer) == {"cos-a", "dist-b", "unit"}
    assert np.isclose(cos([1, 2, 2], [2, 2, 1]), Q["lab3-exit-cos"].answer, atol=1e-4)
    assert np.isclose(2 - 2 * 0.8, Q["lab3-exit-unit"].answer) and np.isclose(cos([2, 1, 0], [4, 2, 0]), 1)
    assert set(Q["lab3-exit-facts"].answer) == {"more", "spread"}


MISTAKES3 = {
    "design matrix without the ones column": ("    return np.column_stack([t ** k for k in range(degree + 1)])",
                                              "    return np.column_stack([t ** k for k in range(1, degree + 2)])"),
    "fit drops the extra equations": ("    return np.linalg.solve(X.T @ X, X.T @ np.asarray(y, dtype=float))",
                                      "    k = X.shape[1]\n    return np.linalg.solve(X[:k], np.asarray(y, dtype=float)[:k])"),
    "compress without normalizing b": ("    b = b / np.linalg.norm(b)\n", ""),
    "error returns the kept part": ("    return float(np.sum((np.asarray(X, dtype=float) - rec) ** 2))", "    return float(np.sum(rec ** 2))"),
    "best direction is the worst one": ("    phi = 0.5 * np.arctan2(2 * S[0, 1], S[0, 0] - S[1, 1])", "    phi = 0.5 * np.arctan2(2 * S[0, 1], S[1, 1] - S[0, 0])"),
    "best direction without halving": ("    phi = 0.5 * np.arctan2(2 * S[0, 1], S[0, 0] - S[1, 1])", "    phi = np.arctan2(2 * S[0, 1], S[0, 0] - S[1, 1])"),
    "best direction by the mean": ("    S = X.T @ X\n", "    m = X.mean(axis=0)\n    return m / np.linalg.norm(m)\n    S = X.T @ X\n"),
    "cosine without norms": ("    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))", "    return float(x @ y)"),
    "most similar by distance": ("    return int(np.argmax([cosine_similarity(q, d) for d in D]))",
                                 "    return int(np.argmin([np.linalg.norm(np.asarray(q) - d) for d in D]))"),
    "most similar by |cosine|": ("    return int(np.argmax([cosine_similarity(q, d) for d in D]))",
                                 "    return int(np.argmax([abs(cosine_similarity(q, d)) for d in D]))"),
}


@pytest.mark.parametrize("label", MISTAKES3)
def test_ag05_rejects_mistake(tmp_path, label):
    ref = (EXDIR / "ag05-ml-geometry" / "solution_reference.py").read_text()
    old, new = MISTAKES3[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    assert not ex.run(B.exercises["ag05-ml-geometry"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_ag05_reference_starter_and_example(tmp_path):
    d, e = EXDIR / "ag05-ml-geometry", B.exercises["ag05-ml-geometry"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["line: [0.5 1. ]  residual sum: 0.0", "degree 1 training error: 1.0", "error at 45 deg: 3.0",
              "best direction (deg): 27.5  error: 0.7934", "cos((1,2,2), (2,2,1)) = 0.888889", "most similar to (1, 1): 1"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_compress2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'compress2', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            pts = [[-3, -1], [-1, -1], [1, 0], [3, 2]]
            for ang, lost in [(0, "6"), (30, "0.84"), (45, "3"), (90, "20"), (27, "0.8")]:
                r = mount({"points": pts, "angle": ang})
                assert r["lost"] == lost and float(r["kept"]) + float(r["lost"]) == pytest.approx(26, abs=0.011), (ang, r)
            assert "Total Σ‖xᵢ‖² = 26" in r["text"]
            r = b.js("""(() => { const s = document.querySelector('.widget input[type=range]'); s.value = '28'; s.dispatchEvent(new Event('input'));
                const r = document.querySelector('.readout'); return [r.dataset.angle, r.dataset.lost]; })()""")
            assert r == ["28", "0.8"], r
        finally:
            b.close()


# ---------------------------------------------------------------- Chapter 4 lab and checkpoint

CH4 = ["md.det-trace", "md.eigen", "md.cholesky-diag", "md.svd", "md.approx"]


def test_chapter_4_shape():
    lab, cp = B.topics["md.ch4-lab"], B.topics["md.ch4-checkpoint"]
    assert lab.kind == "lab" and cp.kind == "checkpoint" and cp.delay_days == 3 and cp.retake_days == 2
    ch4_lessons = sorted(t.id for t in B.topics.values() if t.chapter == 4 and t.kind == "lesson")
    assert sorted(cp.requires) == ch4_lessons == sorted(CH4), "the checkpoint waits for every Chapter 4 lesson"
    assert not any(r in ("md.ch4-lab", "md.ch4-checkpoint") for t in B.topics.values() for r in t.requires)
    quiz = lesson("md.ch4-checkpoint").exit_quiz()
    for qs in (quiz.questions, quiz.retake_questions):
        assert len(qs) == 6 and set().union(*(q.covers for q in qs)) == set(CH4), "each set touches every lesson"
    for a, b in zip(quiz.questions, quiz.retake_questions):
        assert a.covers == b.covers and a.kind == b.kind, "the two sets are parallel, problem by problem"
        assert a.id.startswith("ck4-a-") and b.id.startswith("ck4-b-") and a.id[6:] == b.id[6:]
        if a.kind == "multi":
            assert [o.id for o in a.options] == [o.id for o in b.options] and a.answer == b.answer
    order = [q.covers[0] for q in quiz.questions]
    assert order != sorted(order, key=CH4.index), "mixed, not in lesson order"


def _row_reduce_det(M):
    """Determinant by adding multiples of rows only (no swaps, no scaling), in exact fractions."""
    A = [[Fraction(x) for x in row] for row in M]
    n = len(A)
    for j in range(n):
        assert A[j][j] != 0, "no row swaps needed"
        for i in range(j + 1, n):
            f = A[i][j] / A[j][j]
            A[i] = [a - f * b for a, b in zip(A[i], A[j])]
    d = Fraction(1)
    for j in range(n):
        d *= A[j][j]
    return d, [A[j][j] for j in range(n)]


def test_ch4_checkpoint_answer_keys():
    Q = qmap("md.ch4-checkpoint")
    sv = lambda M: np.linalg.svd(np.asarray(M, float), compute_uv=False)
    for qid, M, want in [("ck4-a-svd", [[1, 1], [1, -1], [1, 1]], [2, np.sqrt(2)]), ("ck4-b-svd", [[1, 1], [2, -2], [1, 1]], [2 * np.sqrt(2), 2])]:
        assert np.allclose(sv(M), want) and np.isclose(sv(M)[-1], Q[qid].answer, atol=1e-4)
    assert np.allclose(np.array([[1, 1], [1, -1], [1, 1]]).T @ np.array([[1, 1], [1, -1], [1, 1]]), [[3, 1], [1, 3]])
    assert np.allclose(np.array([[1, 1], [2, -2], [1, 1]]).T @ np.array([[1, 1], [2, -2], [1, 1]]), [[6, -2], [-2, 6]])
    for qid, M, c, diag in [("ck4-a-det", [[1, 2, 0, 1], [2, 5, 1, 2], [0, 1, 3, 1], [1, 2, 0, 3]], 3, [1, 1, 2, 2]),
                            ("ck4-b-det", [[1, 1, 2, 0], [2, 3, 4, 1], [1, 2, 5, 3], [0, 1, 2, 4]], 2, [1, 1, 3, Fraction(5, 3)])]:
        d, piv = _row_reduce_det(M)
        assert piv == diag and np.isclose(float(d), np.linalg.det(M))
        assert np.isclose(np.linalg.det(c * np.linalg.inv(M)), Q[qid].answer) and np.isclose(c ** 4 / float(d), Q[qid].answer)
    for qid, s, k in [("ck4-a-approx", [6, 4, 1, 0], 1), ("ck4-b-approx", [5, 3, 2, 0], 2)]:
        rng = np.random.default_rng(3)
        U, _ = np.linalg.qr(rng.normal(size=(4, 4))); V, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        A = U @ np.diag(s) @ V.T
        claims = {"rank": np.linalg.matrix_rank(A) == 3, "norm": np.isclose(np.linalg.norm(A, 2), s[0]),
                  "best": np.isclose(np.linalg.norm(A - (U[:, :k] * s[:k]) @ V[:, :k].T, 2), s[k]) and all(
                      np.linalg.norm(A - rng.normal(size=(4, k)) @ rng.normal(size=(k, 4)), 2) >= s[k] - 1e-9 for _ in range(200)),
                  "det": np.isclose(abs(np.linalg.det(A)), np.prod(s[:3])), "inv": abs(np.linalg.det(A)) > 1e-9}
        assert {c for c, ok in claims.items() if ok} == set(Q[qid].answer)
    for qid, M, want in [("ck4-a-chol", [[4, -2, 2], [-2, 10, -7], [2, -7, 9]], [[2, 0, 0], [-1, 3, 0], [1, -2, 2]]),
                         ("ck4-b-chol", [[9, 3, -3], [3, 5, 1], [-3, 1, 6]], [[3, 0, 0], [1, 2, 0], [-1, 1, 2]])]:
        L = np.linalg.cholesky(M)
        assert np.allclose(L, want) and np.isclose(L[2, 1], Q[qid].answer)
        wrong = (M[2][1] + L[2, 0] * L[1, 0]) / L[1, 1]
        assert np.isclose(wrong, {"ck4-a-chol": -8 / 3, "ck4-b-chol": 0}[qid])
    for qid, M, lam, vec in [("ck4-a-eig", [[2, 1, 0], [0, 2, 0], [0, 0, 2]], 2, [1, 0, 0]), ("ck4-b-eig", [[3, 0, 0], [0, 3, 1], [0, 0, 3]], 3, [0, 1, 0])]:
        M = np.array(M, float)
        geo = 3 - np.linalg.matrix_rank(M - lam * np.eye(3))
        claims = {"only": np.allclose(np.linalg.eigvals(M), lam), "dim": geo == 3, "diag": geo == 3,
                  "det": np.isclose(np.linalg.det(M), lam ** 3), "vec": np.allclose(M @ vec, lam * np.array(vec))}
        assert geo == 2 and {c for c, ok in claims.items() if ok} == set(Q[qid].answer)
    for qid, M, n in [("ck4-a-power", [[1, 2], [2, 1]], 5), ("ck4-b-power", [[2, 1], [1, 2]], 4)]:
        M = np.array(M, float)
        w, P = np.linalg.eigh(M)
        assert np.allclose(P @ np.diag(w ** n) @ P.T, np.linalg.matrix_power(M, n))
        assert np.isclose(np.linalg.matrix_power(M, n)[0, 1], Q[qid].answer)
    assert np.allclose(sorted(np.linalg.eigvalsh([[1, 2], [2, 1]])), [-1, 3]) and np.isclose(0.5 * (3 ** 5 - 1), 121)


def _ch4_table():
    F = np.array([[2, 0], [2, 1], [1, 0], [0, 2], [1, 2], [0, 1]], float)
    G = np.array([[2, 0], [2, 1], [1, 2], [0, 2], [1, 1]], float)
    R = F @ G.T
    known = np.ones(R.shape, bool)
    holes = [(0, 3), (2, 4), (3, 0), (4, 1), (5, 2)]
    for h in holes:
        known[h] = False
    return R, known, holes


def _impute(R, known, k, iters=3000, start=None):
    X = np.where(known, R, R[known].mean() if start is None else start)
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(X)
        X = np.where(known, R, (U[:, :k] * s[:k]) @ Vt[:k])
    return X


def test_ch4_lab_answer_keys():
    from studyengine.content import iter_questions
    Q = {qq.id: qq for qq in iter_questions(lesson("md.ch4-lab"))}
    # Part 1: spread
    P = np.array([[-3, -1], [-1, -1], [1, 0], [3, 2.]])
    S = P.T @ P
    assert np.allclose(S, [[20, 10], [10, 6]]) and np.isclose(np.trace(S), 26) and np.isclose(np.linalg.det(S), 20)
    s2 = np.linalg.svd(P, compute_uv=False) ** 2
    assert np.allclose(s2, [13 + np.sqrt(149), 13 - np.sqrt(149)]) and np.isclose(s2[0], 25.21, atol=0.005) and np.isclose(s2[1], 0.79, atol=0.005)
    v1 = np.linalg.svd(P)[2][0]
    assert np.isclose(abs(np.degrees(np.arctan(v1[1] / v1[0]))), 27.5, atol=0.05)
    assert np.isclose(np.degrees(np.arctan((s2[0] - 20) / 10)), 27.5, atol=0.05)
    rng = np.random.default_rng(16)
    bs = rng.normal(size=(500, 2)); bs /= np.linalg.norm(bs, axis=1, keepdims=True)
    assert np.all(np.linalg.norm(P @ bs.T, axis=0) ** 2 <= s2[0] + 1e-9), "no unit vector keeps more than sigma_1^2"
    assert Q["lab4-pre"].answer == "v1"
    X4 = np.array([[3, 1], [1, 3], [-1, -3], [-3, -1.]])
    assert np.allclose(X4.mean(0), 0) and np.allclose(X4.T @ X4, [[20, 12], [12, 20]])
    assert np.isclose(np.linalg.eigvalsh(X4.T @ X4)[0], Q["lab4-lost"].answer) and np.allclose(np.linalg.eigvalsh(X4.T @ X4 / 4), [2, 8])
    for _ in range(5):                                         # k directions lose the remaining sigma^2; covariance eigenvalues sigma^2 / N
        X = rng.normal(size=(30, 4)); X -= X.mean(0)
        U, sv, Vt = np.linalg.svd(X, full_matrices=False)
        for k in range(5):
            Vk = Vt[:k].T
            assert np.isclose(np.sum((X - X @ Vk @ Vk.T) ** 2), np.sum(sv[k:] ** 2))
        C = X.T @ X / 30
        assert np.allclose(np.sort(np.linalg.eigvalsh(C))[::-1], sv ** 2 / 30) and np.isclose(np.trace(C), np.sum(sv ** 2) / 30)
    # Part 2: Cholesky
    L = np.linalg.cholesky([[4, 2], [2, 2]])
    assert np.allclose(L, [[2, 0], [1, 1]]) and np.allclose(L @ [1, -1], [2, 0]) and np.allclose(np.linalg.solve(L, [2, 0]), [1, -1])
    so = {"right": [[4, 2], [2, 2]], "ltl": [[5, 1], [1, 1]], "squares": [[4, 0], [1, 1]], "l": [[2, 1], [1, 1]]}
    assert [k for k, v in so.items() if np.allclose(v, L @ L.T)] == [Q["lab4-widget-sigma"].answer] and np.allclose(L.T @ L, so["ltl"])
    Lw = np.linalg.cholesky([[9, 6], [6, 5]])
    assert np.allclose(Lw, [[3, 0], [2, 1]]) and np.allclose(np.linalg.solve(Lw, [3, 4]), [1, 2]) and Q["lab4-whiten"].answer == 2
    for _ in range(5):                                         # covariance of L z is L C_z L^T; whitening gives I; any LQ works
        Z = rng.normal(size=(40, 2)); Z -= Z.mean(0)
        Cz = Z.T @ Z / 40
        Lr = np.tril(rng.normal(size=(2, 2))); Y = Z @ Lr.T
        assert np.allclose(Y.T @ Y / 40, Lr @ Cz @ Lr.T)
        Lc = np.linalg.cholesky(Y.T @ Y / 40); W = np.linalg.solve(Lc, Y.T).T
        assert np.allclose(W.T @ W / 40, np.eye(2))
        Qo, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        assert np.allclose((Lc @ Qo) @ (Lc @ Qo).T, Lc @ Lc.T)
    # Part 3: completion
    R, known, holes = _ch4_table()
    assert np.linalg.matrix_rank(R) == 2 and known.sum() == 25 and np.isclose(R[known].mean(), 2.6)
    assert [R[h] for h in holes] == [0, 1, 0, 4, 2]
    shown = {1: [2.77, 0.93, 2.76, 4.44, 1.15], 2: [0, 1, 0, 4, 2], 3: [2.10, 1, 0, 4, 2]}
    for k, want in shown.items():
        X = _impute(R, known, k)
        assert np.allclose([X[h] for h in holes], want, atol=0.005), k
        if k > 1:
            U, s, Vt = np.linalg.svd(X)
            assert np.allclose(((U[:, :k] * s[:k]) @ Vt[:k])[known], R[known]), "k = 2, 3 fit the known ratings exactly"
    starts = [_impute(R, known, 3, start=rng.uniform(-5, 10, R.shape))[0, 3] for _ in range(3)]
    assert max(starts) - min(starts) > 1, "with k = 3 the first hidden value is not pinned down"
    def known_entries(p):
        return ((p[:12].reshape(6, 2)) @ (p[12:].reshape(5, 2)).T)[known]
    p0 = np.r_[np.array([[2, 0], [2, 1], [1, 0], [0, 2], [1, 2], [0, 1.]]).ravel(), np.array([[2, 0], [2, 1], [1, 2], [0, 2], [1, 1.]]).ravel()]
    J = np.array([(known_entries(p0 + 1e-6 * e) - known_entries(p0 - 1e-6 * e)) / 2e-6 for e in np.eye(22)]).T
    assert np.linalg.matrix_rank(J, 1e-8) == 2 * (6 + 5 - 2), "the known ratings pin down the rank-2 table (locally)"
    assert np.allclose(np.array([[2, 4], [3, 6]]) @ [2, -1], 0)
    assert np.linalg.matrix_rank([[2, 4, 6], [1, Q["lab4-rank1"].answer, 3]]) == 1 and np.linalg.matrix_rank([[2, 4, 6], [1, 2.5, 3]]) == 2
    assert set(Q["lab4-rank-choice"].answer) == {"two", "one", "three"}
    # exit quiz
    assert np.allclose(np.linalg.eigvalsh([[5, 2], [2, 2]]), [1, 6]) and Q["lab4-exit-lost"].answer == 1
    assert Q["lab4-exit-spread"].answer == "right"
    Le = np.linalg.cholesky([[1, 2], [2, 13]])
    assert np.allclose(Le, [[1, 0], [2, 3]]) and np.isclose((Le @ [1, 1])[1], Q["lab4-exit-color"].answer)
    assert np.linalg.matrix_rank([[3, 6], [1, Q["lab4-exit-rank1"].answer]]) == 1
    assert set(Q["lab4-exit-facts"].answer) == {"eig", "whiten", "trace"}


MISTAKES4 = {
    "covariance without centering": ("    Xc = X - X.mean(axis=0)\n    return Xc.T @ Xc / X.shape[0]", "    return X.T @ X / X.shape[0]"),
    "covariance with N - 1": ("    return Xc.T @ Xc / X.shape[0]", "    return Xc.T @ Xc / (X.shape[0] - 1)"),
    "directions not re-sorted": ("    order = np.argsort(lam)[::-1]", "    order = np.arange(len(lam))"),
    "directions as rows": ("    return lam[order], V[:, order]", "    return lam[order], V[:, order].T"),
    "compress keeps the wrong directions": ("    Vk = V[:, :k]", "    Vk = V[:, V.shape[1] - k:]"),
    "compress forgets the mean": ("    return mu + (X - mu) @ Vk @ Vk.T", "    return X @ Vk @ Vk.T"),
    "error is the kept part": ("    return float(np.sum((X - compress(X, k)) ** 2))", "    return float(np.sum((compress(X, k) - X.mean(axis=0)) ** 2))"),
    "whiten with the transpose": ("    return np.linalg.solve(L, (X - X.mean(axis=0)).T).T", "    return np.linalg.solve(L.T, (X - X.mean(axis=0)).T).T"),
    "whiten by standard deviations": ("    return np.linalg.solve(L, (X - X.mean(axis=0)).T).T",
                                      "    return (X - X.mean(axis=0)) / np.sqrt(np.diag(covariance(X)))"),
    "whiten with a symmetric square root": ("    L = np.linalg.cholesky(covariance(X))\n    return np.linalg.solve(L, (X - X.mean(axis=0)).T).T",
                                            "    w, P = np.linalg.eigh(covariance(X))\n    return (X - X.mean(axis=0)) @ P @ np.diag(w ** -0.5) @ P.T"),
    "color with L^T": ("    return np.asarray(mean, dtype=float) + np.asarray(Z, dtype=float) @ L.T", "    return np.asarray(mean, dtype=float) + np.asarray(Z, dtype=float) @ L"),
    "color forgets the mean": ("    return np.asarray(mean, dtype=float) + np.asarray(Z, dtype=float) @ L.T", "    return np.asarray(Z, dtype=float) @ L.T"),
    "completion starts from zeros": ("    X = np.where(known, R, R[known].mean())", "    X = np.where(known, R, 0.0)"),
    "completion starts from the given values": ("    X = np.where(known, R, R[known].mean())", "    X = R.copy()"),
    "completion forgets the known entries": ("        Y = np.where(known, R, (U[:, :k] * s[:k]) @ Vt[:k])", "        Y = (U[:, :k] * s[:k]) @ Vt[:k]"),
    "completion runs one round": ("        if change <= tol:\n            break", "        break"),
    "completion keeps k + 1 layers": ("        Y = np.where(known, R, (U[:, :k] * s[:k]) @ Vt[:k])", "        Y = np.where(known, R, (U[:, :k + 1] * s[:k + 1]) @ Vt[:k + 1])"),
}


@pytest.mark.parametrize("label", MISTAKES4)
def test_md06_rejects_mistake(tmp_path, label):
    ref = (EXDIR / "md06-data" / "solution_reference.py").read_text()
    old, new = MISTAKES4[label]
    assert ref.count(old) == 1, label
    (tmp_path / "solution.py").write_text(ref.replace(old, new))
    with np.errstate(all="ignore"):
        assert not ex.run(B.exercises["md06-data"], tmp_path).all_passed, f"tests accepted a wrong solution ({label})"


def test_md06_reference_starter_and_example(tmp_path):
    d, e = EXDIR / "md06-data", B.exercises["md06-data"]
    for name, ok in [("solution_reference.py", True), ("starter.py", False)]:
        w = tmp_path / name
        w.mkdir()
        (w / "solution.py").write_text((d / name).read_text())
        r = ex.run(e, w)
        assert r.all_passed == ok and (ok or r.passed == 0)
    w = tmp_path / "ex"
    w.mkdir()
    (w / "solution.py").write_text((d / "solution_reference.py").read_text())
    (w / "example.py").write_text(yaml.safe_load((d / "exercise.yaml").read_text())["playground"])
    out = subprocess.run([sys.executable, "example.py"], cwd=w, capture_output=True, text=True, check=True).stdout
    for s in ["variances along v1, v2: [6.3016 0.1984]", "best direction (deg): 27.5", "error with k = 1: 0.7934",
              "[[4.05 1.97]\n [1.97 1.93]]", "covariance after whitening:\n [[1. 0.]\n [0. 1.]]",
              "k = 1 predictions: [2.77, 0.93, 2.76, 4.44, 1.15]", "k = 2 predictions: [0.0, 1.0, 0.0, 4.0, 2.0]",
              "k = 3 predictions: [2.1, 1.0, 0.0, 4.0, 2.0]"]:
        assert s in out, (s, out)


@pytest.mark.skipif(CHROME is None, reason="needs Chrome")
def test_chol2_widget(tmp_path):
    out = build(REPO, tmp_path / "dist", [MML])
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            def mount(params):
                return b.js(f"""(async () => {{ const w = await import('/static/widgets.js'); document.body.innerHTML = '';
                    const d = document.createElement('div'); document.body.append(d);
                    w.mountWidget(d, 'chol2', {json.dumps(params)}); const r = d.querySelector('.readout');
                    return {{ ...r.dataset, text: r.textContent }}; }})()""")
            num = lambda t: np.array([float(x.replace("−", "-")) for x in t.split(",")])
            for l11, l21, l22 in [(1, 0, 1), (2, 1, 1), (0.5, -1.2, 0.6), (1.5, 0.7, 0.3)]:
                L = np.array([[l11, 0], [l21, l22]])
                S = L @ L.T
                r = mount({"l11": l11, "l21": l21, "l22": l22, "showz": True})
                assert np.allclose(num(r["sigma"]), [S[0, 0], S[0, 1], S[1, 1]], atol=0.006)
                assert np.allclose(num(r["cov"]), num(r["sigma"]), atol=0.011), "the 40 points have covariance L L^T"
                w, V = np.linalg.eigh(S)
                assert np.allclose(num(r["eig"]), w[::-1], atol=0.006)
                if w[1] - w[0] > 1e-9:                             # tied eigenvalues: every direction is a principal direction
                    v1 = V[:, 1] * np.sign(V[0, 1] or 1)
                    assert np.isclose(float(r["angle"].replace("−", "-")), np.degrees(np.arctan2(v1[1], v1[0])), atol=0.01)
                else:
                    assert "same in every direction" in r["text"]
            r = mount({"l11": 2, "l21": 1, "l22": 1, "showz": False})
            assert r["sigma"] == "4,2,2" and r["eig"] == "5.24,0.76" and r["angle"] == "31.72" and r["showz"] == "false"
            r = b.js("""(() => { const s = document.querySelector('[data-s=l21]'); s.value = '-1'; s.dispatchEvent(new Event('input'));
                const c = document.querySelector('[data-s=showz]'); c.checked = true; c.dispatchEvent(new Event('change'));
                const r = document.querySelector('.readout'); return [r.dataset.sigma, r.dataset.showz]; })()""")
            assert r == ["4,−2,2", "true"], r
        finally:
            b.close()
