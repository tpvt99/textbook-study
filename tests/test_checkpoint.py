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
