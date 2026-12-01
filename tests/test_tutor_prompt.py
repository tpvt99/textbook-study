"""'Copy for Claude' must be self-contained: Claude in a chat sees only the pasted text."""

from __future__ import annotations

import json

import pytest

from studyengine.static_build import build
from _chrome import CHROME, Browser, StaticServer
from conftest import BOOK, REPO, TOPIC

pytestmark = pytest.mark.skipif(CHROME is None, reason="needs Chrome")
LESSON = "convex-optimization"


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = build(REPO, tmp_path_factory.mktemp("site") / "dist")
    with StaticServer(out) as srv:
        b = Browser(srv.url + "/t")
        try:
            b.js("""(async () => {
              const m = await import('/static/engine/engine.js');
              window.LIB = await (await fetch('/data/library.json')).json();
              window.E = m.createEngine({ library: LIB, storage: m.memoryStorage(), now: () => 1764612000000, fuzz: false });
              window.prompt_ = (body) => E.handle('POST', '/api/tutor/chat-prompt', { book: 'convex-optimization', message: 'help', ...body }).prompt;
              return true; })()""")
            yield b
        finally:
            b.close()


def prompt(page, **body):
    return page.js(f"window.prompt_({json.dumps(body)})")


def test_rules_are_for_a_chat_not_the_repo(page):
    p = prompt(page, topic=TOPIC, step_id="lines")
    assert "can't see the website" in p and "/study" not in p and "books/" not in p
    assert "Book: Convex Optimization by Stephen Boyd and Lieven Vandenberghe (Chapter 2: Convex sets" in p
    assert "Line through" not in p and "line segment" in p.lower()     # the reading step's actual text
    assert p.rstrip().endswith("My question: help")


def test_question_answer_hidden_until_attempted(page):
    before = prompt(page, topic=TOPIC, step_id="affine-check", question_id="ac-affine-combo")
    assert "Which coefficient vector" in before and "attempted: no" in before
    assert "The lesson's explanation" not in before
    page.js("E.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-affine-combo', response: 'a', confidence: 'high' })")
    after = prompt(page, topic=TOPIC, step_id="affine-check", question_id="ac-affine-combo")
    assert "attempted: yes" in after and "My last answer:" in after and "(not correct)" in after
    assert "The lesson's explanation" in after


def test_faded_step_hides_blank_until_attempted(page):
    p = prompt(page, topic=TOPIC, step_id="halfspace-faded")
    assert "[a step for me to fill in]" in p and "\\le \\theta b" not in p


def test_code_step_carries_task_code_and_output(page):
    starter = page.js("LIB.books['convex-optimization'].exercises['cs01-hull-projection'].starter")
    p0 = prompt(page, topic=TOPIC, step_id="code", code=starter)
    assert "Exercise task:" in p0 and "attempted: no" in p0
    p = prompt(page, topic=TOPIC, step_id="code", code="def project_onto_hull(V, p):\n    return p, None\n",
               example="print(1)", output="0/15 tests passed\ntest_inside_point")
    assert "attempted: yes" in p and "return p, None" in p and "0/15 tests passed" in p and "print(1)" in p
    assert "solution_reference" not in p


def test_exit_quiz_asks_for_no_help(page):
    page.js("E.handle('POST', '/api/check', { book: 'convex-optimization', question_id: 'ac-exit-true', response: 'a', confidence: 'high' })")
    p = prompt(page, topic=TOPIC, step_id="exit", question_id="ac-exit-true")
    assert "exit quiz" in p and "Don't help" in p
    assert "The lesson's explanation" not in p        # even after an attempt
