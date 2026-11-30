import pytest

from studyengine.content import MCQ, Multi, Numeric, Proof
from studyengine.grading import InvalidResponse, check, parse_number

OPTS = [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}, {"id": "c", "text": "C"}]


def test_mcq():
    q = MCQ(id="q", kind="mcq", prompt="p", options=OPTS, answer="b")
    assert check(q, "b").correct
    assert not check(q, "a").correct
    with pytest.raises(InvalidResponse):
        check(q, "zzz")
    with pytest.raises(InvalidResponse):
        check(q, ["b"])


def test_multi_exact_and_partial_score():
    q = Multi(id="q", kind="multi", prompt="p", options=OPTS, answer=["a", "c"])
    assert check(q, ["c", "a"]).correct
    g = check(q, ["a"])
    assert not g.correct and g.score == pytest.approx(2 / 3)
    assert check(q, []).score == pytest.approx(1 / 3)


@pytest.mark.parametrize("raw,val", [("0.25", 0.25), ("1/4", 0.25), (" -3 ", -3.0), (".5", 0.5), (2, 2.0), ("1e-3", 0.001)])
def test_parse_number(raw, val):
    assert parse_number(raw) == pytest.approx(val)


@pytest.mark.parametrize("raw", ["", "abc", "1/0", "__import__('os')", True, None, "nan", "inf"])
def test_parse_number_rejects(raw):
    with pytest.raises(InvalidResponse):
        parse_number(raw)


def test_numeric_tolerance():
    q = Numeric(id="q", kind="numeric", prompt="p", answer=0.25, tolerance=1e-3)
    assert check(q, "0.2505").correct
    assert not check(q, "0.26").correct


def test_proof_rubric():
    q = Proof(id="q", kind="proof", prompt="p", rubric=["a", "b", "c", "d"])
    assert check(q, {"text": "my proof", "checked": [0, 1, 2, 3]}).correct
    g = check(q, {"text": "my proof", "checked": [0, 1]})
    assert not g.correct and g.score == 0.5
    with pytest.raises(InvalidResponse):
        check(q, {"text": "   ", "checked": [0]})
    with pytest.raises(InvalidResponse):
        check(q, {"text": "x", "checked": [7]})
