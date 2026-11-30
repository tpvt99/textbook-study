"""Answer checking. Pure functions; no I/O."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .content import MCQ, Multi, Numeric, Proof, Question


class InvalidResponse(ValueError):
    pass


@dataclass(frozen=True)
class Grade:
    correct: bool
    score: float  # in [0, 1]
    feedback: str = ""


_NUM = re.compile(r"^\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|[+-]?\.\d+(?:[eE][+-]?\d+)?)\s*$")
_FRAC = re.compile(r"^\s*([+-]?\d+)\s*/\s*(\d+)\s*$")


def parse_number(raw: Any) -> float:
    """Accept numbers, decimal strings and simple fractions like '1/4'. Nothing is eval'd."""
    if isinstance(raw, bool):
        raise InvalidResponse("expected a number")
    if isinstance(raw, int | float):
        value = float(raw)
    elif isinstance(raw, str) and _NUM.match(raw):
        value = float(raw)
    elif isinstance(raw, str) and (m := _FRAC.match(raw)):
        if int(m.group(2)) == 0:
            raise InvalidResponse("division by zero")
        value = float(Fraction(int(m.group(1)), int(m.group(2))))
    else:
        raise InvalidResponse(f"could not read {raw!r} as a number (use e.g. 0.25 or 1/4)")
    if not math.isfinite(value):
        raise InvalidResponse("number must be finite")
    return value


def check(question: Question, response: Any) -> Grade:
    match question:
        case MCQ():
            if not isinstance(response, str):
                raise InvalidResponse("expected one option id")
            if response not in {o.id for o in question.options}:
                raise InvalidResponse(f"unknown option {response!r}")
            ok = response == question.answer
            return Grade(ok, 1.0 if ok else 0.0)

        case Multi():
            if not isinstance(response, list) or not all(isinstance(x, str) for x in response):
                raise InvalidResponse("expected a list of option ids")
            ids = {o.id for o in question.options}
            chosen = set(response)
            if chosen - ids:
                raise InvalidResponse(f"unknown options {sorted(chosen - ids)}")
            truth = set(question.answer)
            # per-option accuracy: every option is a true/false decision
            right = sum((o in chosen) == (o in truth) for o in ids)
            ok = chosen == truth
            return Grade(ok, right / len(ids), "" if ok else f"{right}/{len(ids)} options judged correctly")

        case Numeric():
            value = parse_number(response)
            ok = abs(value - question.answer) <= question.tolerance
            return Grade(ok, 1.0 if ok else 0.0)

        case Proof():
            # Self-assessment against the rubric: response = {"checked": [rubric indices], "text": "..."}
            if not isinstance(response, dict):
                raise InvalidResponse("expected {'checked': [...], 'text': ...}")
            checked = response.get("checked", [])
            text = response.get("text", "")
            if not isinstance(text, str) or not text.strip():
                raise InvalidResponse("write your proof before grading it")
            if not isinstance(checked, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in checked):
                raise InvalidResponse("'checked' must be a list of rubric indices")
            n = len(question.rubric)
            idx = set(checked)
            if any(i < 0 or i >= n for i in idx):
                raise InvalidResponse("rubric index out of range")
            score = len(idx) / n
            return Grade(score >= question.pass_fraction - 1e-12, score)

    raise TypeError(f"unsupported question type {type(question).__name__}")
