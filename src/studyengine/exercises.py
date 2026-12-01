"""Run a learner's solution against an exercise's tests (design doc §5.4).

The solution is the learner's own code on their own machine; we still isolate the run in a
temporary directory with a timeout so a hung or crashing solution can't affect the server.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .content import Exercise

EXCLUDE_FROM_RUN = {"starter.py", "starter", "README.md", "exercise.yaml", "solution_reference.py", "__pycache__"}
# Learner files that could change how grading works are never copied from the workspace:
# the tests always come from the book's content.
PROTECTED = ("test_", "conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini")
EXCLUDE_FROM_PACK = {"solution_reference.py", "__pycache__"}


@dataclass(frozen=True)
class TestResult:
    name: str
    passed: bool
    message: str = ""


@dataclass
class RunResult:
    passed: int
    total: int
    tests: list[TestResult] = field(default_factory=list)
    output: str = ""
    timed_out: bool = False

    @property
    def all_passed(self) -> bool:
        return self.total > 0 and self.passed == self.total and not self.timed_out


def solution_path(workspace: Path, book: str, exercise: Exercise) -> Path:
    return workspace / book / exercise.id / "solution.py"


def ensure_solution(workspace: Path, book: str, exercise: Exercise) -> Path:
    """Create the learner's workspace on first use.

    Single-file exercises copy starter.py to solution.py. Multi-file exercises ship a starter/
    folder whose files are copied once (existing learner files are never overwritten).
    """
    p = solution_path(workspace, book, exercise)
    p.parent.mkdir(parents=True, exist_ok=True)
    starter_dir = exercise.path / "starter"
    if starter_dir.is_dir():
        for item in starter_dir.rglob("*"):
            dest = p.parent / item.relative_to(starter_dir)
            if item.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            elif not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest)
    if not p.exists():
        p.write_text(exercise.starter, encoding="utf-8")
    return p


def _parse_junit(xml_path: Path) -> list[TestResult]:
    if not xml_path.exists():
        return []
    root = ET.parse(xml_path).getroot()
    out: list[TestResult] = []
    for case in root.iter("testcase"):
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        skipped = case.find("skipped") is not None
        msg = "" if problem is None else (problem.get("message") or "").strip()[:500]
        out.append(TestResult(case.get("name", "?"), problem is None and not skipped, "skipped" if skipped else msg))
    return out


def _protected(rel: Path) -> bool:
    return any(part.startswith(PROTECTED) for part in rel.parts) or "__pycache__" in rel.parts


def run(exercise: Exercise, solution_dir: Path, timeout_s: float = 60.0) -> RunResult:
    """Grade the learner's whole workspace folder (any number of files) against the exercise tests."""
    if solution_dir.is_file():  # given the solution file itself: grade its folder
        solution_dir = solution_dir.parent
    with tempfile.TemporaryDirectory(prefix="study-run-") as tmp:
        tmpdir = Path(tmp)
        for item in solution_dir.rglob("*"):  # learner files first...
            rel = item.relative_to(solution_dir)
            if item.is_file() and not _protected(rel):
                (tmpdir / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, tmpdir / rel)
        for item in exercise.path.iterdir():  # ...then the book's tests and data, which always win
            if item.name in EXCLUDE_FROM_RUN:
                continue
            if item.is_dir():
                shutil.copytree(item, tmpdir / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, tmpdir / item.name)
        report = tmpdir / "report.xml"
        cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider",
               f"--junitxml={report}", str(tmpdir)]
        try:
            proc = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or "") if isinstance(e.stdout, str) else ""
            return RunResult(0, 0, [], out + f"\nTimed out after {timeout_s:.0f}s.", timed_out=True)
        tests = _parse_junit(report)
        output = (proc.stdout + proc.stderr).replace(str(tmpdir), "<exercise>")
        return RunResult(sum(t.passed for t in tests), len(tests), tests, output[-20000:])


def test_files(exercise: Exercise) -> dict[str, str]:
    """The files a run needs besides the learner's code (tests, data), as text. Never the reference solution."""
    out: dict[str, str] = {}
    for item in sorted(exercise.path.rglob("*")):
        rel = item.relative_to(exercise.path)
        if item.is_file() and not (set(rel.parts) & EXCLUDE_FROM_RUN):
            out[rel.as_posix()] = item.read_text(encoding="utf-8")
    return out


def pack_zip(exercise: Exercise) -> bytes:
    """Starter + tests + README as a zip, for working in your own editor."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for item in sorted(exercise.path.rglob("*")):
            rel = item.relative_to(exercise.path)
            if item.is_file() and not (set(rel.parts) & EXCLUDE_FROM_PACK):
                if rel.parts[0] == "starter":
                    rel = Path(*rel.parts[1:])
                arc = Path(exercise.id) / ("solution.py" if rel == Path("starter.py") else rel)
                z.write(item, arc.as_posix())
    return buf.getvalue()
