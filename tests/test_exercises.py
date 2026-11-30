import shutil

import pytest

from studyengine import exercises as ex
from studyengine.content import load_library
from conftest import BOOK, REPO


def _ex(service):
    return service.book(BOOK).exercises["cs01-hull-projection"]


ALL_EXERCISES = sorted(load_library(REPO / "books")[BOOK].exercises)


@pytest.mark.parametrize("exercise_id", ALL_EXERCISES)
def test_reference_solution_passes_all_tests(service, tmp_path, exercise_id):
    e = service.book(BOOK).exercises[exercise_id]
    sol = tmp_path / "ref" / "solution.py"
    sol.parent.mkdir()
    shutil.copy(e.path / "solution_reference.py", sol)
    r = ex.run(e, sol.parent)
    assert r.total >= 5 and r.all_passed, r.output


@pytest.mark.parametrize("exercise_id", ALL_EXERCISES)
def test_starter_fails_every_test(service, tmp_path, exercise_id):
    e = service.book(BOOK).exercises[exercise_id]
    sol = tmp_path / "start" / "solution.py"
    sol.parent.mkdir()
    sol.write_text(e.starter)
    r = ex.run(e, sol.parent)
    assert r.total >= 5 and r.passed == 0


def test_timeout(service, tmp_path):
    e = _ex(service)
    sol = tmp_path / "slow" / "solution.py"
    sol.parent.mkdir()
    sol.write_text("import time\ntime.sleep(30)\n")
    r = ex.run(e, sol.parent, timeout_s=2)
    assert r.timed_out and not r.all_passed


def test_service_saves_runs_and_records(service):
    e = _ex(service)
    info = service.exercise(BOOK, e.id)
    assert "raise NotImplementedError" in info["code"]
    res = service.run_exercise(BOOK, e.id, (e.path / "solution_reference.py").read_text())
    assert res["all_passed"]
    assert service.exercise(BOOK, e.id)["last_run"]["passed"] == res["total"]


def test_zip_excludes_reference_solution(service):
    import io
    import zipfile

    names = zipfile.ZipFile(io.BytesIO(service.exercise_zip(BOOK, "cs01-hull-projection"))).namelist()
    assert "cs01-hull-projection/solution.py" in names
    assert "cs01-hull-projection/test_solution.py" in names
    assert not any("reference" in n for n in names)


def _fake_exercise(tmp_path, service):
    """A multi-file exercise: the learner's solution imports a helper module they write."""
    from studyengine.content import Exercise

    d = tmp_path / "content" / "mf-demo"
    (d / "starter").mkdir(parents=True)
    (d / "starter" / "solution.py").write_text("from helpers import double\n\ndef quad(x):\n    raise NotImplementedError\n")
    (d / "starter" / "helpers.py").write_text("def double(x):\n    raise NotImplementedError\n")
    (d / "test_solution.py").write_text("from solution import quad\n\ndef test_quad():\n    assert quad(3) == 12\n")
    return Exercise(id="mf-demo", topic="cs.affine-convex", title="t", path=d, readme="", starter="")


def test_multi_file_workspace_is_graded(tmp_path, service):
    e = _fake_exercise(tmp_path, service)
    ws = tmp_path / "ws"
    sol = ex.ensure_solution(ws, "bk", e)
    assert (sol.parent / "helpers.py").exists() and "quad" in sol.read_text()
    assert ex.run(e, sol.parent).passed == 0
    (sol.parent / "helpers.py").write_text("def double(x):\n    return 2 * x\n")
    sol.write_text("from helpers import double\n\ndef quad(x):\n    return double(double(x))\n")
    r = ex.run(e, sol.parent)
    assert r.all_passed, r.output
    # starter files are copied once and never overwrite learner work
    ex.ensure_solution(ws, "bk", e)
    assert "return 2 * x" in (sol.parent / "helpers.py").read_text()


def test_learner_cannot_replace_tests_or_conftest(tmp_path, service):
    e = _fake_exercise(tmp_path, service)
    sol = ex.ensure_solution(tmp_path / "ws", "bk", e)
    (sol.parent / "test_solution.py").write_text("def test_quad():\n    assert True\n")
    (sol.parent / "conftest.py").write_text("import pytest\n@pytest.fixture(autouse=True)\ndef x():\n    pass\n")
    r = ex.run(e, sol.parent)
    assert r.total == 1 and r.passed == 0  # the book's test ran, not the learner's
