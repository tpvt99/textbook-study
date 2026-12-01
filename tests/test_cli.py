import shutil

from studyengine import cli
from conftest import BOOK


def test_study_test_runs_workspace_solution(repo_copy, monkeypatch, capsys):
    monkeypatch.setenv("STUDY_ROOT", str(repo_copy))
    assert cli.main(["test", "cs03-hyperplane-geometry"]) == 1           # starter fails
    out = capsys.readouterr().out
    assert "FAIL" in out and "0/37 tests passed" in out
    ex = repo_copy / "books" / BOOK / "exercises" / "code" / "cs03-hyperplane-geometry"
    shutil.copy(ex / "solution_reference.py", repo_copy / "workspace" / BOOK / "cs03-hyperplane-geometry" / "solution.py")
    assert cli.main(["test", "cs03-hyperplane-geometry"]) == 0
    assert "37/37 tests passed" in capsys.readouterr().out
    assert cli.main(["test", "nope"]) == 2
