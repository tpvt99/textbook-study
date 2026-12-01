"""The local server: course data, local extras (workspace code, running tests, PDF) and the site."""

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from studyengine.tutor import UnavailableTutor
from studyengine.web.app import create_app
from conftest import BOOK


@pytest.fixture
def client(repo_copy, tmp_path):
    return TestClient(create_app(repo_copy, tutor=UnavailableTutor(), sync_db=tmp_path / "sync.db"))


def test_site_and_data(client):
    assert "<html" in client.get("/").text.lower()
    assert "<html" in client.get("/lesson/convex-optimization/cs.affine-convex").text.lower()
    lib = client.get("/data/library.json").json()
    assert "cs.affine-convex" in lib["books"][BOOK]["lessons"] and lib["tutor_rules"]
    assert client.get("/api/nope").status_code == 404
    assert client.get("/data/nope.json").status_code == 404


def test_status(client):
    s = client.get("/api/local/status").json()
    assert s["local"] is True and s["tutor_available"] is False


def test_zip_has_no_reference_solution(client):
    r = client.get(f"/data/zips/{BOOK}/cs01-hull-projection.zip")
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert "cs01-hull-projection/test_solution.py" in names and not any("reference" in n for n in names)
    assert client.get(f"/data/zips/{BOOK}/nope.zip").status_code == 404


def test_workspace_code_and_run(client, repo_copy):
    base = f"/api/local/books/{BOOK}/exercises/cs03-hyperplane-geometry"
    c = client.get(f"{base}/code").json()
    assert "def project_onto_hyperplane" in c["code"] and c["solution_path"].startswith("workspace/")
    ref = (repo_copy / "books" / BOOK / "exercises" / "code" / "cs03-hyperplane-geometry" / "solution_reference.py").read_text()
    r = client.post(f"{base}/run", json={"code": ref}).json()
    assert r["all_passed"] and r["total"] >= 10
    assert client.get(f"{base}/code").json()["code"] == ref          # the run saved the workspace file
    assert client.put(f"{base}/code", json={"code": "x = 1\n"}).status_code == 200
    assert client.get(f"{base}/code").json()["code"] == "x = 1\n"


def test_pdf_missing_is_404(client):
    assert client.get(f"/api/books/{BOOK}/pdf").status_code == 404


def test_tutor_stream_without_key(client):
    with client.stream("POST", "/api/tutor", json={"message": "help", "context": "book: x"}) as r:
        text = "".join(r.iter_text())
    assert "event: meta" in text and "API key" in text and "event: done" in text


def test_files_are_revalidated_so_modules_never_mix_versions(client):
    for path in ["/", "/static/app.js", "/static/tutor.js", "/data/library.json"]:
        assert client.get(path).headers["cache-control"] in ("no-cache", "no-store"), path


def test_static_build_tells_cloudflare_to_revalidate(tmp_path):
    from studyengine.static_build import build
    from conftest import REPO
    out = build(REPO, tmp_path / "dist")
    assert "Cache-Control: no-cache" in (out / "_headers").read_text()
