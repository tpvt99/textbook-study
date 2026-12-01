"""The app shell: first-visit welcome, the Roadmap name (old /map links still work), the review count fitting the menu."""

from __future__ import annotations

import time

import pytest

from studyengine.static_build import build
from _chrome import CHROME, Browser, StaticServer
from conftest import BOOK, REPO

pytestmark = pytest.mark.skipif(CHROME is None, reason="needs Chrome")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = build(REPO, tmp_path_factory.mktemp("site") / "dist")
    with StaticServer(out) as srv:
        yield srv


def test_welcome_on_first_visit_only(site):
    b = Browser(site.url + "/")
    try:
        b.wait("document.querySelector('main .page h1')", timeout=20)
        assert b.js("location.pathname") == "/welcome"
        assert "one topic at a time" in b.js("document.querySelector('main h1').textContent")
        assert b.js("!!document.querySelector('#goal-field')"), "the goal can be set from the welcome page"
        b.call("Page.navigate", url=site.url + "/")
        time.sleep(2)
        b.wait("document.querySelector('main .page h1')", timeout=20)
        assert b.js("location.pathname") == "/", "the welcome page shows once"
    finally:
        b.close()


def test_welcome_once_even_for_someone_with_progress(site):
    """An existing learner who has never seen the page gets it once (it introduces goals and depth)."""
    b = Browser(site.url + "/plan")
    try:
        b.wait("document.querySelector('main .page')", timeout=20)
        b.js(f"""(async () => {{ const u = await import('/static/util.js'); const e = await u.engine();
            e.handle('POST', '/api/check', {{ book: '{BOOK}', question_id: 'ac-pre-union', response: 'a', confidence: 'low' }});
            localStorage.removeItem('textbook-study-welcomed'); return 1; }})()""")
        b.call("Page.navigate", url=site.url + "/")
        b.wait("document.querySelector('main .page h1')", timeout=20)
        time.sleep(1)
        assert b.js("location.pathname") == "/welcome"
        b.call("Page.navigate", url=site.url + "/")
        time.sleep(2)
        b.wait("document.querySelector('main .page h1')", timeout=20)
        assert b.js("location.pathname") == "/"
    finally:
        b.close()


def test_roadmap_name_and_old_links(site):
    b = Browser(site.url + "/plan")
    try:
        b.wait("document.querySelector('main .page')", timeout=20)
        assert b.js("document.querySelector('[data-nav=map]').textContent.trim()") == "Roadmap"
        assert b.js("document.querySelector('[data-nav=map]').getAttribute('href')") == f"/roadmap/{BOOK}"
        for path in [f"/roadmap/{BOOK}", f"/map/{BOOK}"]:
            b.call("Page.navigate", url=site.url + path)
            b.wait("document.querySelector('.map-node')", timeout=20)
            assert b.js("document.querySelector('[aria-current=page]').textContent.trim()") == "Roadmap"
    finally:
        b.close()


def test_large_review_count_is_capped_and_fits(site):
    b = Browser(site.url + "/plan")
    try:
        b.wait("document.querySelector('main .page')", timeout=20)
        # the rail must fit the widest label the badge can show
        b.js("const x = document.getElementById('due-badge'); x.hidden = false; x.textContent = '99+'")
        assert b.js("""(() => { const a = document.querySelector('[data-nav=review]').getBoundingClientRect(),
            x = document.getElementById('due-badge').getBoundingClientRect(); return x.right <= a.right + 0.5; })()""")
        src = (REPO / "src" / "studyengine" / "web" / "static" / "app.js").read_text()
        assert 's.due_now > 99 ? "99+" : s.due_now' in src
    finally:
        b.close()
