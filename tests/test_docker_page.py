"""The browser app's page when the server's replies are not what it expects.

Opt-in, like the notebook checks: CI runs it in the dedicated notebook/UI job. Replies are
scripted here, so the app's own Python dependencies are not needed.
"""
from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("KURATION_BROWSER_TESTS") != "1",
    reason="set KURATION_BROWSER_TESTS=1 in the dedicated Playwright environment",
)

STATIC = Path(__file__).parents[1] / "docker" / "app" / "static"
PROXY_PAGE = {"status": 502, "content_type": "text/html", "body": "<html>Bad gateway</html>"}
SOURCES = {"json": {"videos": [{"id": "demo/gate.mp4"}], "tables": [], "max_upload": 1 << 20,
                    "version": "1"}}
DOT = "data:image/gif;base64,R0lGODlhAQABAAAAACwAAAAAAQABAAA="
POSTER = {"body": json.dumps({"result": {"image": DOT}}) + "\n"}


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *details) -> None:
        pass


@pytest.fixture(scope="module")
def browser():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(channel=os.environ.get("KURATION_BROWSER_CHANNEL"))
        yield browser
        browser.close()


@pytest.fixture
def open_page(browser):
    """Open the page with scripted replies, by path; returns the page and its script errors."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(STATIC)))
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    context = browser.new_context()

    def start(replies: dict, at: str = ""):
        page, errors = context.new_page(), []
        page.on("pageerror", lambda error: errors.append(str(error)))
        replies = {"/api/sources": SOURCES, "/api/video/poster": POSTER, **replies}
        for path, reply in replies.items():
            page.route(f"**{path}*", lambda route, _request, reply=reply: route.fulfill(**reply))
        page.goto(f"http://127.0.0.1:{server.server_port}/{at}")
        return page, errors
    yield start
    context.close()
    server.shutdown()
    server.server_close()


def _status(page, text: str) -> None:
    from playwright.sync_api import expect
    expect(page.locator("#video .status").first).to_contain_text(text)


@pytest.mark.parametrize("reply, message", [
    (PROXY_PAGE, "cannot read (HTTP 502)"),
    ({"status": 502, "json": {"message": "bad gateway"}}, "cannot read (HTTP 502)"),
    ({"status": 403, "json": {"error": "Not from here."}}, "Not from here."),
    ({"body": "<html>\nSign in\n</html>"}, "cannot read (HTTP 200)"),
    ({"body": "<html>Sign in</html>"}, "cannot read (HTTP 200)"),
    ({"body": ""}, "stopped before it finished"),
    ({"body": '{"progress": 0.5, "label": "Analysing video"}\n'}, "stopped before it finished"),
])
def test_a_bad_reply_to_process_is_explained(open_page, reply, message):
    page, errors = open_page({"/api/video/preview": reply})
    page.get_by_role("button", name="Process video").click()
    _status(page, message)
    assert page.get_by_role("button", name="Process video").is_enabled() and not errors


@pytest.mark.parametrize("reply, message", [
    (PROXY_PAGE, "cannot read (HTTP 502)"),
    ({"status": 413, "content_type": "text/html", "body": "too large"}, "(HTTP 413)"),
    ({"status": 507, "json": {"error": "The disk is full."}}, "The disk is full."),
])
def test_a_bad_reply_to_an_upload_is_explained(open_page, reply, message):
    page, errors = open_page({"/api/upload": reply})
    page.locator("#video input[type=file]").set_input_files(
        {"name": "gate.mp4", "mimeType": "video/mp4", "buffer": b"x"})
    _status(page, message)
    assert page.get_by_role("button", name="Upload video").is_enabled() and not errors


def test_a_bad_list_of_files_is_explained_instead_of_a_blank_page(open_page):
    page, errors = open_page({"/api/sources": PROXY_PAGE})
    _status(page, "cannot read (HTTP 502)")
    assert not errors


def test_a_bad_list_of_results_is_explained(open_page):
    page, errors = open_page({"/api/runs": PROXY_PAGE}, at="#saved")
    page.locator("#saved .status").get_by_text("cannot read (HTTP 502)").wait_for()
    assert not errors
