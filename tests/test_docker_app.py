"""The browser app in docker/app: file access, uploads, shared scans, and other websites."""
from __future__ import annotations

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import socket
import sys
import threading
import zipfile

import numpy as np
import pytest

av = pytest.importorskip("av")
pytest.importorskip("PIL")
pytest.importorskip("pyarrow")
if not hasattr(av.VideoFrame, "rotation"):
    pytest.skip("the app's image installs a newer PyAV", allow_module_level=True)

APP = Path(__file__).parents[1] / "docker" / "app"
WAIT = 10           # seconds a thread may take before a test gives up


@pytest.fixture(scope="module")
def app():
    """The app's server module, which imports its neighbours as top-level modules."""
    names = ("server", "series", "video")
    sys.path.insert(0, str(APP))
    try:
        import server
        yield server
    finally:
        sys.path.remove(str(APP))
        for name in names:
            sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> bytes:
    """Four seconds in which a bright block crosses a dark picture once."""
    path = tmp_path_factory.mktemp("clip") / "gate.mp4"
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        for index in range(40):
            picture = np.full((180, 320, 3), 60, np.uint8)
            if 10 <= index < 30:
                picture[60:120, (index - 10) * 12:(index - 10) * 12 + 60] = 230
            output.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        output.mux(stream.encode())
    return path.read_bytes()


@pytest.fixture
def folders(app, clip, tmp_path, monkeypatch):
    data, demo = tmp_path / "data", tmp_path / "demo"
    (data / "tables").mkdir(parents=True)
    demo.mkdir()
    (demo / "gate.mp4").write_bytes(clip)
    for name in ("a", "b"):
        rows = "".join(f"{step},{step % 7}\n" for step in range(60))
        (data / "tables" / f"{name}.csv").write_text("t,load\n" + rows)
    (tmp_path / "private.csv").write_text("t,load\n0,1\n")
    for name, value in (("DATA", data), ("DEMO", demo), ("ROOTS", {"demo": demo, "data": data})):
        monkeypatch.setattr(app, name, value)
    app._SCANS.clear()
    app._JOBS.clear()
    return data, demo


@pytest.fixture
def address(app, folders):
    """Where a running server listens."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server.server_address
    server.shutdown()
    server.server_close()


@pytest.fixture
def ask(address):
    """Send a request; returns (status, body)."""
    def send(method, path, body=None, **headers):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
            headers.setdefault("Content_Type", "application/json")
        connection = HTTPConnection(*address, timeout=WAIT)
        connection.request(method, path, body,
                           {name.replace("_", "-"): value for name, value in headers.items()})
        reply = connection.getresponse()
        result = reply.status, reply.read()
        connection.close()
        return result
    return send


def _events(reply) -> dict:
    merged: dict = {}
    for line in reply[1].splitlines():
        merged.update(json.loads(line))
    return merged


# ---- files ---------------------------------------------------------------------------------
def test_resolve_finds_listed_files_and_whole_folders(app, folders):
    data, demo = folders
    assert app.resolve("demo/gate.mp4", (".mp4",)) == [demo / "gate.mp4"]
    assert app.resolve("data/tables/*.csv", (".csv",)) == [data / "tables/a.csv",
                                                           data / "tables/b.csv"]


@pytest.mark.parametrize("source", [
    "data/../private.csv", "data/tables/../../private.csv", "data/../*.csv", "data//etc/passwd",
    "data/link.csv", "data/linked/private.csv", "data/linked/*.csv", "data/missing.csv",
    "data/tables", "data/", "data", "other/a.csv", "", None, 7, ["data/tables/a.csv"]])
def test_resolve_refuses_everything_outside_its_folders(app, folders, source):
    data, _ = folders
    (data / "link.csv").symlink_to(data.parent / "private.csv")
    (data / "linked").symlink_to(data.parent)
    with pytest.raises(ValueError):
        app.resolve(source, (".csv",))


def test_resolve_refuses_other_file_types(app, folders):
    with pytest.raises(ValueError, match="not found"):
        app.resolve("data/tables/a.csv", (".mp4",))


@pytest.mark.parametrize("run", ["..", "../tables", "%2Fetc", "missing", ""])
def test_downloads_stay_inside_the_results(ask, run):
    assert ask("GET", f"/api/download?run={run}")[0] == 404


# ---- uploads -------------------------------------------------------------------------------
def test_uploads_are_kept_apart_and_never_replace_a_file(ask, folders):
    def upload(name, content):
        status, body = ask("PUT", f"/api/upload?name={name}", content)
        return status, json.loads(body).get("id")

    assert upload("gate.mp4", b"one") == (201, "data/uploads/gate.mp4")
    assert upload("gate.mp4", b"one") == (201, "data/uploads/gate.mp4")      # the same file again
    assert upload("gate.mp4", b"two") == (201, "data/uploads/gate (2).mp4")
    assert upload("..%2F..%2Fout.csv", b"x") == (201, "data/uploads/out.csv")
    assert upload("C:%5Cfiles%5Cwin.csv", b"x") == (201, "data/uploads/win.csv")
    stored = {path.name: path.read_bytes() for path in (folders[0] / "uploads").iterdir()}
    assert stored == {"gate.mp4": b"one", "gate (2).mp4": b"two", "out.csv": b"x", "win.csv": b"x"}


def test_uploads_of_the_wrong_type_or_size_are_refused(app, ask, folders, monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD", 4)
    assert ask("PUT", "/api/upload?name=run.sh", b"x")[0] == 415
    assert ask("PUT", "/api/upload?name=.mp4", b"x")[0] == 415
    assert ask("PUT", "/api/upload?name=a.csv", b"")[0] == 413
    assert ask("PUT", "/api/upload?name=a.csv", b"12345")[0] == 413
    assert ask("PUT", "/api/upload?name=a.csv", b"x", Content_Length="many")[0] == 411
    assert not (folders[0] / "uploads").exists()


def test_a_cancelled_upload_leaves_nothing(address, folders):
    with socket.create_connection(address, timeout=WAIT) as client:
        client.sendall(b"PUT /api/upload?name=a.csv HTTP/1.0\r\nHost: localhost\r\n"
                       b"Content-Length: 10\r\n\r\nhalf")
        client.shutdown(socket.SHUT_WR)
        assert client.recv(100) == b""          # closed without a reply, once it has cleaned up
    assert not list((folders[0] / "uploads").iterdir())


# ---- scans ---------------------------------------------------------------------------------
def _in_thread(work):
    """Run `work` in a thread; the returned function waits for it and gives its result."""
    results: list = []
    thread = threading.Thread(target=lambda: results.append(work()), daemon=True)
    thread.start()

    def result():
        thread.join(WAIT)
        assert results, "the thread did not finish"
        return results[0]
    return result


def _until(condition) -> None:
    waiting = threading.Event()
    for _ in range(WAIT * 100):
        if condition():
            return
        waiting.wait(0.01)
    raise AssertionError("timed out")


def test_requests_for_one_video_share_one_scan(app, folders, monkeypatch):
    release, scans, waiting = threading.Event(), [], []
    real_scan = app.video.scan

    def slow_scan(path, report):
        scans.append(path)
        assert release.wait(WAIT)
        return real_scan(path, report)
    monkeypatch.setattr(app.video, "scan", slow_scan)
    path = folders[1] / "gate.mp4"
    results = [_in_thread(lambda: app.get_scan(path, waiting.append)) for _ in range(5)]
    _until(lambda: len(waiting) >= 5)
    release.set()
    first, *others = [result() for result in results]
    assert all(scan is first for scan in others)
    assert app.get_scan(path, waiting.append) is first          # and it is remembered
    assert len(scans) == 1 and not app._JOBS


def test_an_abandoned_scan_does_not_remove_the_one_that_replaced_it(app, folders, monkeypatch):
    """The old job stops being offered, a new one starts, and only then does the old one end."""
    abandoned, let_old_end, let_new_end = (threading.Event() for _ in range(3))
    scans = []
    real_scan = app.video.scan

    def scan(path, report):
        scans.append(path)
        if len(scans) == 1:
            try:
                while True:
                    report(0.5)
            except app.Abandoned:
                abandoned.set()
                assert let_old_end.wait(WAIT)
                raise
        assert let_new_end.wait(WAIT)
        return real_scan(path, lambda fraction: None)
    monkeypatch.setattr(app.video, "scan", scan)
    monkeypatch.setattr(app, "ABANDONED_SECONDS", 0.05)
    path = folders[1] / "gate.mp4"
    key = app._scan_key(path)

    old = app._JOBS[key] = app.ScanJob(key, path)               # nobody waits for this one
    assert abandoned.wait(WAIT)
    second = _in_thread(lambda: app.get_scan(path, lambda fraction: None))
    _until(lambda: key in app._JOBS)
    new = app._JOBS[key]
    let_old_end.set()
    assert old.done.wait(WAIT) and isinstance(old.error, app.Abandoned)
    assert new is not old and app._JOBS[key] is new

    third = _in_thread(lambda: app.get_scan(path, lambda fraction: None))
    let_new_end.set()
    assert second() is third()
    assert len(scans) == 2 and not app._JOBS


def test_a_failed_scan_is_reported_and_can_be_tried_again(app, folders):
    broken = folders[0] / "broken.mp4"
    broken.write_bytes(b"not a video")
    for _ in range(2):
        with pytest.raises(ValueError, match="broken.mp4"):
            app.get_scan(broken, lambda fraction: None)
    assert not app._JOBS and not app._SCANS


# ---- other websites ------------------------------------------------------------------------
@pytest.mark.parametrize("host, allowed", [
    ("localhost:7333", True), ("LOCALHOST", True), ("127.0.0.1:7333", True), ("[::1]:7333", True),
    ("192.168.1.20:7333", True), ("workstation.lan:7333", True),
    ("evil.example:7333", False), ("localhost.evil.example", False), ("", False), ("[", False)])
def test_only_known_hosts_are_answered(app, monkeypatch, host, allowed):
    monkeypatch.setattr(app, "ALLOWED_HOSTS", {"localhost", "workstation.lan"})
    assert app.host_allowed(host) is allowed


@pytest.mark.parametrize("method, path, body", [
    ("GET", "/", None), ("GET", "/api/sources", None), ("GET", "/api/runs", None),
    ("GET", "/api/download?run=x", None),
    ("POST", "/api/video/poster", {"source": "demo/gate.mp4"}),
    ("PUT", "/api/upload?name=a.csv", b"x")])
def test_other_websites_are_refused_everywhere(ask, folders, method, path, body):
    rebound = {"Host": "evil.example:7333", "Origin": "http://evil.example:7333"}
    assert ask(method, path, body, **rebound)[0] == 403
    for origin in ("http://evil.example", "http://localhost:1", "null"):
        assert ask(method, path, body, Host="localhost:7333", Origin=origin)[0] == 403
    assert not (folders[0] / "uploads").exists()


def test_the_page_itself_is_answered(ask):
    own = {"Host": "localhost:7333", "Origin": "http://localhost:7333"}
    assert ask("GET", "/")[0] == 200
    assert "image" in _events(ask("POST", "/api/video/poster", {"source": "demo/gate.mp4"},
                                  **own))["result"]
    assert ask("PUT", "/api/upload?name=a.csv", b"x", **own)[0] == 201
    assert ask("POST", "/api/video/poster", {"source": "demo/gate.mp4"},
               Content_Type="text/plain")[0] == 415


# ---- the two workflows ---------------------------------------------------------------------
def test_process_save_and_download_a_video(ask):
    request = {"source": "demo/gate.mp4", "min_sharpness": 0}
    shown = _events(ask("POST", "/api/video/preview", request))["result"]
    assert shown["frames_total"] == 40 and len(shown["kept"]) == 1
    run = _events(ask("POST", "/api/video/export", request))["saved"]["run"]
    with zipfile.ZipFile(io.BytesIO(ask("GET", f"/api/download?run={run}")[1])) as archive:
        names = {Path(name).relative_to(run).parts[0] for name in archive.namelist()}
    assert names == {"frames", "frames.csv", "settings.json"}


def test_inspect_and_process_tables(ask, folders):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"t": [0.0, 1.0, 2.0], "load": [1.0, 5.0, 2.0]}),
                   folders[0] / "log.parquet")
    for source in ("data/tables/*.csv", "data/log.parquet"):
        found = _events(ask("POST", "/api/series/inspect", {"source": source}))["result"]
        assert found["numeric"] == ["load"] and found["time"] == "t"
    result = _events(ask("POST", "/api/series/preview",
                         {"source": "data/tables/*.csv", "column": "load", "count": 4}))["result"]
    assert result["selected"] == 4 and result["sessions_total"] == 2


def test_the_app_uses_only_the_public_api():
    internal = re.compile(r"\bkuration\.(core|_(?!_))|from kuration import _")
    assert [path.name for path in APP.glob("*.py") if internal.search(path.read_text())] == []
