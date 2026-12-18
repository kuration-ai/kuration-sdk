"""Kuration in a browser: one page and a small JSON API on Python's built-in HTTP server.

Input files come from the read-only /demo folder or the mounted /data folder; results go to
/data/out/<run>. There is no login, so publish the port on 127.0.0.1 unless the network is
trusted.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import csv
from datetime import datetime, timezone
import filecmp
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, quote, urlsplit
import warnings
import zipfile

import numpy as np

import kuration
import series
import video

DEMO = Path(os.environ.get("KURATION_DEMO", "/demo"))
DATA = Path(os.environ.get("KURATION_DATA", "/data"))
PORT = int(os.environ.get("KURATION_PORT", "7333"))
MAX_UPLOAD = int(os.environ.get("KURATION_MAX_UPLOAD_MB", "4096")) * 1024 * 1024
# Names, besides localhost and IP addresses, that the page may be opened under.
ALLOWED_HOSTS = {"localhost", *(name.strip().lower() for name in
                                os.environ.get("KURATION_ALLOWED_HOSTS", "").split(",")
                                if name.strip())}
ROOTS = {"demo": DEMO, "data": DATA}
STATIC = Path(__file__).with_name("static")
PAGES = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
         **{f"/{name}.js": (f"{name}.js", "text/javascript")
            for name in ("app", "charts", "stage", "util")}}
MAX_LISTED = 500
MAX_SCAN_MEMORY = 512 * 1024 * 1024
ABANDONED_SECONDS = 5


# ---- files ---------------------------------------------------------------------------------
def list_sources() -> dict:
    """Every usable input, demo first. Folders with several tables are also offered whole."""
    videos, tables = [], []
    for label, root in ROOTS.items():
        folders: dict[tuple[Path, str], int] = {}
        for folder, subfolders, names in os.walk(root):
            here = Path(folder)
            subfolders[:] = sorted(name for name in subfolders if not name.startswith(".")
                                   and (here / name) != DATA / "out")
            for name in sorted(names):
                suffix = Path(name).suffix.lower()
                entry = {"id": f"{label}/{(here / name).relative_to(root).as_posix()}"}
                if name.startswith("."):
                    continue
                if suffix in video.SUFFIXES and len(videos) < MAX_LISTED:
                    videos.append(entry)
                elif suffix in series.SUFFIXES and len(tables) < MAX_LISTED:
                    tables.append(entry)
                    folders[here, suffix] = folders.get((here, suffix), 0) + 1
        groups = [{"id": f"{label}/{(here / f'*{suffix}').relative_to(root).as_posix()}",
                   "files": count}
                  for (here, suffix), count in folders.items() if count > 1]
        first = next((i for i, item in enumerate(tables) if item["id"].startswith(f"{label}/")),
                     len(tables))
        tables[first:first] = groups
    return {"videos": videos, "tables": tables, "max_upload": MAX_UPLOAD,
            "version": kuration.__version__}


def list_runs() -> list[dict]:
    """Saved results, newest first."""
    runs = []
    for folder in (DATA / "out").glob("*/"):
        kind = folder.name.partition("-")[0]
        files = [path.stat() for path in folder.rglob("*")
                 if path.is_file() and path.relative_to(folder).parts[0][0] != "."]
        if kind in ("frames", "dataset") and RUN_NAME.fullmatch(folder.name) and files:
            items = len(list((folder / "frames").glob("*.jpg")) if kind == "frames"
                        else list(folder.glob("*/*.npz")))
            created = datetime.fromtimestamp(max(stat.st_mtime for stat in files), timezone.utc)
            runs.append({"run": folder.name, "kind": kind, "items": items,
                         "bytes": sum(stat.st_size for stat in files),
                         "created": created.isoformat(timespec="seconds")})
    return sorted(runs, key=lambda run: run["created"], reverse=True)[:MAX_LISTED]


RUN_NAME = re.compile(r"[A-Za-z0-9_-]+")


def resolve(source, suffixes) -> list[Path]:
    """Turn an id from list_sources() into real paths, refusing anything outside its root."""
    if not isinstance(source, str):
        raise ValueError("choose a file first")
    label, _, relative = source.partition("/")
    if label not in ROOTS or not relative:
        raise ValueError(f"unknown file {source!r}")
    root = ROOTS[label].resolve()
    path = root / relative
    if path.name in {f"*{suffix}" for suffix in suffixes}:
        folder = path.parent.resolve()
        found = sorted(item for item in folder.iterdir()
                       if item.suffix.lower() == path.suffix and not item.name.startswith("."))\
            if folder.is_dir() else []
    else:
        found = [path]
    found = [item.resolve() for item in found]
    if not found or not all(item.is_relative_to(root) and item.is_file()
                            and item.suffix.lower() in suffixes for item in found):
        raise ValueError(f"{source!r} was not found")
    return found


def new_run(kind: str, name: str) -> Path:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:40] or "run"
    base = f"{kind}-{stem}-{datetime.now():%Y%m%d-%H%M%S}"
    for attempt in range(1, 100):
        folder = DATA / "out" / (base if attempt == 1 else f"{base}-{attempt}")
        try:
            folder.mkdir(parents=True)
            return folder
        except FileExistsError:
            continue
    raise ValueError("could not create a result folder")


# ---- scans ---------------------------------------------------------------------------------
class Abandoned(Exception):
    """Nobody is waiting for this scan any more."""


class ScanJob:
    """One video being decoded in the background, shared by every request that needs it.

    Changing a rule replaces the page's request, and that must not start the decode again.
    """
    def __init__(self, key: tuple, path: Path) -> None:
        self.key, self.path = key, path
        self.progress, self.wanted_at = 0.0, time.monotonic()
        self.done = threading.Event()
        self.scan, self.error = None, None
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        try:
            self.scan = video.scan(self.path, self._report)
        except Exception as error:
            self.error = error
        with _SCANS_LOCK:
            self._retire()
            if self.scan is not None:
                _SCANS[self.key] = self.scan
            while len(_SCANS) > 1 and (sum(item.change.nbytes for item in _SCANS.values())
                                       > MAX_SCAN_MEMORY):
                _SCANS.popitem(last=False)
        self.done.set()

    def _report(self, fraction) -> None:
        self.progress = fraction
        with _SCANS_LOCK:
            if time.monotonic() - self.wanted_at > ABANDONED_SECONDS:
                self._retire()            # a later request starts afresh
                raise Abandoned

    def _retire(self) -> None:
        """Stop offering this job, unless a newer one has taken its place. Needs the lock."""
        if _JOBS.get(self.key) is self:
            del _JOBS[self.key]


_SCANS: OrderedDict[tuple, video.Scan] = OrderedDict()
_JOBS: dict[tuple, ScanJob] = {}
_SCANS_LOCK = threading.Lock()


def _scan_key(path: Path) -> tuple:
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


def get_scan(path: Path, on_progress) -> video.Scan:
    """Decode a video the first time it is processed, then remember recent results."""
    key = _scan_key(path)
    with _SCANS_LOCK:
        if key in _SCANS:
            _SCANS.move_to_end(key)
            return _SCANS[key]
        job = _JOBS.get(key)
        if job is None:
            job = _JOBS[key] = ScanJob(key, path)
        job.wanted_at = time.monotonic()
    while not job.done.wait(0.1):
        on_progress(job.progress)         # raises when the page has gone away
        job.wanted_at = time.monotonic()
    if job.error is not None:
        raise job.error
    return job.scan


# ---- video actions: each sends progress events and then its result ---------------------------
def _jpeg(image, longest: int, quality: int) -> str:
    image.thumbnail((longest, longest))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def video_poster(request: dict, send) -> None:
    """The first frame, to draw regions on. Reads nothing else."""
    path, = resolve(request.get("source"), video.SUFFIXES)
    send({"result": {"image": _jpeg(video.first_frame(path), 1280, 85)}})


def video_preview(request: dict, send) -> None:
    path, = resolve(request.get("source"), video.SUFFIXES)
    rules = video.Rules.from_request(request)
    scanned = get_scan(path, _throttled(send, "Analysing video"))
    choice = video.choose(scanned, rules)
    rows, columns = scanned.change.shape[1:]
    send({"result": {
        "frames_total": len(scanned.time), "duration": float(scanned.time[-1]),
        "fps": scanned.fps, "size": scanned.size, "grid": [columns, rows],
        "starts": [round(value, 3) for value in choice["starts"]],
        "ends": [round(value, 3) for value in choice["ends"]],
        "outcomes": choice["outcomes"], "kept": choice["kept"],
        "scores": {"motion": series.thin(scanned.time, choice["motion"], 1200),
                   "brightness": series.thin(scanned.time, scanned.brightness),
                   "sharpness": series.thin(scanned.time, scanned.sharpness)}}})
    have = request.get("have")               # thumbnails the page still holds from last time
    have = {index for index in have if isinstance(index, int)} if isinstance(have, list) else set()
    missing = [item["frame"] for item in choice["kept"] if item["frame"] not in have]
    for index, image in video.read_frames(path, scanned, missing):
        send({"thumbnail": index, "image": _jpeg(image, 480, 80)})


def video_frame(request: dict, send) -> None:
    """One frame to look at, with the movement the rules see in it.

    Ask by frame number, or by time for the nearest one. Times can repeat; numbers cannot.
    Looking never starts a scan: only processing does.
    """
    path, = resolve(request.get("source"), video.SUFFIXES)
    with _SCANS_LOCK:
        scanned = _SCANS.get(_scan_key(path))
    if scanned is None:
        raise ValueError("Process this video again to look through it.")
    index, moment, last = request.get("frame"), request.get("time"), len(scanned.time) - 1
    if index is None:
        if isinstance(moment, bool) or not isinstance(moment, (int, float)) or moment != moment:
            raise ValueError("time must be a number of seconds")
        after = min(last, int(np.searchsorted(scanned.time, moment)))
        index = min((max(0, after - 1), after), key=lambda i: abs(scanned.time[i] - moment))
    elif isinstance(index, bool) or not isinstance(index, int):
        raise ValueError("frame must be a whole number")
    index = min(last, max(0, index))
    (_, image), = video.read_frames(path, scanned, [index])
    send({"result": {"frame": index, "time": float(scanned.time[index]),
                     "brightness": round(float(scanned.brightness[index]), 1),
                     "sharpness": round(float(scanned.sharpness[index]), 1),
                     "change": (scanned.change[index] / video.CHANGE_STEPS).ravel().tolist(),
                     "image": _jpeg(image, 1280, 85)}})


def video_export(request: dict, send) -> None:
    path, = resolve(request.get("source"), video.SUFFIXES)
    rules = video.Rules.from_request(request)
    scanned = get_scan(path, _throttled(send, "Analysing video"))
    kept = video.choose(scanned, rules)["kept"]
    if not kept:
        raise ValueError("No frames pass these rules, so there is nothing to save.")
    names = {item["frame"]: video.frame_filename(item) for item in kept}
    folder = new_run("frames", path.stem)
    try:
        (folder / "frames").mkdir()
        report = _throttled(send, "Saving frames")
        for done, (index, image) in enumerate(video.read_frames(path, scanned, names), 1):
            image.save(folder / "frames" / names[index], quality=92)
            report(done / len(kept))
        with open(folder / "frames.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "frame", "time_seconds", "brightness", "sharpness",
                             "motion_percent", "group_start_seconds", "group_end_seconds"])
            writer.writerows([f"frames/{names[item['frame']]}", *item.values()] for item in kept)
        (folder / "settings.json").write_text(
            json.dumps(video.settings(path, scanned, rules, len(kept)), indent=2) + "\n")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    send({"saved": {"run": folder.name, "count": len(kept)}})


def _throttled(send, label: str):
    """Progress callback that reports at most four times a second."""
    last = 0.0

    def report(fraction) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last >= 0.25:
            last = now
            send({"progress": fraction, "label": label})
    return report


# ---- time-series actions -------------------------------------------------------------------
def series_inspect(request: dict, send) -> None:
    send({"result": series.inspect(resolve(request.get("source"), series.SUFFIXES))})


def series_preview(request: dict, send) -> None:
    paths = resolve(request.get("source"), series.SUFFIXES)
    send({"result": series.curate(paths, series.Options.from_request(request))})


def series_export(request: dict, send) -> None:
    paths = resolve(request.get("source"), series.SUFFIXES)
    options = series.Options.from_request(request)
    folder = new_run("dataset", paths[0].stem if len(paths) == 1 else paths[0].parent.name)
    try:
        count = series.export(paths, options, folder)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    send({"saved": {"run": folder.name, "count": count}})


ACTIONS = {"/api/video/poster": video_poster, "/api/video/preview": video_preview,
           "/api/video/frame": video_frame, "/api/video/export": video_export,
           "/api/series/inspect": series_inspect, "/api/series/preview": series_preview,
           "/api/series/export": series_export}


# ---- HTTP ----------------------------------------------------------------------------------
def host_allowed(host: str) -> bool:
    """Whether a Host header names this server: localhost, an IP address, or an allowed name.

    A hostile website can point its own name at this computer (DNS rebinding), and the browser
    then treats the two as one site. It still sends that name here, so unknown names are refused.
    """
    try:
        name = urlsplit(f"//{host}").hostname or ""
        return name in ALLOWED_HOSTS or bool(ipaddress.ip_address(name))
    except ValueError:
        return False


class Handler(BaseHTTPRequestHandler):
    server_version = "kuration"

    def _trusted(self) -> bool:
        """Refuse pages of other websites, which a browser would otherwise let in."""
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        if not host_allowed(host):
            self._json(403, {"error": f"Open this page at http://localhost:{PORT}, or add its "
                                      "name to KURATION_ALLOWED_HOSTS."})
        elif origin is not None and origin.partition("://")[2].lower() != host.lower():
            self._json(403, {"error": "Requests from other websites are refused."})
        else:
            return True
        return False

    def do_GET(self) -> None:
        if not self._trusted():
            return
        url = urlsplit(self.path)
        if url.path in PAGES:
            name, content_type = PAGES[url.path]
            self._reply(200, (STATIC / name).read_bytes(), f"{content_type}; charset=utf-8")
        elif url.path == "/api/sources":
            self._json(200, list_sources())
        elif url.path == "/api/runs":
            self._json(200, {"runs": list_runs()})
        elif url.path == "/api/download":
            self._download(parse_qs(url.query).get("run", [""])[0])
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Run an action. The reply is one JSON object per line, so progress can stream."""
        if not self._trusted():
            return None
        action = ACTIONS.get(urlsplit(self.path).path)
        if action is None:
            return self._json(404, {"error": "not found"})
        # Other websites cannot send this content type without permission this server never gives.
        if self.headers.get_content_type() != "application/json":
            return self._json(415, {"error": "send application/json"})
        try:
            length = int(self.headers.get("Content-Length", ""))
            request = json.loads(self.rfile.read(length)) if 0 < length <= 65536 else None
        except ValueError:
            request = None
        if not isinstance(request, dict):
            return self._json(400, {"error": "expected a small JSON object"})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def send(event: dict) -> None:
            self.wfile.write(json.dumps(event, allow_nan=False).encode() + b"\n")

        try:
            action(request, send)
        except (BrokenPipeError, ConnectionResetError):
            pass                                  # the page moved on; stop working for it
        except ValueError as error:
            send({"error": str(error)})
        except Exception:
            traceback.print_exc()
            send({"error": "Something went wrong. The container log has the details."})

    def do_PUT(self) -> None:
        """Upload one file: PUT /api/upload?name=clip.mp4 with the raw bytes as the body."""
        self.close_connection = True
        if not self._trusted():
            return None
        url = urlsplit(self.path)
        if url.path != "/api/upload":
            return self._json(404, {"error": "not found"})
        original = parse_qs(url.query).get("name", [""])[0].replace("\\", "/").rsplit("/", 1)[-1]
        name = Path(re.sub(r"[^\w .()-]+", "_", original).strip(" ."))
        if not name.stem or name.suffix.lower() not in video.SUFFIXES + series.SUFFIXES:
            return self._json(415, {"error": "Upload an MP4, M4V, MOV, CSV or Parquet file."})
        try:
            remaining = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._json(411, {"error": "upload size is missing"})
        if not 0 < remaining <= MAX_UPLOAD:
            return self._json(413, {"error": f"Uploads can be up to {MAX_UPLOAD >> 20:,} MB. "
                                             "Put larger files in the data folder instead."})
        folder = DATA / "uploads"
        partial = folder / f".{threading.get_ident()}-{time.time_ns()}.part"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with open(partial, "wb") as handle:
                while remaining:
                    block = self.rfile.read(min(remaining, 1 << 20))
                    if not block:
                        return None               # upload cancelled
                    handle.write(block)
                    remaining -= len(block)
            target, number = folder / name, 1
            while True:
                try:
                    open(target, "xb").close()    # claim the name without replacing a file
                    os.replace(partial, target)
                    break
                except FileExistsError:
                    if filecmp.cmp(partial, target, shallow=False):
                        break                     # the same file again: use the one we have
                    number += 1
                    target = folder / f"{name.stem} ({number}){name.suffix}"
        except OSError as error:
            print(f"upload failed: {error}", file=sys.stderr)
            return self._json(507, {"error": f"Could not store the upload: {error.strerror}"})
        finally:
            partial.unlink(missing_ok=True)
        self._json(201, {"id": f"data/uploads/{target.name}"})

    def _download(self, run: str) -> None:
        folder = DATA / "out" / run
        if not RUN_NAME.fullmatch(run) or not folder.is_dir():
            return self._json(404, {"error": "that result no longer exists"})
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(run)}.zip")
        self.end_headers()
        try:
            # JPEGs and shards barely compress, so store them and stream straight to the browser.
            with zipfile.ZipFile(self.wfile, "w", zipfile.ZIP_STORED) as archive:
                for path in sorted(folder.rglob("*")):
                    inside = path.relative_to(folder)
                    if path.is_file() and not any(part.startswith(".") for part in inside.parts):
                        archive.write(path, Path(run) / inside)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, body: dict) -> None:
        self._reply(status, json.dumps(body).encode(), "application/json")

    def _reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code="-", size="-") -> None:
        if self.command != "GET":
            super().log_request(code, size)


def use_data_folder_owner() -> None:
    """Stop being root and become /data's owner, so results on the host belong to the user."""
    owner = DATA.stat()
    if os.getuid() == 0 and owner.st_uid != 0:
        os.setgroups([])
        os.setgid(owner.st_gid)
        os.setuid(owner.st_uid)


def main() -> None:
    warnings.filterwarnings("ignore", message="binning axis .* is constant")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))     # so `docker stop` is immediate
    DATA.mkdir(parents=True, exist_ok=True)
    use_data_folder_owner()
    if not os.access(DATA, os.W_OK):
        sys.exit(f"{DATA} is not writable by user {os.getuid()}; check the mounted folder.")
    server = ThreadingHTTPServer(("", PORT), Handler)
    print(f"Kuration is ready: http://localhost:{PORT}", flush=True)
    if not os.path.ismount(DATA):
        print("No folder is mounted at /data, so results are lost when this container is "
              "removed. Add: -v \"$(pwd)/data:/data\"", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
