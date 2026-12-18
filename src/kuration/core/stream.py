"""Live RTSP sources: record a bounded clip, then curate it like any other video.

Video is decoded lazily: frames are listed first, and a later stage seeks back to decode the ones
it needs. A live stream cannot be rewound, so a stream source is first recorded to a local MP4
for a fixed duration. The recording copies the camera's compressed video as it arrives, without
re-encoding, so it costs little CPU and loses no quality, and every later stage reads an ordinary
file. Audio and data tracks are left out.

Stream URLs often carry credentials. Messages, file names, and the pipeline's recorded operations
show a URL only as `redact` returns it: without its username and password, and with the value of
every ``name=value`` parameter hidden unless the name picks a channel or stream. The rest of the
path is shown, because it is what tells one stream from another.
"""
from __future__ import annotations

import atexit
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Iterable, Optional
from urllib.parse import SplitResult, urlsplit, urlunsplit
import warnings

STREAM_SCHEMES = ("rtsp", "rtsps")
TRANSPORTS = ("tcp", "udp")
RECORDING_SUFFIXES = (".mp4", ".m4v", ".mov")
# The only parameters shown. Cameras name their credentials in too many ways (user, pwd, apikey,
# token, ...) for a list of what to hide to be complete.
_SHOWN = "channel|channelno|chn|ch|stream|streamtype|subtype|profile"
_SHOWN_PARAMETER = re.compile(rf"(?:{_SHOWN})=[^=]*", re.IGNORECASE)
# Some cameras join parameters with underscores: "user=admin_password=x_channel=1".
_SEPARATOR = re.compile(rf"([&;]|_(?=(?:{_SHOWN})=))", re.IGNORECASE)


def is_stream(source) -> bool:
    """Whether `source` is a live stream URL (``rtsp://`` or ``rtsps://``)."""
    if not isinstance(source, str):
        return False
    scheme, separator, _ = source.strip().partition("://")
    return bool(separator) and scheme.lower() in STREAM_SCHEMES


def _split(url: str) -> Optional[SplitResult]:
    """The URL's parts, or None when an unescaped ``/ ? # @`` in its password broke them up."""
    try:
        parts = urlsplit(url.strip())
        _ = parts.port                     # raises when it is not a number
    except ValueError:
        return None
    stray = parts.path + parts.fragment + ("" if parts.path else parts.query)
    return None if "@" in stray else parts


def _mask(parameters: str) -> str:
    def one(piece: str) -> str:
        if not piece or _SHOWN_PARAMETER.fullmatch(piece):
            return piece
        name, equals, _ = piece.partition("=")
        return f"{name}=***" if equals else "***"
    pieces = _SEPARATOR.split(parameters)  # parameters and the separators between them
    return "".join(piece if index % 2 else one(piece) for index, piece in enumerate(pieces))


def redact(url: str) -> str:
    """The URL without credentials: no user or password, and unknown parameters' values hidden."""
    parts = _split(url)
    if parts is None:
        return f"{url.strip().partition('://')[0]}://***"
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    path = parts.path
    if "=" in path:                        # parameters in the path, from that segment on
        start = path.rfind("/", 0, path.index("=")) + 1
        path = path[:start] + _mask(path[start:])
    return urlunsplit((parts.scheme, host, path, _mask(parts.query), ""))


def display_name(source: str) -> str:
    """`source` as messages and records may show it: stream URLs lose their credentials."""
    return redact(source) if is_stream(source) else source


def _check_url(url) -> None:
    if not is_stream(url):
        raise ValueError("record_stream needs an rtsp:// or rtsps:// URL")
    parts = _split(url)
    if parts is None:
        raise ValueError("the stream URL cannot be read. Percent-encode special characters in "
                         "its username and password: @ as %40, / as %2F, ? as %3F, # as %23, "
                         ": as %3A")
    if not parts.hostname:
        raise ValueError(f"stream URL {redact(url)!r} has no host")


def _seconds(name: str, value) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive number of seconds, got {value!r}")
    return float(value)


def _copy_stream(output, stream):
    add = getattr(output, "add_stream_from_template", None)
    return add(stream) if add is not None else output.add_stream(template=stream)


def _reason(error, timeout: float, waited: float) -> str:
    """What went wrong, from a PyAV error, without the URL that PyAV puts in its message."""
    import av
    if isinstance(error, getattr(av.error, "ExitError", ())) or waited >= timeout:
        return f"no answer within {timeout:g} s"
    return getattr(error, "strerror", None) or type(error).__name__


def _failure(error, url: str, timeout: float, waited: float) -> Exception:
    """The error to raise for a PyAV error, naming the stream without its credentials.

    Callers raise it outside their ``except`` block, so the original error, whose message holds
    the full URL, does not travel along as its context.
    """
    message = f"could not record {redact(url)}: {_reason(error, timeout, waited)}"
    return ConnectionError(message) if isinstance(error, OSError) else ValueError(message)


def record_stream(url: str, path, *, duration: float, transport: str = "tcp",
                  timeout: float = 10.0) -> str:
    """Record `duration` seconds of a live RTSP stream's video to an MP4 file; return its path.

    The recording starts at the first key frame, so it decodes from its first frame, and its
    times count from zero. Packets are copied, not re-encoded. `transport` is how RTP travels:
    ``"tcp"`` (default) survives firewalls and lossy links; ``"udp"`` has lower latency.
    Connecting fails if the camera does not answer within `timeout` seconds. A camera that
    stops sending part-way keeps what was recorded, with a ``RuntimeWarning``. The file appears
    only once the recording is complete, so a failure never leaves a partial video at `path`.
    """
    return _record(url, path, duration=duration, transport=transport, timeout=timeout)


class _Stopped(Exception):
    """Another camera failed, so this recording is no longer wanted."""


def _record(url: str, path, *, duration: float, transport: str = "tcp", timeout: float = 10.0,
            stop: Optional[threading.Event] = None) -> str:
    """`record_stream`, abandoned with `_Stopped` soon after `stop` is set."""
    _check_url(url)
    url = url.strip()
    stop = stop or threading.Event()
    duration = _seconds("duration", duration)
    timeout = _seconds("timeout", timeout)
    if transport not in TRANSPORTS:
        raise ValueError(f"transport must be one of {TRANSPORTS}, got {transport!r}")
    target = Path(path)
    if target.suffix.lower() not in RECORDING_SUFFIXES:
        raise ValueError(f"record_stream writes MP4 video: {str(path)!r} must end in .mp4, "
                         f".m4v, or .mov")
    from .media import _av
    av = _av()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{os.getpid()}-{threading.get_ident()}.part")
    failure: Optional[Exception] = None
    opened = time.monotonic()
    try:
        if stop.is_set():
            raise _Stopped
        try:
            source = av.open(url, options={"rtsp_transport": transport},
                             timeout=(timeout, timeout))
        except av.error.FFmpegError as error:
            failure = _failure(error, url, timeout, time.monotonic() - opened)
        if failure is None:
            with source:
                stream = next((s for s in source.streams if s.type == "video"), None)
                if stream is None:
                    raise ValueError(f"stream {redact(url)!r} has no video track")
                with av.open(str(partial), "w", format="mp4") as output:
                    recorded, stopped = _copy_packets(av, source, stream, output,
                                                      _copy_stream(output, stream),
                                                      duration, timeout, redact(url), stop)
            if recorded is None:
                failure = _failure(stopped, url, timeout, 0.0)
            else:
                os.replace(partial, target)
                if stopped is not None or recorded < duration * 0.9:
                    reason = f" ({_reason(stopped, timeout, 0.0)})" if stopped else ""
                    warnings.warn(f"stream {redact(url)} stopped after {recorded:.1f} s of the "
                                  f"{duration:g} s requested{reason}", RuntimeWarning,
                                  stacklevel=3)
    finally:
        partial.unlink(missing_ok=True)
    if failure is not None:
        raise failure
    return str(target)


def _copy_packets(av, source, stream, output, copy, duration: float, timeout: float,
                  name: str, stop: threading.Event):
    """Copy packets from the first key frame for `duration` seconds.

    Returns ``(seconds kept, error that stopped the stream or None)``; the seconds are ``None``
    when the stream failed before its first key frame.
    """
    time_base = stream.time_base
    started = time.monotonic()
    first = None
    last_dts = None
    kept = 0.0
    packets = source.demux(stream)
    while True:
        try:
            packet = next(packets)
        except StopIteration:
            break
        except av.error.FFmpegError as error:
            return (None if first is None else _seconds_kept(kept, stream)), error
        if stop.is_set():
            raise _Stopped
        if packet.dts is None or packet.pts is None or packet.size == 0:
            continue                       # end-of-stream markers and empty packets
        if first is None:
            if not packet.is_keyframe:
                if time.monotonic() - started > timeout:
                    raise ValueError(f"could not record {name}: no key frame arrived within "
                                     f"{timeout:g} s")
                continue
            first = packet.dts
            started = time.monotonic()
        dts, pts = packet.dts - first, packet.pts - first
        if float(dts * time_base) >= duration:
            break
        # After packet loss some cameras repeat or step back a timestamp; MP4 needs order.
        if last_dts is not None and dts <= last_dts:
            pts += last_dts + 1 - dts
            dts = last_dts + 1
        packet.dts, packet.pts = dts, max(pts, dts)
        last_dts = dts
        packet.stream = copy
        output.mux(packet)
        kept = float(dts * time_base)
        # A camera whose clock stalls would otherwise be recorded forever.
        if time.monotonic() - started > duration + timeout:
            break
    if first is None:
        raise ValueError(f"could not record {name}: the stream ended before any video arrived")
    return _seconds_kept(kept, stream), None


def _seconds_kept(last_time: float, stream) -> float:
    """Recorded length: the last frame's start plus one frame."""
    return last_time + (1 / float(stream.average_rate) if stream.average_rate else 0.0)


# ---- streams as input() sources -------------------------------------------------------------
_TEMPORARY: Optional[Path] = None
_TEMPORARY_LOCK = threading.Lock()


def _temporary_folder() -> Path:
    """One private folder per process for recordings nobody asked to keep; removed at exit."""
    global _TEMPORARY
    with _TEMPORARY_LOCK:
        if _TEMPORARY is None or not _TEMPORARY.is_dir():
            _TEMPORARY = Path(tempfile.mkdtemp(prefix="kuration-streams-"))
            atexit.register(shutil.rmtree, _TEMPORARY, ignore_errors=True)
        return _TEMPORARY


def recording_name(url: str, started: datetime) -> str:
    """A file name for a recording: host, stream name, a short hash, and the start time.

    Everything comes from the redacted URL. The hash tells two channels of one camera apart.
    """
    shown = redact(url)
    parts = urlsplit(shown)
    last = parts.path.rstrip("/").rsplit("/", 1)[-1]
    label = parts.hostname or "stream"
    if last and "=" not in last:
        label = f"{label}-{last}"
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("._-")[:60] or "stream"
    digest = hashlib.sha256(shown.encode()).hexdigest()[:6]
    return f"{label}-{digest}-{started:%Y%m%d-%H%M%S}.mp4"


def record_sources(sources: Iterable[str], *, duration, folder=None) -> list[str]:
    """Record every stream in `sources` at the same time; return them replaced by recordings.

    Files in `sources` are returned unchanged. Recordings go to `folder`, or to a temporary
    folder that is removed when the process exits. If one stream fails, the others stop and its
    error is raised. Recordings that had already finished stay in `folder` and are listed in a
    note on the error; in the temporary folder they are deleted.
    """
    from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
    sources = list(sources)
    urls = [source for source in sources if is_stream(source)]
    for url in urls:
        _check_url(url)
    repeated = sorted({redact(url) for url in urls if urls.count(url) > 1})
    if repeated:
        raise ValueError(f"stream(s) {repeated} are listed more than once; each needs one entry")
    duration = _seconds("duration", duration)
    if not urls:
        return sources
    destination = Path(folder) if folder is not None else _temporary_folder()
    started = datetime.now()
    targets: dict[str, Path] = {}
    for url in urls:
        first = target = destination / recording_name(url, started)
        number = 2
        while target.exists() or target in targets.values():
            target = first.with_name(f"{first.stem}-{number}{first.suffix}")
            number += 1
        targets[url] = target
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=len(urls), thread_name_prefix="kuration-record") as pool:
        jobs = {url: pool.submit(_record, url, targets[url], duration=duration, stop=stop)
                for url in urls}
        try:
            done = wait(jobs.values(), return_when=FIRST_EXCEPTION).done
        finally:
            stop.set()                     # after a failure, or Ctrl-C, the rest end early
    failure = next((job.exception() for job in done if job.exception() is not None), None)
    if failure is None:
        recorded = {url: job.result() for url, job in jobs.items()}
        return [recorded.get(source, source) for source in sources]
    finished = [job.result() for job in jobs.values() if job.exception() is None]
    if folder is None:
        for path in finished:
            Path(path).unlink(missing_ok=True)
    elif finished:
        failure.add_note("Recordings that had already finished were kept: " + ", ".join(finished))
    raise failure
