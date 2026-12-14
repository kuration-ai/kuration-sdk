"""Live RTSP sources: record a bounded clip, then curate it like any other video.

Video is decoded lazily: frames are listed first, and a later stage seeks back to decode the ones
it needs. A live stream cannot be rewound, so a stream source is first recorded to a local MP4
for a fixed duration. The recording copies the camera's compressed video as it arrives, without
re-encoding, so it costs little CPU and loses no quality, and every later stage reads an ordinary
file. Audio and data tracks are left out.

Stream URLs often carry a username and password. They never appear in file names, messages, or
the pipeline's recorded operations; only the host, port, and path do.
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
from urllib.parse import urlsplit, urlunsplit
import warnings

STREAM_SCHEMES = ("rtsp", "rtsps")
TRANSPORTS = ("tcp", "udp")
RECORDING_SUFFIXES = (".mp4", ".m4v", ".mov")
# Path or query parameters some cameras use for credentials, e.g. ".../user=admin&password=x".
_SECRET_PARAMETER = re.compile(r"(?i)\b(pass(?:word)?|pwd|passwd|token|auth|key)=[^&;/?#]*")


def is_stream(source) -> bool:
    """Whether `source` is a live stream URL (``rtsp://`` or ``rtsps://``)."""
    return isinstance(source, str) and urlsplit(source).scheme.lower() in STREAM_SCHEMES


def redact(url: str) -> str:
    """The URL without its username, password, or credential-like parameters."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is not None:
        host = f"{host}:{port}"
    masked = urlunsplit((parts.scheme, host, parts.path, parts.query, ""))
    return _SECRET_PARAMETER.sub(lambda match: f"{match.group(1)}=***", masked)


def _check_url(url) -> None:
    if not is_stream(url):
        raise ValueError(f"record_stream needs an rtsp:// or rtsps:// URL, got {url!r}"
                         if not isinstance(url, str) or "://" not in url
                         else f"record_stream needs an rtsp:// or rtsps:// URL, got "
                              f"{redact(url)!r}")
    if not urlsplit(url).hostname:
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
    _check_url(url)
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
                                                      duration, timeout, redact(url))
            if recorded is None:
                failure = _failure(stopped, url, timeout, 0.0)
            else:
                if stopped is not None or recorded < duration * 0.9:
                    reason = f" ({_reason(stopped, timeout, 0.0)})" if stopped else ""
                    warnings.warn(f"stream {redact(url)} stopped after {recorded:.1f} s of the "
                                  f"{duration:g} s requested{reason}", RuntimeWarning,
                                  stacklevel=2)
                os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    if failure is not None:
        raise failure
    return str(target)


def _copy_packets(av, source, stream, output, copy, duration: float, timeout: float,
                  name: str):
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

    The hash covers the redacted URL, so two channels of one camera get different names.
    """
    parts = urlsplit(url)
    last = parts.path.rstrip("/").rsplit("/", 1)[-1]
    label = parts.hostname or "stream"
    if last and "=" not in last:
        label = f"{label}-{last}"
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", label).strip("._-")[:60] or "stream"
    digest = hashlib.sha256(redact(url).encode()).hexdigest()[:6]
    return f"{label}-{digest}-{started:%Y%m%d-%H%M%S}.mp4"


def record_sources(sources: Iterable[str], *, duration, folder=None) -> list[str]:
    """Record every stream in `sources` at the same time; return them replaced by recordings.

    Files in `sources` are returned unchanged. Recordings go to `folder`, or to a temporary
    folder that is removed when the process exits.
    """
    from concurrent.futures import ThreadPoolExecutor
    sources = list(sources)
    urls = [source for source in sources if is_stream(source)]
    for url in urls:
        _check_url(url)
    duration = _seconds("duration", duration)
    destination = Path(folder) if folder is not None else _temporary_folder()
    started = datetime.now()
    targets: dict[str, Path] = {}
    for url in urls:
        target = destination / recording_name(url, started)
        number = 2
        while target.exists() or target in targets.values():
            target = target.with_name(f"{target.stem}-{number}{target.suffix}")
            number += 1
        targets[url] = target
    if not urls:
        return sources
    with ThreadPoolExecutor(max_workers=len(urls), thread_name_prefix="kuration-record") as pool:
        jobs = {url: pool.submit(record_stream, url, targets[url], duration=duration)
                for url in urls}
        recorded = {url: job.result() for url, job in jobs.items()}
    return [recorded.get(source, source) for source in sources]
