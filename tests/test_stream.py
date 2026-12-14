"""Live RTSP sources: recording, input() integration, and keeping credentials private.

No camera is needed. Most tests open a local clip in place of the RTSP URL, so every packet goes
through the real recording code; failures use real local sockets that refuse or never answer.
"""
from __future__ import annotations

from datetime import datetime
import json
import socket
import threading
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")

import kuration  # noqa: E402
from kuration import register_batch_transform  # noqa: E402
from kuration.core import stream  # noqa: E402
from kuration.core.infer import sniff  # noqa: E402

SECRET = "Pa55word-xyz"
CAMERA = f"rtsp://admin:{SECRET}@cam.local:554/Streaming/Channels/101"


@register_batch_transform("tests/stream-brightness", outputs=("brightness",),
                          inputs=("media:frame",),
                          media_requirements={"kind": "video-frame", "layout": "HWC"})
class Brightness:
    def __init__(self, device="cpu"):
        pass

    def transform_batch(self, batch, ctx):
        return {"brightness": batch["media:frame"].mean(axis=(1, 2, 3, 4))}


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> Path:
    """Four seconds at 25 fps with a key frame every ten frames, like a camera's stream."""
    path = tmp_path_factory.mktemp("clip") / "camera.mp4"
    with av.open(str(path), "w") as output:
        video = output.add_stream("libx264", rate=25, options={"g": "10", "bf": "0"})
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        for index in range(100):
            picture = np.full((48, 64, 3), index * 2, np.uint8)
            output.mux(video.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        output.mux(video.encode())
    return path


class _Joined:
    """A local clip seen as a camera that is already part-way through a group of pictures."""

    def __init__(self, container, skip: int, repeat_at: int | None):
        self._container, self._skip, self._repeat_at = container, skip, repeat_at
        self.streams = container.streams

    def demux(self, video):
        previous = None
        for number, packet in enumerate(self._container.demux(video)):
            if number < self._skip:
                continue
            if number == self._repeat_at and previous is not None:
                packet.dts = previous          # a timestamp repeated after packet loss
            previous = packet.dts
            yield packet

    def __enter__(self):
        return self

    def __exit__(self, *details):
        self._container.close()


@pytest.fixture
def camera(clip, monkeypatch):
    """Make rtsp:// URLs open the local clip; returns the settings and the URLs opened."""
    real_open = av.open
    settings = {"skip": 3, "repeat_at": None}
    opened = []

    def fake_open(target, *args, **kwargs):
        if stream.is_stream(str(target)):
            opened.append((target, kwargs))
            return _Joined(real_open(str(clip)), settings["skip"], settings["repeat_at"])
        return real_open(target, *args, **kwargs)
    monkeypatch.setattr(av, "open", fake_open)
    return settings, opened


def _frames(path) -> list:
    with av.open(str(path)) as container:
        return [(frame.key_frame, float(frame.pts * frame.time_base))
                for frame in container.decode(video=0)]


def test_recording_starts_at_a_key_frame_and_counts_from_zero(camera, tmp_path):
    path = kuration.record_stream(CAMERA, tmp_path / "door.mp4", duration=2)
    frames = _frames(path)
    assert len(frames) == 50
    assert frames[0] == (True, 0.0)
    assert camera[1][0][1]["options"] == {"rtsp_transport": "tcp"}


def test_a_repeated_timestamp_is_repaired(camera, tmp_path):
    camera[0]["repeat_at"] = 25
    frames = _frames(kuration.record_stream(CAMERA, tmp_path / "door.mp4", duration=2))
    times = [time for _, time in frames]
    assert len(frames) == 50 and times == sorted(times) and len(set(times)) == 50


def test_a_stream_that_ends_early_keeps_what_arrived(camera, clip, tmp_path):
    with av.open(str(clip)) as container:
        keys = [number for number, packet in enumerate(container.demux(video=0))
                if packet.is_keyframe and packet.size]
    remaining = 100 - next(key for key in keys if key >= camera[0]["skip"])
    with pytest.warns(RuntimeWarning, match=rf"stopped after {remaining / 25:.1f} s of the 60 s"):
        path = kuration.record_stream(CAMERA, tmp_path / "door.mp4", duration=60)
    assert len(_frames(path)) == remaining
    assert SECRET not in Path(path).name


def test_input_records_every_camera_and_curates_the_recordings(camera, tmp_path):
    urls = [CAMERA, f"rtsp://admin:{SECRET}@cam.local/cam/realmonitor?channel=2&subtype=0"]
    pipeline = kuration.input(urls, duration=2, record_to=tmp_path / "clips")
    recordings = [Path(source) for source in pipeline.sources]
    assert [path.parent for path in recordings] == [tmp_path / "clips"] * 2
    assert all(path.is_file() and len(_frames(path)) == 50 for path in recordings)
    assert [url for url, _ in camera[1]] == urls      # the query was not read as a glob
    result = (pipeline.window(25).transform("tests/stream-brightness", batch_size=4)
              .curate("top-k", n=1, weights={"brightness": 1}).collect())
    assert len(result.all_segments) == 4             # two cameras, two seconds, one-second windows
    # Frames are decoded from the recordings: the clip brightens over time.
    assert result.selected[0].start_idx == 25

    published = json.dumps(pipeline._ops) + json.dumps(pipeline.describe(), default=str)
    for private in (SECRET, "admin", str(tmp_path)):
        assert private not in published
        assert not any(private in path.name for path in recordings)


def test_recordings_nobody_keeps_go_to_one_temporary_folder(camera):
    first = Path(kuration.input(CAMERA, duration=1).sources[0])
    second = Path(kuration.input(CAMERA, duration=1).sources[0])
    assert first.parent == second.parent and first != second
    assert first.parent.name.startswith("kuration-streams-")


@pytest.mark.parametrize("source, arguments, message", [
    (CAMERA, {}, "needs duration="),
    ("clip.mp4", {"duration": 5}, "apply only to rtsp://"),
    ("clip.mp4", {"record_to": "clips"}, "apply only to rtsp://"),
    (CAMERA, {"duration": -1}, "positive number of seconds"),
])
def test_input_explains_wrong_stream_arguments(source, arguments, message):
    with pytest.raises(ValueError, match=message):
        kuration.input(source, **arguments)


def _assert_private(error: BaseException) -> None:
    assert SECRET not in str(error) and "admin" not in str(error)
    assert error.__cause__ is None and error.__context__ is None   # PyAV's message holds the URL


def test_a_refused_connection_names_the_camera_but_not_its_password(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]               # closed again, so nothing listens there
    with pytest.raises(ConnectionError, match=f"rtsp://127.0.0.1:{port}/live") as caught:
        kuration.record_stream(f"rtsp://admin:{SECRET}@127.0.0.1:{port}/live",
                               tmp_path / "x.mp4", duration=1, timeout=2)
    _assert_private(caught.value)
    assert not list(tmp_path.iterdir())


def test_a_camera_that_never_answers_times_out(tmp_path):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        accepted = []
        threading.Thread(target=lambda: accepted.append(server.accept()), daemon=True).start()
        port = server.getsockname()[1]
        with pytest.raises(ValueError, match=r"no answer within 0\.5 s") as caught:
            kuration.record_stream(f"rtsp://admin:{SECRET}@127.0.0.1:{port}/live",
                                   tmp_path / "x.mp4", duration=1, timeout=0.5)
    _assert_private(caught.value)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("url, arguments, message", [
    ("http://cam.local/live.mp4", {}, "rtsp:// or rtsps://"),
    (f"https://admin:{SECRET}@cam.local/live", {}, "rtsp:// or rtsps://"),
    ("rtsp:///live", {}, "has no host"),
    (CAMERA, {"duration": float("nan")}, "positive number"),
    (CAMERA, {"duration": True}, "positive number"),
    (CAMERA, {"timeout": 0}, "positive number"),
    (CAMERA, {"transport": "http"}, "transport must be"),
    (CAMERA, {"path": "door.avi"}, "must end in .mp4"),
])
def test_record_stream_checks_its_arguments(url, arguments, message, tmp_path):
    arguments = {"duration": 1, **arguments}
    path = tmp_path / arguments.pop("path", "door.mp4")
    with pytest.raises(ValueError, match=message) as caught:
        kuration.record_stream(url, path, **arguments)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("url, shown", [
    (CAMERA, "rtsp://cam.local:554/Streaming/Channels/101"),
    ("rtsp://cam.local/user=admin&password=x1&channel=1.sdp",
     "rtsp://cam.local/user=admin&password=***&channel=1.sdp"),
    ("rtsps://u:p@[fe80::1]:322/live?token=abc&ch=2", "rtsps://[fe80::1]:322/live?token=***&ch=2"),
])
def test_redact(url, shown):
    assert stream.redact(url) == shown


def test_recording_names_tell_channels_apart_without_credentials():
    started = datetime(2026, 12, 14, 9, 30, 5)
    first = stream.recording_name(f"{CAMERA}?channel=1", started)
    second = stream.recording_name(f"{CAMERA}?channel=2", started)
    assert first.startswith("cam.local-101-") and first.endswith("-20261214-093005.mp4")
    assert first != second
    hidden = stream.recording_name(f"rtsp://cam.local/user=admin&password={SECRET}", started)
    assert hidden.startswith("cam.local-") and SECRET not in hidden and "admin" not in hidden


def test_stream_urls_are_video_sources():
    assert sniff("rtsp://cam.local/live") == sniff("RTSPS://cam.local/live?x=1") == "video"
    assert not stream.is_stream("clips/rtsp.mp4")
