"""Live RTSP sources: recording, input() integration, and keeping credentials private.

No camera is needed. Most tests open a local clip in place of the RTSP URL, so every packet goes
through the real recording code; failures use real local sockets that refuse or never answer.
"""
from __future__ import annotations

from datetime import datetime
import json
import re
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

av = pytest.importorskip("av")

import kuration  # noqa: E402
from kuration import register_batch_transform  # noqa: E402
from kuration.core import stream  # noqa: E402
from kuration.core._pipeline_support import describe_src  # noqa: E402
from kuration.core.infer import sniff  # noqa: E402

SECRET = "Pa55word-xyz"
CAMERA = f"rtsp://admin:{SECRET}@cam.local:554/Streaming/Channels/101"
BROKEN = f"rtsp://admin:{SECRET}@broken.local/live"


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

    def __init__(self, container, settings: dict):
        self._container, self._settings = container, settings
        self._skip, self._repeat_at = settings["skip"], settings["repeat_at"]
        self.streams = container.streams

    def demux(self, video):
        previous = None
        for number, packet in enumerate(self._container.demux(video)):
            if number < self._skip:
                continue
            if number == self._repeat_at and previous is not None:
                packet.dts = previous          # a timestamp repeated after packet loss
            previous = packet.dts
            time.sleep(self._settings["delay"])
            self._settings["sent"] += 1
            yield packet

    def __enter__(self):
        return self

    def __exit__(self, *details):
        self._container.close()


@pytest.fixture
def camera(clip, monkeypatch):
    """Make rtsp:// URLs open the local clip; returns the settings and the URLs opened.

    BROKEN refuses the connection, after calling settings["before_refusing"].
    """
    real_open = av.open
    settings = {"skip": 3, "repeat_at": None, "delay": 0, "sent": 0,
                "before_refusing": lambda: None}
    opened = []

    def fake_open(target, *args, **kwargs):
        if stream.is_stream(str(target)):
            opened.append((target, kwargs))
            if target == BROKEN:
                settings["before_refusing"]()
                raise av.error.ConnectionRefusedError(111, "Connection refused", target)
            return _Joined(real_open(str(clip)), settings)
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

    # The folder is recorded like a source: its name and a hash, not where it is on this computer.
    assert re.fullmatch(r"clips-[0-9a-f]{12}", pipeline._ops[0]["kwargs"]["record_to"])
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
    for text in (str(error), *getattr(error, "__notes__", [])):
        assert SECRET not in text and "admin" not in text
    assert error.__cause__ is None and error.__context__ is None   # PyAV's message holds the URL


def test_a_failing_camera_stops_the_others(camera, tmp_path):
    camera[0]["delay"] = 0.02
    with pytest.raises(ConnectionError, match="rtsp://broken.local/live: .*refused") as caught:
        kuration.input([CAMERA, BROKEN], duration=60, record_to=tmp_path)
    _assert_private(caught.value)
    assert camera[0]["sent"] < 50                   # the clip has 97 packets left to send
    assert not list(tmp_path.iterdir())


def test_recordings_finished_before_a_failure_are_kept_and_named(camera, tmp_path):
    def wait_for_the_other():
        while not list(tmp_path.glob("*.mp4")):
            time.sleep(0.01)
    camera[0]["before_refusing"] = wait_for_the_other
    with pytest.raises(ConnectionError) as caught:
        kuration.input([CAMERA, BROKEN], duration=1, record_to=tmp_path)
    _assert_private(caught.value)
    kept, = tmp_path.iterdir()
    assert len(_frames(kept)) == 25 and str(kept) in caught.value.__notes__[0]


def test_a_failure_leaves_nothing_in_the_temporary_folder(camera):
    folder = stream._temporary_folder()
    before = set(folder.iterdir())

    def wait_for_the_other():
        while set(folder.glob("*.mp4")) == before:
            time.sleep(0.01)
    camera[0]["before_refusing"] = wait_for_the_other
    with pytest.raises(ConnectionError) as caught:
        kuration.input([CAMERA, BROKEN], duration=1)
    assert set(folder.iterdir()) == before and not hasattr(caught.value, "__notes__")


@pytest.mark.parametrize("record", [
    lambda urls: kuration.input(urls, duration=1),
    lambda urls: stream.record_sources(urls, duration=1),
])
def test_a_camera_listed_twice_is_refused(camera, record):
    with pytest.raises(ValueError, match="duplicate|more than once") as caught:
        record([CAMERA, CAMERA])
    assert "cam.local" in str(caught.value) and not camera[1]
    _assert_private(caught.value)


@pytest.mark.parametrize("use", [
    lambda: kuration.input([CAMERA, "rows.csv"], duration=1),
    lambda: kuration.VideoAdapter([CAMERA]),
    lambda: kuration.input([{"t": 0.0, "v": 1.0}]).join_video({"mem": CAMERA}, on="frame_index"),
])
def test_other_uses_of_a_stream_url_keep_its_credentials_out_of_errors(use):
    with pytest.raises(ValueError, match="cam.local") as caught:
        use()
    _assert_private(caught.value)


@pytest.mark.parametrize("password", [f"a/{SECRET}", f"a#{SECRET}", f"1/{SECRET}", f"1?{SECRET}",
                                      f"a]{SECRET}", f"{SECRET}\u2100"])
def test_an_unescaped_password_is_explained_but_not_shown(password, tmp_path):
    url = f"rtsp://admin:{password}@cam.local/live"
    assert stream.redact(url) == "rtsp://***"
    with pytest.raises(ValueError, match="Percent-encode") as caught:
        kuration.record_stream(url, tmp_path / "x.mp4", duration=1)
    _assert_private(caught.value)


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
    ("rtsp://cam.local/live?user=u1&username=u2&secret=s1&apikey=k1&api_key=k2&pw=p1",
     "rtsp://cam.local/live?user=***&username=***&secret=***&apikey=***&api_key=***&pw=***"),
    ("rtsp://cam.local/live?channel=1&subtype=0&anything=else",
     "rtsp://cam.local/live?channel=1&subtype=0&anything=***"),
    ("rtsp://cam.local/live?password=a/b?c&ch=2", "rtsp://cam.local/live?password=***&ch=2"),
    ("rtsp://cam.local/live?bare-token", "rtsp://cam.local/live?***"),
    ("rtsp://cam.local/user=admin&password=x1&channel=1.sdp",
     "rtsp://cam.local/user=***&password=***&channel=1.sdp"),
    ("rtsp://cam.local/user=admin_password=x1_channel=3_stream=0.sdp?real_stream",
     "rtsp://cam.local/user=***_channel=3_stream=0.sdp?***"),
    ("rtsp://cam.local/app/password=a/b&channel=1",
     "rtsp://cam.local/app/password=***&channel=1"),
    ("rtsp://cam.local/channel=1_password=x1", "rtsp://cam.local/channel=***"),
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
    for url in (f"rtsp://cam.local/user=admin&password={SECRET}",
                f"rtsp://cam.local/password=a/{SECRET}", f"rtsp://cam.local/live?apikey={SECRET}"):
        name = stream.recording_name(url, started)
        assert name.startswith("cam.local-") and SECRET not in name and "admin" not in name


def test_recorded_operations_hide_parameter_credentials():
    for url in (f"rtsp://cam.local/user=admin&password={SECRET}",
                f"rtsp://cam.local/live?user=admin&apikey={SECRET}"):
        described = json.dumps(describe_src([url]))
        assert SECRET not in described and "admin" not in described


def test_stream_urls_are_video_sources():
    assert sniff("rtsp://cam.local/live") == sniff("RTSPS://cam.local/live?x=1") == "video"
    assert not stream.is_stream("clips/rtsp.mp4")
