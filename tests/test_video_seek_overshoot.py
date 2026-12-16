"""decode_batch must still find its frames when a backward seek lands after the target."""
from __future__ import annotations

import numpy as np
import pytest

import kuration.core.media as media
from kuration import PyAVMediaProvider

av = pytest.importorskip("av")

FRAMES, FPS = 90, 10          # 9 s, one keyframe every 2 s
KEYFRAME_EVERY = 20


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("seek") / "clip.mp4"
    rng = np.random.default_rng(5)
    base = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264" if "libx264" in av.codecs_available else "mpeg4",
                                      rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = KEYFRAME_EVERY
        for i in range(FRAMES):
            image = np.roll(base, i * 3, axis=1).copy()
            image[:, :6, :] = (i * 7) % 256
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


@pytest.fixture(scope="module")
def reference(clip):
    provider = PyAVMediaProvider()
    refs = list(provider.iter_refs(clip))
    return refs, provider.decode_batch(refs)


class OvershootingContainer:
    """Delegates to a real container, but a seek into `zone` lands at the zone's end instead,
    the way some real files land on a later keyframe than the target."""

    def __init__(self, container, zone):
        self._container, self._zone, self.seeks = container, zone, []

    def seek(self, target, **kwargs):
        low, high = self._zone
        landed = high if low <= target < high else target
        self.seeks.append((target, landed))
        return self._container.seek(landed, **kwargs)

    def __enter__(self):
        self._container.__enter__()
        return self

    def __exit__(self, *exc):
        return self._container.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._container, name)


class OvershootingAv:
    def __init__(self, zone):
        self.zone, self.opened = zone, []

    def __getattr__(self, name):
        return getattr(av, name)

    def open(self, *args, **kwargs):
        container = OvershootingContainer(av.open(*args, **kwargs), self.zone)
        self.opened.append(container)
        return container


def zone_in_ticks(refs):
    # frames 45..59 are the "bad zone": a seek to any of them lands on frame 60's timestamp
    return int(refs[45].pts), int(refs[60].pts)


def test_frames_inside_the_overshoot_zone_are_still_decoded(clip, reference, monkeypatch):
    refs, expected = reference
    fake = OvershootingAv(zone_in_ticks(refs))
    monkeypatch.setattr(media, "_av", lambda: fake)
    got = PyAVMediaProvider().decode_batch(refs[48:56])
    assert np.array_equal(got, expected[48:56])
    seeks = [s for c in fake.opened for s in c.seeks]
    assert len(seeks) >= 2 and seeks[0][0] != seeks[0][1]       # it really overshot, then retried


def test_every_window_matches_the_plain_decode_with_overshooting_seeks(clip, reference,
                                                                      monkeypatch):
    refs, expected = reference
    monkeypatch.setattr(media, "_av", lambda: OvershootingAv(zone_in_ticks(refs)))
    provider = PyAVMediaProvider()
    for start in range(0, FRAMES - 4, 3):
        window = slice(start, start + 4)
        assert np.array_equal(provider.decode_batch(refs[window]), expected[window]), start


def test_a_zone_reaching_back_to_the_start_still_decodes(clip, reference, monkeypatch):
    refs, expected = reference
    monkeypatch.setattr(media, "_av", lambda: OvershootingAv((1, int(refs[30].pts))))
    assert np.array_equal(PyAVMediaProvider().decode_batch(refs[10:13]), expected[10:13])


def test_normal_seeks_are_not_repeated(clip, reference, monkeypatch):
    refs, expected = reference
    fake = OvershootingAv((-2, -1))                            # a zone no target falls in
    monkeypatch.setattr(media, "_av", lambda: fake)
    assert np.array_equal(PyAVMediaProvider().decode_batch(refs[50:54]), expected[50:54])
    assert sum(len(c.seeks) for c in fake.opened) == 1


def test_the_first_window_and_a_single_frame_still_work(clip, reference):
    refs, expected = reference
    provider = PyAVMediaProvider()
    assert np.array_equal(provider.decode_batch(refs[:3]), expected[:3])
    assert np.array_equal(provider.decode_batch(refs[-1:]), expected[-1:])
