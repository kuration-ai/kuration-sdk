"""A video can carry a rotation tag; the provider must return frames upright and say so."""
from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from kuration.core.media import (PyAVMediaProvider, VideoAdapter, _display_rotation,
                                 _rotate_upright)

av = pytest.importorskip("av")

H, W = 32, 64
WHITE, RED = (255, 255, 255), (255, 0, 0)


def _write(path, rotation=None):
    """A clip with a white square in the top-left and a red one in the bottom-right corner."""
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        if rotation is not None:
            if not hasattr(stream, "set_display_rotation"):
                pytest.skip("this PyAV cannot write a rotation tag")
            stream.set_display_rotation(rotation)
        for _ in range(3):
            pixels = np.full((H, W, 3), 40, dtype=np.uint8)
            pixels[:12, :12] = WHITE
            pixels[-8:, -8:] = RED
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _decode_first(provider, path):
    refs = list(provider.iter_refs(str(path)))
    return provider.decode_batch(refs[:1])[0]


def _corner(image, vertical, horizontal):
    h, w = image.shape[:2]
    rows = slice(0, 6) if vertical == "top" else slice(h - 6, h)
    cols = slice(0, 6) if horizontal == "left" else slice(w - 6, w)
    return image[rows, cols].reshape(-1, 3).mean(axis=0)


# Where the white (originally top-left) and red (originally bottom-right) squares must end up
# after rotating counter-clockwise by the tag, which is how ffmpeg defines it.
EXPECTED = {
    0: (("top", "left"), ("bottom", "right")),
    90: (("bottom", "left"), ("top", "right")),
    180: (("bottom", "right"), ("top", "left")),
    270: (("top", "right"), ("bottom", "left")),
}


@pytest.mark.parametrize("tag", [0, 90, 180, 270])
def test_frames_come_back_upright_and_probe_agrees(tmp_path, tag):
    path = tmp_path / f"clip{tag}.mp4"
    _write(path, rotation=tag or None)
    provider = PyAVMediaProvider()
    meta = provider.probe(str(path))
    frame = _decode_first(provider, path)
    sideways = tag in (90, 270)
    assert (meta.width, meta.height) == ((H, W) if sideways else (W, H))
    assert frame.shape == (meta.height, meta.width, 3)
    assert meta.rotation == tag
    white_at, red_at = EXPECTED[tag]
    assert _corner(frame, *white_at).min() > 180, "white square is not where it should be"
    assert _corner(frame, *red_at)[0] > 180 and _corner(frame, *red_at)[1] < 90


def test_negative_tags_mean_the_same_as_their_positive_equivalent(tmp_path):
    path = tmp_path / "minus90.mp4"
    _write(path, rotation=-90)
    meta = PyAVMediaProvider().probe(str(path))
    assert meta.rotation == 270 and (meta.width, meta.height) == (H, W)


def test_unrotated_files_are_byte_identical_to_before(tmp_path):
    path = tmp_path / "plain.mp4"
    _write(path)
    new = PyAVMediaProvider()
    off = PyAVMediaProvider(apply_rotation=False)
    assert new.probe(str(path)) == off.probe(str(path))
    refs = list(off.iter_refs(str(path)))
    assert np.array_equal(new.decode_batch(refs), off.decode_batch(refs))


def test_apply_rotation_false_keeps_the_stored_orientation(tmp_path):
    path = tmp_path / "tagged.mp4"
    _write(path, rotation=90)
    off = PyAVMediaProvider(apply_rotation=False)
    meta = off.probe(str(path))
    assert (meta.width, meta.height, meta.rotation) == (W, H, 0)
    raw = _decode_first(off, path)
    assert raw.shape == (H, W, 3)
    upright = _decode_first(PyAVMediaProvider(), path)
    assert np.array_equal(upright, np.rot90(raw, 1))


def test_adapter_schema_matches_the_decoded_frames_of_a_rotated_clip(tmp_path):
    path = tmp_path / "tagged.mp4"
    _write(path, rotation=90)
    adapter = VideoAdapter([str(path)])
    declared = tuple(adapter.schema.media["frame"].shape)
    decoded = adapter.provider.decode_batch(list(adapter.provider.iter_refs(str(path)))[:2])
    assert decoded.shape[1:] == declared == (W, H, 3)


def test_batches_of_several_frames_all_rotate(tmp_path):
    path = tmp_path / "tagged.mp4"
    _write(path, rotation=270)
    provider = PyAVMediaProvider()
    frames = provider.decode_batch(list(provider.iter_refs(str(path))))
    assert frames.shape == (3, W, H, 3)
    assert frames.flags["C_CONTIGUOUS"]


def test_rotation_option_is_validated_and_pickled():
    with pytest.raises(ValueError):
        PyAVMediaProvider(apply_rotation="yes")
    assert pickle.loads(pickle.dumps(PyAVMediaProvider(apply_rotation=False))).apply_rotation is False
    assert pickle.loads(pickle.dumps(PyAVMediaProvider())).apply_rotation is True


# --- reading the tag, without needing a PyAV that can write one ---------------------------------

@pytest.mark.parametrize("value,expected", [(0, 0), (90, 90), (-90, 270), (-180, 180), (270, 270),
                                            (360, 0), (89.6, 90), (45, 0), (30.0, 0)])
def test_display_rotation_normalises_the_tag(value, expected):
    assert _display_rotation(SimpleNamespace(rotation=value)) == expected


@pytest.mark.parametrize("value", [None, "sideways", float("nan"), float("inf")])
def test_display_rotation_ignores_unusable_values(value):
    frame = SimpleNamespace(rotation=value, side_data={})
    assert _display_rotation(frame) == 0


class _Matrix:
    """Display-matrix side data as the PyAV releases without ``frame.rotation`` expose it."""

    def __init__(self, ints):
        self._bytes = np.asarray(ints, dtype="<i4").tobytes()

    def __bytes__(self):
        return self._bytes


@pytest.mark.parametrize("matrix,expected", [
    ([0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30], 90),      # bytes taken from a real 90 degree tag
    ([-65536, 0, 0, 0, -65536, 0, 0, 0, 1 << 30], 180),
    ([0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30], 270),
    ([65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30], 0),
])
def test_display_rotation_falls_back_to_the_display_matrix(matrix, expected):
    frame = SimpleNamespace(side_data={"DISPLAYMATRIX": _Matrix(matrix)})
    assert _display_rotation(frame) == expected


def test_display_rotation_survives_missing_or_broken_side_data():
    assert _display_rotation(SimpleNamespace()) == 0
    assert _display_rotation(SimpleNamespace(side_data={})) == 0
    assert _display_rotation(SimpleNamespace(side_data={"DISPLAYMATRIX": object()})) == 0


def test_rotate_upright_is_counter_clockwise_and_contiguous():
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    assert _rotate_upright(image, 0) is image
    for degrees in (90, 180, 270):
        out = _rotate_upright(image, degrees)
        assert out.flags["C_CONTIGUOUS"] and out.dtype == np.uint8
        assert np.array_equal(out, np.rot90(image, degrees // 90))
    assert _rotate_upright(image, 90).shape == (3, 2, 3)


def test_mixing_portrait_and_landscape_clips_fails_loudly(tmp_path):
    """Before, a sideways-stored portrait clip passed as landscape and fed sideways frames."""
    landscape, portrait = tmp_path / "land.mp4", tmp_path / "port.mp4"
    _write(landscape)
    _write(portrait, rotation=90)
    with pytest.raises(ValueError, match="frame shape"):
        VideoAdapter([str(landscape), str(portrait)])
    # keeping the stored orientation reproduces the old (silent) behaviour
    VideoAdapter([str(landscape), str(portrait)], provider=PyAVMediaProvider(apply_rotation=False))


def test_file_without_a_video_stream_still_reports_the_same_error(tmp_path):
    path = tmp_path / "audio.wav"
    import wave
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * 800)
    with pytest.raises(ValueError, match="no video stream"):
        PyAVMediaProvider().probe(str(path))


def test_probe_still_works_when_the_first_frame_cannot_be_decoded(tmp_path, monkeypatch):
    """The tag is read from a decoded frame; a file whose first frame is damaged must still
    probe (without a rotation) instead of failing, as it did before rotation was read."""
    import av
    import kuration.core.media as media

    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=5)
        stream.width, stream.height, stream.pix_fmt = 32, 16, "yuv420p"
        for i in range(6):
            frame = av.VideoFrame.from_ndarray(np.full((16, 32, 3), i * 30, np.uint8), "rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    class Damaged:
        def __init__(self, container):
            self._c = container

        def decode(self, *args, **kwargs):
            raise av.error.InvalidDataError(1, "damaged first frame")

        def __enter__(self):
            self._c.__enter__()
            return self

        def __exit__(self, *exc):
            return self._c.__exit__(*exc)

        def __getattr__(self, name):
            return getattr(self._c, name)

    class DamagedAv:
        error = av.error

        def open(self, *args, **kwargs):
            return Damaged(av.open(*args, **kwargs))

        def __getattr__(self, name):
            return getattr(av, name)

    monkeypatch.setattr(media, "_av", lambda: DamagedAv())
    meta = PyAVMediaProvider().probe(str(path))
    assert (meta.width, meta.height, meta.rotation) == (32, 16, 0)
