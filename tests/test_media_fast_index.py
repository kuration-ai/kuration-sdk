"""The packet-based timestamp index must give the same frame list as decoding every frame."""
from __future__ import annotations

import numpy as np
import pytest

from kuration.core import media
from kuration.core.media import PyAVMediaProvider

av = pytest.importorskip("av")


def _write(path, *, codec, gop, frames=40, rate=25, bframes=None):
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=rate)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = gop
        if bframes is not None:
            stream.codec_context.max_b_frames = bframes
        rng = np.random.default_rng(0)
        for i in range(frames):
            pixels = np.full((48, 64, 3), (i * 6) % 250, dtype=np.uint8)
            pixels[:, :, 1] = rng.integers(0, 255, (48, 64), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _decoded_refs(provider, path):
    """Reference answer: the old behaviour, decoding every frame."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return [(i, float(f.pts * f.time_base), f.pts) for i, f in enumerate(container.decode(stream))]


@pytest.mark.parametrize("codec,gop,bframes", [("mpeg4", 12, 2), ("mpeg4", 250, 0),
                                               ("libx264", 8, 2), ("libx264", 250, 0)])
def test_fast_index_matches_decoding(tmp_path, codec, gop, bframes):
    path = tmp_path / "clip.mp4"
    try:
        _write(path, codec=codec, gop=gop, bframes=bframes)
    except Exception as exc:  # encoder missing in this PyAV build
        pytest.skip(f"{codec} encoder unavailable: {exc}")
    provider = PyAVMediaProvider()
    refs = list(provider.iter_refs(str(path), source_id="clip"))
    assert [(r.frame_index, r.timestamp, r.pts) for r in refs] == _decoded_refs(provider, path)
    # and every indexed frame can be decoded back
    frames = provider.decode_batch(refs[::7])
    assert frames.shape[0] == len(refs[::7])


def test_fast_index_is_used_for_ordinary_files(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    _write(path, codec="mpeg4", gop=12)
    seen = []
    real = media._packet_timestamps
    monkeypatch.setattr(media, "_packet_timestamps",
                        lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    refs = list(PyAVMediaProvider().iter_refs(str(path)))
    assert len(refs) == 40 and seen and seen[0] is not None


def test_untrusted_packet_times_fall_back_to_decoding(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    _write(path, codec="mpeg4", gop=12)
    monkeypatch.setattr(media, "_packet_timestamps", lambda *_a, **_k: None)
    provider = PyAVMediaProvider()
    refs = list(provider.iter_refs(str(path)))
    assert [(r.frame_index, r.timestamp, r.pts) for r in refs] == _decoded_refs(provider, path)


def _all_frames(path):
    with av.open(str(path)) as container:
        return {f.pts: f.to_ndarray(format="rgb24")
                for f in container.decode(container.streams.video[0])}


@pytest.mark.parametrize("codec,gop,bframes", [("mpeg4", 10, 2), ("libx264", 10, 2),
                                               ("mpeg4", 250, 0)])
def test_decode_batch_with_jumps_matches_full_decode(tmp_path, codec, gop, bframes):
    path = tmp_path / "clip.mp4"
    try:
        _write(path, codec=codec, gop=gop, frames=80, bframes=bframes)
    except Exception as exc:
        pytest.skip(f"{codec} encoder unavailable: {exc}")
    provider = PyAVMediaProvider()
    refs = list(provider.iter_refs(str(path)))
    expected = _all_frames(path)
    for picks in ([0, 79], [5, 41, 77], [3, 4, 5, 60], [79, 2, 40], list(range(0, 80, 9))):
        chosen = [refs[i] for i in picks]  # unsorted and repeated requests included
        got = provider.decode_batch(chosen + chosen[:1])
        for ref, frame in zip(chosen + chosen[:1], got):
            assert np.array_equal(frame, expected[ref.pts])


def test_decode_batch_without_keyframe_info_still_works(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    _write(path, codec="mpeg4", gop=10, frames=40)
    monkeypatch.setattr(media, "_keyframe_times", lambda *_a, **_k: [])
    provider = PyAVMediaProvider()
    refs = list(provider.iter_refs(str(path)))
    expected = _all_frames(path)
    got = provider.decode_batch([refs[3], refs[30]])
    assert np.array_equal(got[0], expected[refs[3].pts])
    assert np.array_equal(got[1], expected[refs[30].pts])


@pytest.mark.parametrize("mode", ["FRAME", "SLICE", "AUTO"])
def test_decode_threads_do_not_change_pixels(tmp_path, mode):
    path = tmp_path / "clip.mp4"
    _write(path, codec="libx264", gop=10, frames=60, bframes=2)
    plain = PyAVMediaProvider()
    threaded = PyAVMediaProvider(decode_threads=mode)
    refs = list(plain.iter_refs(str(path)))
    pick = [refs[i] for i in (0, 7, 33, 59)]
    assert np.array_equal(plain.decode_batch(pick), threaded.decode_batch(pick))


def test_decode_threads_validation_and_pickling():
    import pickle
    with pytest.raises(ValueError):
        PyAVMediaProvider(decode_threads="many")
    clone = pickle.loads(pickle.dumps(PyAVMediaProvider(decode_threads="FRAME")))
    assert clone.decode_threads == "FRAME"
    assert pickle.loads(pickle.dumps(PyAVMediaProvider())).decode_threads is None
