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
