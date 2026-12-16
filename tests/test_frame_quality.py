"""aintropy/frame-quality: generic image measures with known answers, and the pipeline wiring."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kuration import FrameRef, VideoMetadata, default_registry, input
from kuration.core.frame_quality import (COMPONENT_NAME, OUTPUT_KEYS, FrameQuality,
                                         _laplacian_variance)

H, W = 24, 32


class Ctx:
    """The little the transform reads from its context: the declared colour space."""

    def __init__(self, color_space="RGB"):
        media = {"frame": SimpleNamespace(color_space=color_space)}
        self._schema = SimpleNamespace(media=media)

    def __getitem__(self, key):
        assert key == "schema"
        return self._schema


def measure(frames, color_space="RGB", **params):
    """Run the transform on one window of frames and return {name: float}."""
    batch = {"media:frame": np.asarray(frames, dtype=np.uint8)[None]}
    out = FrameQuality(**params).transform_batch(batch, Ctx(color_space))
    assert tuple(out) == OUTPUT_KEYS
    return {key: float(value[0]) for key, value in out.items()}


def flat(value, n=3):
    return np.full((n, H, W, 3), value, dtype=np.uint8)


def checkerboard():
    tile = (np.indices((H, W)).sum(axis=0) % 2) * 255
    return np.repeat(tile[..., None], 3, axis=2).astype(np.uint8)


def box_blur(image, passes=3):
    out = image.astype(np.float32)
    for _ in range(passes):
        padded = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        out = sum(padded[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)) / 9
    return out.astype(np.uint8)


def test_flat_gray_footage_has_no_edges_and_is_frozen():
    m = measure(flat(128))
    assert m["frame_sharpness_mean"] == 0 and m["frame_sharpness_min"] == 0
    assert m["frame_brightness_mean"] == pytest.approx(128, abs=0.01)
    assert m["frame_contrast_mean"] == pytest.approx(0, abs=1e-3)
    assert m["frame_dark_fraction"] == 0
    assert m["frame_clipped_high_fraction"] == 0 and m["frame_clipped_low_fraction"] == 0
    assert m["frame_frozen_fraction"] == 1.0


def test_black_frames_are_dark_and_crushed():
    m = measure(flat(0))
    assert m["frame_dark_fraction"] == 1.0
    assert m["frame_clipped_low_fraction"] == 1.0 and m["frame_clipped_high_fraction"] == 0.0
    assert m["frame_brightness_mean"] == 0


def test_white_frames_are_blown_out():
    m = measure(flat(255))
    assert m["frame_clipped_high_fraction"] == 1.0 and m["frame_clipped_low_fraction"] == 0.0
    assert m["frame_dark_fraction"] == 0 and m["frame_brightness_mean"] == pytest.approx(255, abs=0.01)


def test_blur_lowers_sharpness():
    sharp = np.stack([checkerboard()] * 2)
    blurred = np.stack([box_blur(checkerboard())] * 2)
    assert measure(blurred)["frame_sharpness_mean"] < 0.1 * measure(sharp)["frame_sharpness_mean"]


def test_sharpness_min_is_the_worst_frame_and_mean_is_the_average():
    frames = np.stack([checkerboard(), flat(128, 1)[0]])
    m = measure(frames)
    assert m["frame_sharpness_min"] == 0
    assert m["frame_sharpness_mean"] == pytest.approx(
        _laplacian_variance(checkerboard().astype(np.float32) @ np.array([.299, .587, .114],
                                                                         dtype=np.float32)) / 2)


def test_frozen_fraction_counts_repeated_neighbours():
    a, b = flat(60, 1)[0], flat(200, 1)[0]
    m = measure(np.stack([a, a, b, b]))
    assert m["frame_frozen_fraction"] == pytest.approx(2 / 3)       # (a,a) (a,b) (b,b)
    noise = np.random.default_rng(0).integers(0, 255, (4, H, W, 3), dtype=np.uint8)
    assert measure(noise)["frame_frozen_fraction"] == 0.0


def test_a_single_frame_has_no_pairs():
    assert measure(flat(90, 1))["frame_frozen_fraction"] == 0.0


def test_colour_space_decides_which_channel_is_red():
    red_first = np.zeros((2, H, W, 3), dtype=np.uint8)
    red_first[..., 0] = 255
    assert measure(red_first, "RGB")["frame_brightness_mean"] == pytest.approx(0.299 * 255, abs=0.1)
    assert measure(red_first, "BGR")["frame_brightness_mean"] == pytest.approx(0.114 * 255, abs=0.1)


def test_thresholds_move_the_verdicts():
    gray = flat(30)
    assert measure(gray)["frame_dark_fraction"] == 0
    assert measure(gray, dark_threshold=40)["frame_dark_fraction"] == 1.0
    nearly = np.stack([flat(100, 1)[0], flat(101, 1)[0]])
    assert measure(nearly)["frame_frozen_fraction"] == 0.0
    assert measure(nearly, frozen_threshold=1.5)["frame_frozen_fraction"] == 1.0
    assert measure(flat(240), high_clip=235)["frame_clipped_high_fraction"] == 1.0


def test_tiny_images_do_not_crash():
    tiny = np.full((1, 2, 2, 3), 7, dtype=np.uint8)
    m = measure(tiny)
    assert m["frame_sharpness_mean"] == 0 and m["frame_brightness_mean"] == pytest.approx(7, abs=0.01)


def test_batches_are_scored_window_by_window():
    batch = {"media:frame": np.stack([flat(0), flat(255)])}
    out = FrameQuality().transform_batch(batch, Ctx())
    assert out["frame_brightness_mean"].tolist() == pytest.approx([0, 255], abs=0.01)
    assert out["frame_dark_fraction"].tolist() == [1.0, 0.0]


@pytest.mark.parametrize("bad", [
    np.zeros((1, 2, H, W), dtype=np.uint8),             # no channel axis
    np.zeros((1, 2, H, W, 4), dtype=np.uint8),          # four channels
])
def test_frames_must_be_three_channel_images(bad):
    with pytest.raises(ValueError, match="HxWx3"):
        FrameQuality().transform_batch({"media:frame": bad}, Ctx())


def test_a_window_without_frames_is_an_error_not_a_silent_zero():
    with pytest.raises(ValueError, match="no frames"):
        FrameQuality().transform_batch({"media:frame": np.zeros((1, 0, H, W, 3), np.uint8)}, Ctx())


@pytest.mark.parametrize("params", [
    {"dark_threshold": -1}, {"dark_threshold": 256}, {"frozen_threshold": "high"},
    {"high_clip": True}, {"low_clip": float("nan")}, {"low_clip": 200, "high_clip": 100},
])
def test_bad_parameters_are_rejected(params):
    with pytest.raises(ValueError):
        FrameQuality(**params)


# --- through a real pipeline ------------------------------------------------------------------

class Footage:
    """A provider whose first window is a sharp, lit scene and whose second is black."""

    capabilities = {"streaming": True, "variable_frame_rate": True}

    def __init__(self):
        self.frames = [checkerboard()] * 3 + [np.zeros((H, W, 3), np.uint8)] * 3

    def probe(self, uri):
        return VideoMetadata(uri, W, H, len(self.frames), 0.5, 10.0)

    def iter_refs(self, uri, *, source_id=None):
        for i in range(len(self.frames)):
            yield FrameRef(uri, source_id or uri, i, i / 10)

    def decode_batch(self, refs):
        return np.stack([self.frames[r.frame_index] for r in refs])


def test_pipeline_method_filters_out_the_black_windows():
    pipeline = (input(["clip.mp4"], provider=Footage()).window(3, stride=3)
                .frame_quality()
                .filter("frame_dark_fraction", "<", 0.5)
                .curate("top-k", n=2, weights={"frame_sharpness_mean": 1}))
    selected = pipeline.collect().selected
    assert len(selected) == 1
    assert selected[0].features["frame_dark_fraction"] == 0.0
    assert selected[0].features["frame_sharpness_mean"] > 1000


def test_every_output_is_a_feature_of_each_window():
    result = (input(["clip.mp4"], provider=Footage()).window(3, stride=3).frame_quality()
              .curate("top-k", n=2, weights={"frame_brightness_mean": 1}).collect())
    for segment in result.selected:
        assert set(OUTPUT_KEYS) <= set(segment.features)


def test_parameters_pass_through_the_operator():
    result = (input(["clip.mp4"], provider=Footage()).window(3, stride=3)
              .frame_quality(dark_threshold=0.0)
              .curate("top-k", n=2, weights={"frame_dark_fraction": 1}).collect())
    assert all(s.features["frame_dark_fraction"] == 0.0 for s in result.selected)


def test_operator_is_registered_with_a_documented_contract():
    assert COMPONENT_NAME in default_registry.names("transform")
    assert COMPONENT_NAME in default_registry.names("operator")
    base = input(["clip.mp4"], provider=Footage()).window(3)
    with pytest.raises(ValueError, match="dark_threshold"):
        base.frame_quality(dark_threshold=-5)
    with pytest.raises(ValueError, match="unknown_knob"):
        base.frame_quality(unknown_knob=1)


def test_real_video_roundtrip_ranks_sharp_above_blurred(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mp4"
    rng = np.random.default_rng(3)
    sharp = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
    blurred = np.full((48, 64, 3), 128, dtype=np.uint8)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264" if "libx264" in av.codecs_available else "mpeg4",
                                      rate=5)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for image in [sharp] * 4 + [blurred] * 4:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    result = (input([str(path)]).window(4, stride=4).frame_quality()
              .curate("top-k", n=2, weights={"frame_sharpness_mean": 1}).collect())
    ranked = sorted(result.selected, key=lambda s: -s.features["frame_sharpness_mean"])
    assert len(ranked) == 2
    assert ranked[0].features["frame_sharpness_mean"] > 20 * ranked[1].features["frame_sharpness_mean"]
    assert ranked[1].features["frame_frozen_fraction"] > 0.9


def test_blockiness_reads_one_for_flat_and_noise_and_high_for_a_block_grid():
    from kuration.core.frame_quality import _blockiness
    rng = np.random.default_rng(2)
    noise = rng.integers(0, 255, (48, 64), dtype=np.uint8).astype(np.float32)
    grid = np.kron(rng.integers(0, 255, (6, 8), dtype=np.uint8), np.ones((8, 8), np.uint8))
    assert _blockiness(np.full((48, 64), 90, np.float32)) == 1.0
    assert _blockiness(noise) == pytest.approx(1.0, abs=0.1)
    assert _blockiness(grid.astype(np.float32)) > 5
    assert _blockiness(np.zeros((10, 10), np.float32)) == 1.0          # too small for a grid
    assert measure(np.stack([grid[..., None].repeat(3, 2)] * 2))["frame_blockiness_mean"] > 5
