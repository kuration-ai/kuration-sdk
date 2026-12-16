"""video_quality_report: file facts, averaged measures, and flagged time intervals."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kuration import FrameRef, VideoMetadata, video_quality_report

H, W = 48, 64
FPS = 10.0


def textured(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (H, W, 3), dtype=np.uint8)


class Footage:
    """Frames at given timestamps; `bad` maps a frame index to the ValueError it raises."""

    capabilities = {"streaming": True}

    def __init__(self, frames, timestamps=None, fps=FPS, width=W, height=H, raises=()):
        self.frames = frames
        self.timestamps = timestamps if timestamps is not None else [i / fps for i in range(len(frames))]
        self.fps, self.width, self.height, self.raises = fps, width, height, set(raises)

    def probe(self, uri):
        return VideoMetadata(uri, self.width, self.height, len(self.frames),
                             self.timestamps[-1] if self.timestamps else 0.0, self.fps)

    def iter_refs(self, uri, *, source_id=None):
        for i, t in enumerate(self.timestamps):
            yield FrameRef(uri, source_id or uri, i, t)

    def decode_batch(self, refs):
        refs = list(refs)
        if any(r.frame_index in self.raises for r in refs):
            raise ValueError("could not decode frame(s)")
        return np.stack([self.frames[r.frame_index] for r in refs])


def sharp_frames(n, noisy=True):
    return [textured(i) if noisy else textured(0) for i in range(n)]


def test_a_good_clip_has_no_issues_and_reports_the_facts():
    report = video_quality_report("clip", provider=Footage(sharp_frames(60)), window=10)
    assert report["frames"] == 60 and report["duration_sec"] == pytest.approx(6.0)
    assert report["resolution"]["width"] == W and report["resolution"]["below_min_short_side"]
    assert report["frame_rate"]["nominal_fps"] == FPS
    assert report["frame_rate"]["measured_fps"] == pytest.approx(10.0)
    assert report["frame_rate"]["gaps"] == 0 and report["frame_rate"]["repeated_timestamps"] == 0
    assert all(not v for v in report["issue_segments"].values() if v != [])
    assert report["issue_segments"]["underexposed"] == []
    assert report["sampled"]["coverage"] == 1.0
    json.dumps(report)                       # fully serializable


def test_a_black_stretch_is_flagged_underexposed_with_its_time_interval():
    frames = sharp_frames(30) + [np.zeros((H, W, 3), np.uint8)] * 30
    report = video_quality_report("clip", provider=Footage(frames), window=10)
    (segment,) = report["issue_segments"]["underexposed"]
    assert segment["start"] == pytest.approx(3.0) and segment["end"] == pytest.approx(6.0)
    assert report["issue_fraction"]["underexposed"] == pytest.approx(0.5)
    assert report["issue_segments"]["blur"] != []      # flat black has no edges either


def test_a_blown_out_stretch_is_flagged_overexposed():
    frames = sharp_frames(20) + [np.full((H, W, 3), 255, np.uint8)] * 20
    report = video_quality_report("clip", provider=Footage(frames), window=10)
    assert [round(s["start"], 1) for s in report["issue_segments"]["overexposed"]] == [2.0]


def test_a_frozen_stretch_is_flagged_and_blur_is_not():
    held = textured(7)
    frames = sharp_frames(20) + [held] * 20
    report = video_quality_report("clip", provider=Footage(frames), window=10)
    assert [round(s["start"], 1) for s in report["issue_segments"]["frozen"]] == [2.0]
    assert report["issue_segments"]["blur"] == []


def test_blurred_frames_are_flagged_blur():
    ramp = np.tile(np.linspace(0, 255, W, dtype=np.uint8)[None, :, None], (H, 1, 3))
    frames = sharp_frames(20) + [ramp] * 20
    report = video_quality_report("clip", provider=Footage(frames), window=10, blur_below=20)
    assert [round(s["start"], 1) for s in report["issue_segments"]["blur"]] == [2.0]


def test_blocky_frames_are_flagged_as_artifacts():
    rng = np.random.default_rng(3)
    blocks = np.kron(rng.integers(0, 255, (H // 8, W // 8, 3), dtype=np.uint8),
                     np.ones((8, 8, 1), dtype=np.uint8))
    frames = sharp_frames(20) + [blocks] * 20
    report = video_quality_report("clip", provider=Footage(frames), window=10)
    assert [round(s["start"], 1) for s in report["issue_segments"]["artifacts"]] == [2.0]


def test_dropped_frames_show_up_as_gaps_with_their_interval():
    times = [i / FPS for i in range(30)] + [3.0 + 1.0 + i / FPS for i in range(30)]
    report = video_quality_report("clip", provider=Footage(sharp_frames(60), timestamps=times))
    rate = report["frame_rate"]
    assert rate["gaps"] == 1 and rate["longest_gap_sec"] == pytest.approx(1.1)
    assert rate["gap_intervals"][0]["start"] == pytest.approx(2.9)
    assert rate["measured_fps"] < rate["nominal_fps"]


def test_repeated_timestamps_are_counted():
    times = [i / FPS for i in range(20)]
    times[10] = times[9]
    report = video_quality_report("clip", provider=Footage(sharp_frames(20), timestamps=times))
    assert report["frame_rate"]["repeated_timestamps"] == 1


def test_max_windows_bounds_the_work_and_reports_coverage():
    provider = Footage(sharp_frames(200))
    report = video_quality_report("clip", provider=provider, window=5, max_windows=4)
    assert report["sampled"]["windows"] == 4 and report["sampled"]["frames"] == 20
    assert report["sampled"]["coverage"] == pytest.approx(0.1)


def test_a_clip_shorter_than_the_window_is_one_window():
    report = video_quality_report("clip", provider=Footage(sharp_frames(4)), window=10)
    assert report["sampled"]["windows"] == 1 and report["sampled"]["window_frames"] == 4


def test_a_one_frame_clip_works():
    report = video_quality_report("clip", provider=Footage(sharp_frames(1), timestamps=[0.0]))
    assert report["frames"] == 1 and report["frame_rate"]["measured_fps"] is None


def test_undecodable_windows_are_listed_and_skipped_not_fatal():
    provider = Footage(sharp_frames(40), raises={15})
    report = video_quality_report("clip", provider=provider, window=10)
    assert report["sampled"]["skipped_windows"] == len(report["errors"]) >= 1
    assert report["sampled"]["windows"] >= 1 and report["measures"]


def test_every_window_failing_gives_an_empty_report_not_a_crash():
    provider = Footage(sharp_frames(20), raises=set(range(20)))
    report = video_quality_report("clip", provider=provider, window=10)
    assert report["measures"] == {} and report["issue_fraction"]["blur"] is None


def test_a_video_without_frames_is_an_error():
    with pytest.raises(ValueError, match="no frames"):
        video_quality_report("clip", provider=Footage([], timestamps=[]))


@pytest.mark.parametrize("kwargs", [{"window": 0}, {"window": 2.5}, {"max_windows": -1},
                                    {"min_short_side": True}, {"gap_factor": 0},
                                    {"blur_below": float("nan")}, {"artifacts_above": "x"}])
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError, match="video_quality_report"):
        video_quality_report("clip", provider=Footage(sharp_frames(5)), **kwargs)


def test_a_real_file_reports_resolution_rate_and_a_black_stretch(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264" if "libx264" in av.codecs_available else "mpeg4",
                                      rate=10)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        images = sharp_frames(30) + [np.zeros((H, W, 3), np.uint8)] * 30
        for image in images:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    report = video_quality_report(str(path), window=10)
    assert (report["resolution"]["width"], report["resolution"]["height"]) == (W, H)
    assert report["frame_rate"]["measured_fps"] == pytest.approx(10.0, rel=0.05)
    (segment,) = report["issue_segments"]["underexposed"]
    assert segment["start"] == pytest.approx(3.0, abs=0.35)


def test_summary_labels_and_clean_fraction():
    good = video_quality_report("clip", provider=Footage(sharp_frames(40)), window=10)
    assert {k: good["summary"][k] for k in ("resolution", "frame_rate", "clean_fraction")} == {
        "resolution": "low", "frame_rate": "ok", "clean_fraction": 1.0}
    dark = sharp_frames(20) + [np.zeros((H, W, 3), np.uint8)] * 20
    assert video_quality_report("clip", provider=Footage(dark), window=10)["summary"][
        "clean_fraction"] == pytest.approx(0.5)
    times = [i / FPS for i in range(20)] + [3.0 + i / FPS for i in range(20)]
    gappy = video_quality_report("clip", provider=Footage(sharp_frames(40), timestamps=times))
    assert gappy["summary"]["frame_rate"] == "gaps"
    jittered = [i / FPS + (0.02 if i % 2 else 0.0) for i in range(20)]     # steps 0.12 / 0.08
    uneven = video_quality_report("clip", provider=Footage(sharp_frames(20), timestamps=jittered))
    assert uneven["frame_rate"]["gaps"] == 0 and uneven["summary"]["frame_rate"] == "uneven"
    assert video_quality_report("clip", provider=Footage(sharp_frames(1), timestamps=[0.0]))[
        "summary"]["frame_rate"] == "unknown"


def test_resolution_labels():
    big = Footage(sharp_frames(10), width=1920, height=1080)
    mid = Footage(sharp_frames(10), width=854, height=480)
    assert video_quality_report("c", provider=big)["summary"]["resolution"] == "high"
    assert video_quality_report("c", provider=mid)["summary"]["resolution"] == "standard"
    assert video_quality_report("c", provider=mid, min_short_side=720)["summary"][
        "resolution"] == "low"
    assert video_quality_report("c", provider=Footage(sharp_frames(10), width=360, height=640))[
        "summary"]["resolution"] == "low"


def test_default_limits_are_the_documented_ones():
    # The defaults were chosen from damage-ladder runs on public clips (see video_quality.py).
    report = video_quality_report("clip", provider=Footage(sharp_frames(20)))
    settings = report["settings"]
    assert settings["artifacts_above"] == 1.25
    assert settings["blur_below"] == 20.0


def test_verdict_and_inference():
    good = video_quality_report("clip", provider=Footage(sharp_frames(40)), min_short_side=10)
    assert good["summary"]["verdict"] == "good"
    assert "no problems found" in good["summary"]["inference"]
    dark = sharp_frames(20) + [np.zeros((H, W, 3), np.uint8)] * 20
    mixed = video_quality_report("clip", provider=Footage(dark), window=10, min_short_side=10)
    assert mixed["summary"]["verdict"] == "usable"
    assert "underexposed in 50% of sampled windows (from 2.0 s)" in mixed["summary"]["inference"]
    mostly = [np.zeros((H, W, 3), np.uint8)] * 30 + sharp_frames(10)
    poor = video_quality_report("clip", provider=Footage(mostly), window=10, min_short_side=10)
    assert poor["summary"]["verdict"] == "poor"
    assert "Not suitable as is" in poor["summary"]["inference"]
    low = video_quality_report("clip", provider=Footage(sharp_frames(40)))
    assert low["summary"]["verdict"] == "usable" and "below 480" in low["summary"]["inference"]
