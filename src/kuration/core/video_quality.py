"""A quality report for one video file: resolution, frame rate, and where the picture is poor.

``video_quality_report(path)`` answers three questions about a file without a pipeline:

1. What is it? Size, nominal and measured frame rate, and gaps in the timestamps.
2. How good is the picture overall? The ``aintropy/frame-quality`` measures, averaged over
   windows of frames spread across the file.
3. Where is it poor? Time intervals flagged for ``blur``, ``underexposed``, ``overexposed``,
   ``artifacts`` (block-grid compression) and ``frozen``, in seconds from the start.

``summary`` condenses this: ``resolution`` (``low`` below ``min_short_side``, ``high`` from 1080
up, else ``standard``), ``frame_rate`` (``gaps``, ``uneven``, ``ok`` or ``unknown``),
``clean_fraction`` (the share of sampled windows with no flag), and the final answer, ``verdict``
(``good``, ``usable`` or ``poor``) with ``inference``, one sentence saying why and what to do.

It reads frames through a :class:`MediaProvider` (PyAV by default), so it needs the ``[video]``
extra. At most ``max_windows`` windows of ``window`` frames are decoded, so a long file costs a
bounded amount; ``sampled`` in the result says how much of the file that covered. The limits
are uncalibrated starting points, and the sharpness limit depends on resolution: look at the
numbers for your own footage before relying on the flags.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from .frame_quality import OUTPUT_KEYS, FrameQuality
from .media import PyAVMediaProvider

# Why these five issues: each is a way a recording is poor that a human reviewer would reject on
# sight, and each maps to one frame-quality measure, so the report can say *where* in the file
# the problem is (a clip that is dark only in its last 20 seconds can be trimmed, not dropped).
ISSUES = ("blur", "underexposed", "overexposed", "artifacts", "frozen")
# Default limits, and where they come from. Checked on six public clips (animation, game footage
# and four standard camera test sequences) with damage added on purpose: untouched footage read
# 0.93 to 1.08 for blockiness, and x264 at CRF 38 or worse read 1.05 to 2.4. 1.25 sits clear of
# every untouched clip. Small, very detailed footage (352x288 with fine texture) reads lower for
# the same damage, so it may need a lower limit: check the distribution on your own data.
HIGH_RESOLUTION_SHORT_SIDE = 1080     # short side from which a video is labelled "high"
UNEVEN_INTERVAL_CV = 0.1              # spread of the time between frames above which it is "uneven"


def _positive(name: str, value: Any, *, integer: bool = False) -> float:
    ok = isinstance(value, int) if integer else isinstance(value, (int, float))
    if isinstance(value, bool) or not ok or not np.isfinite(value) or value <= 0:
        kind = "a positive integer" if integer else "a positive number"
        raise ValueError(f"video_quality_report {name} must be {kind}, got {value!r}")
    return value


class _RGBContext:
    """The little a frame-quality batch needs from its context: frames are RGB."""

    def __getitem__(self, key):
        return SimpleNamespace(media={"frame": SimpleNamespace(color_space="RGB")})


def _frame_rate(timestamps: np.ndarray, nominal: float | None, gap_factor: float) -> dict:
    # Why check timestamps and not only the nominal rate: a file can say 30 fps while a recorder
    # dropped frames or a network stalled. Training that assumes a fixed time step (action,
    # motion, video-language) then sees jumps. Gaps, repeated timestamps and the spread of the
    # step size expose this without decoding a single frame.
    out: dict[str, Any] = {"nominal_fps": nominal, "measured_fps": None, "median_interval_sec": None,
                           "interval_cv": None, "gaps": 0, "longest_gap_sec": 0.0,
                           "repeated_timestamps": 0, "gap_intervals": []}
    if len(timestamps) < 2:
        return out
    steps = np.diff(timestamps)
    positive = steps[steps > 0]
    out["repeated_timestamps"] = int((steps <= 0).sum())
    if len(positive) == 0:
        return out
    median = float(np.median(positive))
    span = float(timestamps[-1] - timestamps[0])
    out["measured_fps"] = float((len(timestamps) - 1) / span) if span > 0 else None
    out["median_interval_sec"] = median
    out["interval_cv"] = float(positive.std() / positive.mean())
    gap = np.nonzero(steps > gap_factor * median)[0]
    out["gaps"] = int(len(gap))
    out["longest_gap_sec"] = float(steps[gap].max()) if len(gap) else 0.0
    out["gap_intervals"] = [{"start": float(timestamps[i]), "end": float(timestamps[i + 1])}
                            for i in gap]
    return out


def _merge(intervals: list[tuple[float, float]], tolerance: float) -> list[dict]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + tolerance:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start": float(a), "end": float(b)} for a, b in merged]


def _verdict(summary: dict[str, Any]) -> str:
    """good: nearly every window clean; poor: half or more flagged; usable: in between."""
    clean = summary["clean_fraction"]
    if clean is None:
        return "unknown"
    if clean < 0.5:
        return "poor"
    if clean >= 0.9 and summary["frame_rate"] == "ok" and summary["resolution"] != "low":
        return "good"
    return "usable"


def _inference(report: dict[str, Any], verdict: str) -> str:
    """One plain sentence: what is wrong, where, and what to do about it."""
    if verdict == "unknown":
        return "No window could be measured, so no verdict."
    parts = []
    for name in ISSUES:
        share = report["issue_fraction"][name]
        if share > 0:
            first = report["issue_segments"][name][0]
            parts.append(f"{name} in {share:.0%} of sampled windows "
                         f"(from {first['start']:.1f} s)")
    rate = report["frame_rate"]
    if report["summary"]["frame_rate"] == "gaps":
        parts.append(f"{rate['gaps']} timestamp gap(s), longest {rate['longest_gap_sec']:.2f} s")
    elif report["summary"]["frame_rate"] == "uneven":
        parts.append("uneven frame timing")
    if report["summary"]["resolution"] == "low":
        res = report["resolution"]
        parts.append(f"short side {res['short_side']} px is below {res['min_short_side']}")
    advice = {"good": "Fine to use as is.",
              "usable": "Usable after trimming or filtering the flagged stretches.",
              "poor": "Not suitable as is: trim the flagged stretches or leave the file out."}[verdict]
    seen = f"Looked at {report['sampled']['coverage']:.0%} of the file."
    found = "; ".join(parts) if parts else "no problems found"
    return f"{verdict.capitalize()}: {found}. {advice} {seen}"


def video_quality_report(source: str, *, provider=None, window: int = 10, max_windows: int = 60,
                         min_short_side: int = 480, blur_below: float = 20.0,
                         underexposed_below: float = 40.0, overexposed_above: float = 0.2,
                         artifacts_above: float = 1.25, frozen_above: float = 0.9,
                         gap_factor: float = 1.5) -> dict:
    """Return a JSON-serializable quality report for one video.

    ``window`` frames are decoded together (consecutive, so frozen frames can be seen) at up to
    ``max_windows`` evenly spread places. A window is flagged ``blur`` when its mean sharpness is
    below ``blur_below``, ``underexposed`` when its mean brightness is below
    ``underexposed_below`` (0 to 255), ``overexposed`` when more than ``overexposed_above`` of
    its pixels are blown out, ``artifacts`` when its blockiness is above ``artifacts_above``, and
    ``frozen`` when more than ``frozen_above`` of its frame pairs show no change. Neighbouring
    flagged windows are merged into one interval. A timestamp step longer than ``gap_factor``
    times the median step counts as a gap (a dropped or late frame). Windows that cannot be
    decoded are listed under ``errors`` and skipped.
    """
    window = int(_positive("window", window, integer=True))
    max_windows = int(_positive("max_windows", max_windows, integer=True))
    min_short_side = int(_positive("min_short_side", min_short_side, integer=True))
    gap_factor = float(_positive("gap_factor", gap_factor))
    limits = {"blur_below": blur_below, "underexposed_below": underexposed_below,
              "overexposed_above": overexposed_above, "artifacts_above": artifacts_above,
              "frozen_above": frozen_above}
    for name, value in limits.items():
        _positive(name, value)

    provider = provider if provider is not None else PyAVMediaProvider()
    meta = provider.probe(source)
    refs = list(provider.iter_refs(source))
    if not refs:
        raise ValueError(f"video {source!r} has no frames")
    timestamps = np.array([float(r.timestamp) for r in refs])
    count = len(refs)
    steps = np.diff(timestamps)
    typical = float(np.median(steps[steps > 0])) if (steps > 0).any() else 0.0

    # Why resolution: small footage cannot show fine detail whatever the pixel measures say, and
    # sharpness is not comparable across sizes. The short side is used so portrait and landscape
    # compare fairly.
    short_side = min(meta.width, meta.height)
    report: dict[str, Any] = {
        "source": source,
        "frames": count,
        "duration_sec": float(timestamps[-1] - timestamps[0] + typical),
        "resolution": {"width": meta.width, "height": meta.height,
                       "rotation": getattr(meta, "rotation", 0), "short_side": short_side,
                       "megapixels": round(meta.width * meta.height / 1e6, 3),
                       "below_min_short_side": bool(short_side < min_short_side),
                       "min_short_side": min_short_side},
        "frame_rate": _frame_rate(timestamps, meta.average_rate, gap_factor),
    }

    # Why sample windows instead of decoding everything: quality problems tend to last seconds,
    # so evenly spread windows find them at a fraction of the cost, and `sampled` tells the user
    # exactly how much of the file was looked at. Frames inside a window are consecutive so the
    # frozen-frame measure can compare neighbours.
    size = min(window, count)
    total = min(max_windows, max(count // size, 1))
    starts = sorted({int(round(x)) for x in np.linspace(0, count - size, total)})
    transform = FrameQuality()
    rows: list[dict[str, float]] = []
    spans: list[tuple[float, float]] = []
    errors: list[dict[str, Any]] = []
    for start in starts:
        chosen = refs[start:start + size]
        try:
            frames = provider.decode_batch(chosen)
        except ValueError as exc:
            errors.append({"first_frame": start, "error": str(exc)[:200]})
            continue
        out = transform.transform_batch({"media:frame": frames[None]}, _RGBContext())
        rows.append({key: float(out[key][0]) for key in OUTPUT_KEYS})
        end = float(chosen[-1].timestamp) + typical
        spans.append((float(chosen[0].timestamp), end))

    flagged: dict[str, list[tuple[float, float]]] = {name: [] for name in ISSUES}
    counts = dict.fromkeys(ISSUES, 0)
    clean = 0
    for row, span in zip(rows, spans, strict=True):
        tests = {
            "blur": row["frame_sharpness_mean"] < blur_below,
            "underexposed": row["frame_brightness_mean"] < underexposed_below,
            "overexposed": row["frame_clipped_high_fraction"] > overexposed_above,
            "artifacts": row["frame_blockiness_mean"] > artifacts_above,
            "frozen": row["frame_frozen_fraction"] > frozen_above,
        }
        for name, hit in tests.items():
            if hit:
                flagged[name].append(span)
                counts[name] += 1
        clean += not any(tests.values())

    measured = len(rows)
    report["sampled"] = {"windows": measured, "window_frames": size,
                         "frames": measured * size, "coverage": round(measured * size / count, 4),
                         "skipped_windows": len(errors)}
    report["measures"] = ({key: float(np.mean([r[key] for r in rows])) for key in OUTPUT_KEYS}
                          if rows else {})
    report["issue_fraction"] = {name: (counts[name] / measured if measured else None)
                                for name in ISSUES}
    tolerance = max(typical, 1e-9) * 0.5
    report["issue_segments"] = {name: _merge(flagged[name], tolerance) for name in ISSUES}
    rate = report["frame_rate"]
    report["summary"] = {
        "resolution": ("low" if short_side < min_short_side
                       else "high" if short_side >= HIGH_RESOLUTION_SHORT_SIDE else "standard"),
        "frame_rate": ("unknown" if rate["measured_fps"] is None
                       else "gaps" if rate["gaps"]
                       else "uneven" if rate["repeated_timestamps"]
                       or (rate["interval_cv"] or 0) > UNEVEN_INTERVAL_CV else "ok"),
        "clean_fraction": clean / measured if measured else None,
    }
    report["summary"]["verdict"] = _verdict(report["summary"])
    report["summary"]["inference"] = _inference(report, report["summary"]["verdict"])
    report["errors"] = errors
    report["settings"] = {"window": window, "max_windows": max_windows,
                          "gap_factor": gap_factor, **limits}
    return report


__all__ = ["ISSUES", "video_quality_report"]
