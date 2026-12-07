"""Video -> frames: decode once, score every frame, let the SDK choose which to keep.

The SDK can read video itself, but it re-decodes footage for every window. Here each video is
decoded a single time into per-frame numbers, and those numbers go through an ordinary SDK
pipeline. Changing a rule then takes milliseconds instead of another decode.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
import math

import av
import numpy as np
from PIL import Image, ImageDraw

import kuration

SUFFIXES = (".mp4", ".m4v", ".mov")
CELL = 5                  # movement is stored for squares of this many scoring pixels
SCORE_SIZE = 64 * CELL    # longest side, in pixels, of the grey copy used for scoring
CHANGE_STEPS = 4          # stored movement is in quarters of a brightness level
FLICKER_SECONDS = 0.15    # cameras repeat frames; a pause this short is not a stop
MAX_REGIONS, MAX_POINTS = 10, 50
KEEP_PER = ("interval", "event")
PREFER = ("time", "motion", "sharpness")


@dataclass(frozen=True)
class Rules:
    """What a frame must satisfy, and how many to keep. Regions use 0-1 picture coordinates."""
    require_motion: bool = True
    regions: tuple = ()               # polygons; none means the whole picture
    pixel_change: float = 10.0        # brightness levels, of 255
    min_area: float = 1.0             # percent of the region
    min_duration: float = 0.2         # seconds
    min_brightness: float = 10.0
    min_sharpness: float = 30.0
    keep_per: str = "event"
    interval: float = 1.0             # seconds, when keeping one frame per interval
    merge_gap: float = 1.0            # seconds without movement that end an event
    max_frames: int = 200
    prefer: str = "time"

    @classmethod
    def from_request(cls, raw: dict) -> "Rules":
        def number(name, low, high):
            value = raw.get(name, getattr(cls, name))
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not low <= value <= high):
                label = name.replace("_", " ")
                raise ValueError(f"{label} must be a number from {low:g} to {high:g}")
            return float(value)

        def choice(name, allowed):
            value = raw.get(name, getattr(cls, name))
            if value not in allowed:
                raise ValueError(f"{name.replace('_', ' ')} must be one of {', '.join(allowed)}")
            return value

        require_motion = raw.get("require_motion", True)
        if not isinstance(require_motion, bool):
            raise ValueError("require motion must be true or false")
        keep_per = choice("keep_per", KEEP_PER)
        if keep_per == "event" and not require_motion:
            raise ValueError("Keeping one frame per motion event needs the motion rule turned on.")
        return cls(require_motion=require_motion, regions=_regions(raw.get("regions", [])),
                   pixel_change=number("pixel_change", 1, 60),
                   min_area=number("min_area", 0.1, 100),
                   min_duration=number("min_duration", 0, 60),
                   min_brightness=number("min_brightness", 0, 255),
                   min_sharpness=number("min_sharpness", 0, 1e6),
                   keep_per=keep_per, interval=number("interval", 0.01, 3600),
                   merge_gap=number("merge_gap", 0, 600),
                   max_frames=int(number("max_frames", 1, 1000)),
                   prefer=choice("prefer", PREFER))


def _regions(raw) -> tuple:
    def coordinate(value) -> bool:
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and 0 <= value <= 1)

    if not isinstance(raw, list) or len(raw) > MAX_REGIONS:
        raise ValueError(f"Draw up to {MAX_REGIONS} regions.")
    for points in raw:
        if (not isinstance(points, list) or not 3 <= len(points) <= MAX_POINTS
                or not all(isinstance(point, list) and len(point) == 2
                           and all(map(coordinate, point)) for point in points)):
            raise ValueError(f"Each region needs 3 to {MAX_POINTS} points inside the picture.")
    return tuple(tuple((float(x), float(y)) for x, y in points) for points in raw)


@dataclass(frozen=True)
class Scan:
    """Everything the rules need to know about a video, one array entry per frame."""
    size: tuple[int, int]    # upright width and height
    pts: np.ndarray
    is_key: np.ndarray
    time: np.ndarray         # seconds from the first frame
    brightness: np.ndarray   # 0-255 average
    sharpness: np.ndarray    # variance of the Laplacian: low means blurry
    change: np.ndarray       # frames x rows x columns: change since the previous frame

    @property
    def fps(self) -> float:
        span = float(np.ptp(self.time))
        return (len(self.time) - 1) / span if span > 0 else 1.0


def _open(path):
    # Naming the format stops FFmpeg from treating an uploaded file as a playlist, which could
    # otherwise point it at other files or network addresses.
    try:
        container = av.open(str(path), format="mp4")
    except av.error.FFmpegError as error:
        raise ValueError(f"{path.name} could not be read as an MP4 or MOV video") from error
    if not container.streams.video:
        container.close()
        raise ValueError(f"{path.name} has no video track")
    container.streams.video[0].thread_type = "AUTO"
    return container


def scan(path, on_progress=lambda fraction: None) -> Scan:
    columns: list[tuple] = []
    changes: list[np.ndarray] = []
    previous = None
    with _open(path) as container:
        stream = container.streams.video[0]
        expected = stream.frames or 0
        try:
            for frame in container.decode(stream):
                if frame.pts is None:
                    raise ValueError(f"{path.name} has frames without timestamps")
                if previous is None:
                    scale = SCORE_SIZE / max(frame.width, frame.height)
                    width, height = (max(2, round(side * scale / CELL)) * CELL
                                     for side in (frame.width, frame.height))
                    turns = round(frame.rotation / 90)
                    size = ((frame.height, frame.width) if turns % 2
                            else (frame.width, frame.height))
                grey = frame.reformat(width=width, height=height,
                                      format="gray").to_ndarray().astype(np.int16)
                edges = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
                         - 4 * grey[1:-1, 1:-1]).astype(np.float32)
                moved = np.abs(grey - (grey if previous is None else previous))
                # Total each cell by adding shifted slices: several times faster than reshaping.
                cells = sum(moved[:, i::CELL] for i in range(CELL))
                cells = sum(cells[i::CELL] for i in range(CELL)) * (CHANGE_STEPS / CELL ** 2)
                # Stored the way the picture is shown, so regions drawn on it line up.
                changes.append(np.rot90(np.minimum(cells, 255).astype(np.uint8), turns))
                columns.append((frame.pts, frame.key_frame, float(frame.pts * frame.time_base),
                                float(grey.mean()), float(edges.var())))
                previous = grey
                on_progress(min(1.0, len(columns) / expected) if expected else None)
        except av.error.FFmpegError as error:
            raise ValueError(f"{path.name} is damaged after frame {len(columns)}") from error
    if not columns:
        raise ValueError(f"{path.name} has no frames")
    pts, is_key, time, brightness, sharpness = zip(*columns)
    # Count from the first frame, which some cameras do not stamp as zero.
    return Scan(size, np.array(pts, dtype=np.int64), np.array(is_key, dtype=bool),
                np.array(time) - time[0], np.array(brightness), np.array(sharpness),
                np.stack(changes))


def region_cells(shape: tuple[int, int], regions) -> np.ndarray:
    """Which movement cells count: those at least half covered by a region."""
    rows, columns = shape
    if not regions:
        return np.ones(shape, dtype=bool)
    fine = 8
    canvas = Image.new("L", (columns * fine, rows * fine))
    for points in regions:
        ImageDraw.Draw(canvas).polygon(
            [(x * columns * fine, y * rows * fine) for x, y in points], fill=1)
    covered = np.asarray(canvas).reshape(rows, fine, columns, fine).mean(axis=(1, 3))
    inside = covered >= 0.5
    return inside if inside.any() else covered > 0


def motion_percent(scanned: Scan, rules: Rules) -> np.ndarray:
    """How much of the region is moving in each frame, 0-100."""
    inside = region_cells(scanned.change.shape[1:], rules.regions)
    if not inside.any():
        raise ValueError("The region is too small to measure. Draw a larger one.")
    moving = scanned.change[:, inside] >= rules.pixel_change * CHANGE_STEPS
    return moving.mean(axis=1) * 100


def _spans(flags: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) of every run of true values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]]).astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _join(spans, time: np.ndarray, step: float, gap: float) -> list[tuple[int, int]]:
    """Merge neighbouring spans separated by no more than `gap` seconds."""
    joined: list[tuple[int, int]] = []
    for start, end in spans:
        if joined and time[start] - time[joined[-1][1] - 1] - step <= gap + 1e-6:
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    return joined


def choose(scanned: Scan, rules: Rules) -> dict:
    """Split the video into groups, judge them, and keep the sharpest frame of each chosen one.

    A group is a fixed interval or a motion event. Every kept frame itself meets all the rules:
    bright enough, sharp enough, and showing lasting movement inside the region.
    """
    time, total, step = scanned.time, len(scanned.time), 1.0 / scanned.fps
    motion = motion_percent(scanned, rules)
    active = motion >= rules.min_area
    lasting = np.ones(total, dtype=bool)
    events, brief = [], []
    if rules.require_motion:
        lasting[:] = False
        # Drop short blips before joining, or a clock ticking every second looks like one event.
        for start, end in _join(_spans(active), time, step, FLICKER_SECONDS):
            if time[end - 1] - time[start] + step >= rules.min_duration - 1e-6:
                events.append((start, end))
                lasting[start:end] = active[start:end]
            else:
                brief.append((start, end))
        events = _join(events, time, step, rules.merge_gap)
    if rules.keep_per == "event":
        inside_event = np.zeros(total, dtype=bool)
        for start, end in events:
            inside_event[start:end] = True
        groups = sorted(events + [span for span in brief if not inside_event[span[0]]])
    else:
        interval = np.floor((time + 1e-6) / rules.interval)
        cuts = [0, *(np.flatnonzero(np.diff(interval)) + 1).tolist(), total]
        groups = list(zip(cuts[:-1], cuts[1:]))

    bright = scanned.brightness >= rules.min_brightness
    good = bright & (scanned.sharpness >= rules.min_sharpness) & lasting
    rank = np.where(good, scanned.sharpness, -1.0)
    best = [start + int(np.argmax(rank[start:end])) for start, end in groups]
    chosen = _select(scanned, rules, motion, good, groups, best) if groups else set()

    outcomes = []
    for number, (start, end) in enumerate(groups):
        if number in chosen:
            outcomes.append("kept")
        elif good[start:end].any():
            outcomes.append("spare")
        elif not bright[start:end].any():
            outcomes.append("dark")
        elif not lasting[start:end].any():
            outcomes.append("brief" if active[start:end].any() else "still")
        else:
            outcomes.append("blurry")
    kept = [{"frame": best[number], "time": round(float(time[best[number]]), 3),
             "brightness": round(float(scanned.brightness[best[number]]), 1),
             "sharpness": round(float(scanned.sharpness[best[number]]), 1),
             "motion": round(float(motion[best[number]]), 1),
             "from": round(float(time[groups[number][0]]), 3),
             "to": round(float(time[groups[number][1] - 1] + step), 3)}
            for number in sorted(chosen)]
    return {"motion": motion, "outcomes": outcomes, "kept": kept,
            "starts": [float(time[start]) for start, _ in groups],
            "ends": [float(time[end - 1] + step) for _, end in groups]}


def _select(scanned: Scan, rules: Rules, motion, good, groups, best) -> set[int]:
    """Hand one row per group to the SDK, which filters them and picks up to the limit."""
    rows = [{"group": number, "usable": int(good[start:end].sum()),
             "motion": float(motion[start:end].max()), "seconds": float(scanned.time[index]),
             "sharpness": float(scanned.sharpness[index])}
            for number, ((start, end), index) in enumerate(zip(groups, best))]
    pipeline = kuration.input({"video": rows}, time="group").window(1)
    for name in ("usable", "motion", "seconds", "sharpness"):
        pipeline = pipeline.measure(f"group_{name}", "mean", of=name)
    pipeline = pipeline.filter("group_usable", ">", 0)
    if rules.prefer == "sharpness":
        pipeline = pipeline.sample("top-k", n=rules.max_frames, weights={"group_sharpness": 1})
    elif rules.prefer == "motion":
        pipeline = pipeline.bin("group_motion", bins=5).sample("equal", n=rules.max_frames)
    else:
        pipeline = (pipeline.bin("group_seconds", bins=max(2, rules.max_frames))
                    .sample("equal", n=rules.max_frames))
    result = pipeline.options(mode="strict", seed=0).collect()
    return {segment.start_idx for segment in result.selected}


def frame_filename(frame: dict) -> str:
    return f"f{frame['frame']:06d}_{frame['time']:.2f}s.jpg"


def first_frame(path):
    with _open(path) as container:
        for frame in container.decode(container.streams.video[0]):
            return _upright(frame)
    raise ValueError(f"{path.name} has no frames")


def read_frames(path, scanned: Scan, indexes):
    """Yield (index, upright full-resolution image), seeking past footage nobody asked for.

    Frames are found by position, not time: real recordings can repeat a timestamp.
    """
    # Only seek to key frames whose timestamp is not shared with the frame before them.
    first_at_time = np.diff(scanned.pts, prepend=scanned.pts[0] - 1) != 0
    keys = np.flatnonzero(scanned.is_key & first_at_time).tolist()
    missed = []
    with _open(path) as container:
        stream = container.streams.video[0]
        numbered = enumerate(container.decode(stream))
        position = -1
        for index in sorted(indexes):
            before = bisect_right(keys, index) - 1
            if before >= 0 and keys[before] > position:
                key = keys[before]
                container.seek(int(scanned.pts[key]), stream=stream, backward=True,
                               any_frame=False)
                numbered = _number_from(key, int(scanned.pts[key]), container.decode(stream))
            frame = None
            for position, frame in numbered:
                if position >= index:
                    break
            if frame is not None and position == index and frame.pts == scanned.pts[index]:
                yield index, _upright(frame)
            else:
                missed.append(index)
    if missed:    # an unusual seek table: fall back to reading from the start
        with _open(path) as container:
            for position, frame in enumerate(container.decode(container.streams.video[0])):
                if position == missed[0]:
                    yield missed.pop(0), _upright(frame)
                    if not missed:
                        return
        raise ValueError(f"{path.name}: {len(missed)} chosen frame(s) could not be read again")


def _number_from(key: int, key_pts: int, decoded):
    """Number frames after a seek, which may land early, starting at the key frame itself."""
    started = False
    for frame in decoded:
        started = started or (frame.key_frame and frame.pts == key_pts)
        if started:
            yield key, frame
            key += 1


def _upright(frame):
    image = frame.to_image()
    return image.rotate(frame.rotation, expand=True) if frame.rotation else image


def settings(path, scanned: Scan, rules: Rules, kept: int) -> dict:
    return {"video": path.name, "rules": asdict(rules), "frames_in_video": len(scanned.time),
            "frames_kept": kept, "picture_size": scanned.size, "average_fps": round(scanned.fps, 3),
            "kuration_version": kuration.__version__}
