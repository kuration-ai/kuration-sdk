"""Time series -> training shards: a thin form over the SDK's ordinary pipeline."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import islice

import numpy as np
import pyarrow.parquet as pq

import kuration

SUFFIXES = (".csv", ".parquet")
MEASURES = ("std", "mean", "max", "min", "rate", "jerk")
CHOOSE_BY = ("equal", "top-k", "weighted")
SAMPLE_ROWS = 200
MAX_SESSIONS_SHOWN = 12
MAX_LINES_PER_SESSION = 3


@dataclass(frozen=True)
class Options:
    column: str
    measure: str = "std"
    window: int = 12
    stride: int = 6
    count: int = 12
    choose_by: str = "equal"
    time: str | None = None
    entity: str | None = None

    @classmethod
    def from_request(cls, raw: dict) -> "Options":
        def whole(name, high):
            value = raw.get(name, getattr(cls, name))
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= high:
                raise ValueError(f"{name} must be a whole number from 1 to {high:,}")
            return value

        def text(name):
            value = raw.get(name) or None
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must be a column name")
            return value

        column = text("column")
        if column is None:
            raise ValueError("choose a column to measure")
        measure = raw.get("measure", cls.measure)
        if measure not in MEASURES:
            raise ValueError(f"measure must be one of {', '.join(MEASURES)}")
        choose_by = raw.get("choose_by", cls.choose_by)
        if choose_by not in CHOOSE_BY:
            raise ValueError(f"choose by must be one of {', '.join(CHOOSE_BY)}")
        return cls(column=column, measure=measure, window=whole("window", 1_000_000),
                   stride=whole("stride", 1_000_000), count=whole("count", 100_000),
                   choose_by=choose_by, time=text("time"), entity=text("entity"))


def _explain(error: Exception) -> ValueError:
    message = str(error).partition("\n")[0]      # worker errors carry a traceback below
    if "duplicate row for entity" in message:
        return ValueError("Two rows have the same time. If the file mixes several devices, choose "
                          "the device column under \"Time and device columns\"; otherwise remove "
                          "the repeated rows.")
    if "mixes types" in message or "could not convert string to float" in message:
        return ValueError("A numeric column has blank or non-numeric cells. Kuration needs a "
                          f"number in every row, so fill or remove those rows. ({message})")
    if "pool is EMPTY" in message and "shorter than the segment window" in message:
        return ValueError("Every session is shorter than the window. Use a smaller window.")
    return ValueError(message)


def _first_rows(path) -> list[dict]:
    """The start of a table, with numbers as numbers."""
    if path.suffix.lower() == ".parquet":
        batch = next(pq.ParquetFile(path).iter_batches(batch_size=SAMPLE_ROWS), None)
        return batch.to_pylist() if batch is not None else []

    def number(cell):
        try:
            return float(cell)
        except (TypeError, ValueError):
            return cell

    with open(path, newline="", encoding="utf-8") as handle:
        return [{name: number(cell) for name, cell in row.items()}
                for row in islice(csv.DictReader(handle), SAMPLE_ROWS)]


def inspect(paths) -> dict:
    """Columns and the SDK's guesses, from a small sample of the first file."""
    try:
        rows = _first_rows(paths[0])
        schema, hints = kuration.infer_schema(rows)
    except ValueError as error:
        raise _explain(error) from error
    numeric = [name for name, field in schema.fields.items() if field.kind == "scalar"]
    if not numeric:
        raise ValueError(f"{paths[0].name} has no numeric columns to measure")
    return {"columns": list(rows[0]), "numeric": numeric, "files": len(paths),
            "time": hints.get("time_column"), "entity": hints.get("entity_column")}


def _pipeline(paths, options: Options):
    pipeline = (
        kuration.input([str(path) for path in paths], time=options.time, entity=options.entity)
        .window(options.window, stride=options.stride)
        .measure("score", options.measure, of=options.column)
    )
    if options.choose_by == "equal":
        pipeline = pipeline.bin("score", bins=4).sample("equal", n=options.count)
    else:
        pipeline = pipeline.sample(options.choose_by, n=options.count, weights={"score": 1})
    return pipeline.options(mode="strict", seed=0)


def curate(paths, options: Options) -> dict:
    try:
        pipeline = _pipeline(paths, options)
        result = pipeline.collect()
        score = kuration.selection_review(result)["metrics"]["score"]
    except (ValueError, RuntimeError) as error:
        raise _explain(error) from error
    kept: dict[str, list] = {}
    for segment in sorted(result.selected, key=lambda item: item.start_idx):
        kept.setdefault(segment.source_id, []).append(
            [segment.start_idx, segment.end_idx, round(segment.features["score"], 4)])
    names = dict(zip(map(str, pipeline.sources), _short_names(paths)))
    windows = [{"session": names.get(source, source), "start": start, "end": end, "score": value}
               for source, spans in sorted(kept.items()) for start, end, value in spans]
    return {
        "candidates": len(result.all_segments), "selected": len(result.selected),
        "histogram": {"edges": score["candidate"]["histogram"]["edges"],
                      "all": score["candidate"]["histogram"]["counts"],
                      "kept": score["selected"]["histogram"]["counts"]},
        "windows": windows,
        "sessions": [_session(pipeline.adapter, source, names[source], options.column,
                              kept.get(source, []))
                     for source in list(names)[:MAX_SESSIONS_SHOWN]],
        "sessions_total": len(paths),
    }


def _short_names(paths) -> list[str]:
    return [path.stem for path in paths]


def _session(adapter, source: str, name: str, column: str, spans: list) -> dict:
    lines: dict = {}
    ticks = list(adapter.ticks(source))
    for step, tick in enumerate(ticks):
        for entity, values in tick.entities.items():
            if values.get(column) is not None:
                steps, points = lines.setdefault(entity, ([], []))
                steps.append(step)
                points.append(float(values[column]))
    shown = list(lines.items())[:MAX_LINES_PER_SESSION]
    return {"name": name, "steps": len(ticks), "kept": [span[:2] for span in spans],
            "entities": len(lines),
            "lines": [{"name": str(entity), **thin(*line)} for entity, line in shown]}


def thin(x, y, limit: int = 600) -> dict:
    """Reduce a line to about `limit` points, keeping each bucket's lowest and highest value."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) > limit:
        keep = []
        for bucket in np.array_split(np.arange(len(x)), limit // 2):
            keep += sorted({bucket[np.argmin(y[bucket])], bucket[np.argmax(y[bucket])]})
        x, y = x[keep], y[keep]
    return {"x": np.round(x, 3).tolist(), "y": np.round(y, 4).tolist()}


def export(paths, options: Options, folder) -> int:
    """Write the chosen windows as NumPy shards; returns how many were written."""
    try:
        written = _pipeline(paths, options).output(
            str(folder), container="npz", shard_length=options.window, categorical="omit")
    except (ValueError, RuntimeError) as error:
        raise _explain(error) from error
    return len(written["shards"])
