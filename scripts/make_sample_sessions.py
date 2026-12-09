"""Regenerate the bundled sample sessions in src/kuration/sample_data/sessions/.

Six sensor sessions of 48 ticks, one Parquet file each, with columns ``t``, ``device``,
``signal`` and ``fault``. The values are those of ``examples/quickstart.py``: the signal swings
with a different amplitude per session and only the last three sessions have faults, at
different rates. So the README's Getting started pipeline, which bins on the signal's spread
(``activity``) and on ``fault_rate``, has real variety to select across.

    python scripts/make_sample_sessions.py          # needs pyarrow (the [parquet] extra)
"""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "kuration" / "sample_data" / "sessions"


def sample_sessions() -> dict[str, dict[str, list]]:
    """Column-oriented sessions, keyed by file stem (``session-0`` ... ``session-5``)."""
    sessions = {}
    for index in range(6):
        amplitude = 0.25 + 0.35 * index
        steps = range(48)
        sessions[f"session-{index}"] = {
            "t": [float(step) for step in steps],
            "device": [f"device-{index}"] * 48,
            "signal": [round(10.0 + amplitude * math.sin(step / 2.5), 5) for step in steps],
            "fault": [int(index >= 3 and step % (13 - index) == 0) for step in steps],
        }
    return sessions


def main() -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("t", pa.float64()), ("device", pa.large_string()),
                        ("signal", pa.float64()), ("fault", pa.int64())])
    for stem, columns in sample_sessions().items():
        pq.write_table(pa.Table.from_pydict(columns, schema=schema), OUT / f"{stem}.parquet")
        print(OUT / f"{stem}.parquet")


if __name__ == "__main__":
    main()
