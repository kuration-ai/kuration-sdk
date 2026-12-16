"""Collision awareness: find wall-hits per window, then oversample them.

Wall collisions are rare in gameplay telemetry, so a plain random subset of windows mostly
misses them. This demo measures collisions per window with the `aintropy/collision`
operator (`.collision(...)`), bins windows on `collision_count`, and samples equally per bin,
so collision windows make up far more of the curated set than of the pool.

Everything is synthesized in a temporary directory, so it runs anywhere with no downloads:

- the map is a 1000 x 1000 HU box room built with trimesh and written as `.glb`, one of
  the map formats the collision loader reads (`.bsp` / `.glb` / `.nav`);
- ten players walk back and forth along the room's x axis at run speed (250 HU/s, 16 Hz).
  Eight turn around well before the walls; two run into a wall at every crossing and keep
  holding W against it for a moment;
- `action_state_dist.json`, the learned per-condition baseline `.collision(...)` scores
  ticks against, is a hand-written stand-in covering one condition (`W|ground`: steady run
  speed, little turning). A real baseline is fitted outside the SDK on real matches.

Why `.collision(...)` and not `aintropy/collision-directional`: the directional analyzer needs
no baseline, but it reports flagged ticks in pipeline metadata, not a per-window value.
`.collision(...)` writes `collision_count` onto every window, which `.bin(...)` and
`.sample(...)` can select on directly.

    pip install "kuration-sdk[collision]"
    python examples/08_collision_oversampling.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh

import kuration.gameplay  # noqa: F401 -- registers the collision operator on import
from kuration import Tick, input
from kuration.gameplay.collision import ASG_SCHEMA

SAMPLE_HZ = ASG_SCHEMA.sample_hz  # 16 samples per second
RUN_SPEED = 250.0                 # HU/s
STEP = RUN_SPEED / SAMPLE_HZ      # HU moved per sample
WALL_CONTACT = 484.0              # player centre when touching a wall at x = +/-500
BTN_W = 8                         # Source engine IN_FORWARD bit
ON_GROUND = 1                     # Source engine FL_ONGROUND flag


def write_room(path: Path) -> None:
    """A closed box: floor at z=0, walls at x=+/-500 and y=+/-500, ceiling at z=200."""
    room = trimesh.creation.box(extents=(1000.0, 1000.0, 200.0))
    room.apply_translation((0.0, 0.0, 100.0))
    room.export(path)


def write_baseline(path: Path) -> None:
    """Per-feature mean/std for running forward on the ground. Ticks far outside these
    (e.g. losing all forward speed in one sample) score as anomalous."""
    stats = {feature: {"mean": 0.0, "std": 20.0} for feature in (
        "v_right", "v_up", "dv_fwd", "dv_right", "dv_up")}
    stats |= {
        "v_fwd": {"mean": RUN_SPEED, "std": 20.0},
        "speed_2d": {"mean": RUN_SPEED, "std": 20.0},
        "d_yaw": {"mean": 0.0, "std": 2.0},
        "d_pitch": {"mean": 0.0, "std": 1.0},
        "delta_hp": {"mean": 0.0, "std": 1.0},
        "pos_error": {"mean": 0.0, "std": 2.0},
    }
    path.write_text(json.dumps({"W|ground": stats}))


def player(turn_at: float, *, start_x: float = 0.0, n_ticks: int = 256) -> list[Tick]:
    """Run along x, stop at |x| == turn_at, pause 6 samples, turn around, repeat.

    A player whose `turn_at` is the wall itself keeps holding W for 3 samples after being
    stopped dead -- the signature of walking into a wall."""
    hits_wall = turn_at >= WALL_CONTACT
    ticks = []
    x, direction, pause = start_x, 1.0, 0
    for i in range(n_ticks):
        if pause:
            pause -= 1
            speed, btn = 0.0, BTN_W if hits_wall and pause >= 3 else 0
            if pause == 0:
                direction = -direction
        else:
            x = float(np.clip(x + direction * STEP, -turn_at, turn_at))
            speed, btn = direction * RUN_SPEED, BTN_W
            if abs(x) >= turn_at:
                pause = 6
        ticks.append(Tick(time=i / SAMPLE_HZ, entities={"player": {
            "position": np.array([x, 0.0, 0.0]),
            "angle": np.array([0.0 if direction > 0 else 180.0, 0.0]),  # yaw, pitch
            "velocity": np.array([speed, 0.0, 0.0]),
            "hp": 100.0, "btn_mask": float(btn), "flags": float(ON_GROUND),
            "weapon": "knife",
        }}))
    return ticks


def run(work_dir: Path, n: int = 12) -> dict:
    """Build the synthetic room + players, curate `n` windows, and write them."""
    room_path, baseline_path = work_dir / "room.glb", work_dir / "action_state_dist.json"
    write_room(room_path)
    write_baseline(baseline_path)

    sources = {f"careful-{i}": player(150.0 + 40.0 * i, start_x=-12.5 * i) for i in range(8)}
    sources |= {f"clumsy-{i}": player(WALL_CONTACT, start_x=-187.5 * i) for i in range(2)}

    pipeline = (
        input(sources, schema=ASG_SCHEMA)
        .window(32, stride=32)                               # 2-second windows
        .collision(map_for_source={source: "room" for source in sources},
                   map_registry={"room": [str(room_path)]},
                   dist_path=str(baseline_path),
                   disk_cache_dir=str(work_dir / "geometry_cache"))
        .bin("collision_count", bins=2)                      # with vs. without a wall-hit
        .sample("equal", n=n)                                # same count from each bin
        .options(seed=0)
    )

    result = pipeline.collect()  # in-memory selection: every window carries its features
    pool_hits = sum(s.features["collision_count"] > 0 for s in result.all_segments)
    selected_hits = sum(s.features["collision_count"] > 0 for s in result.selected)
    print(f"collision windows: {pool_hits}/{len(result.all_segments)} in pool "
          f"-> {selected_hits}/{len(result.selected)} selected")

    out_dir = work_dir / "curated"
    written = pipeline.output(out_dir)
    print(f"wrote {len(written['shards'])} shards")
    print(f"curated dataset: {out_dir}")
    return {"pool": (pool_hits, len(result.all_segments)),
            "selected": (selected_hits, len(result.selected)), "out_dir": out_dir}


if __name__ == "__main__":
    run(Path(tempfile.mkdtemp(prefix="kuration_ex08_")))
