"""Runs examples/08_collision_oversampling.py end to end, as CI and a newcomer would."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPOSITORY_ROOT / "examples" / "08_collision_oversampling.py"


def test_collision_example_oversamples_collision_windows(tmp_path):
    pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    env = dict(os.environ, PYTHONPATH=str(REPOSITORY_ROOT / "src"), TMPDIR=str(tmp_path))
    completed = subprocess.run([sys.executable, str(EXAMPLE)], cwd=tmp_path, env=env,
                               capture_output=True, text=True, timeout=300, check=False)
    assert completed.returncode == 0, completed.stderr

    counts = re.search(r"collision windows: (\d+)/(\d+) in pool -> (\d+)/(\d+) selected",
                       completed.stdout)
    assert counts, completed.stdout
    pool_hits, pool, selected_hits, selected = map(int, counts.groups())
    assert pool > 0 and selected > 0
    assert 0 < pool_hits < pool
    assert selected_hits / selected > pool_hits / pool

    out_dir = re.search(r"^curated dataset: (.+)$", completed.stdout, re.MULTILINE)
    assert out_dir, completed.stdout
    out_path = Path(out_dir.group(1))
    assert out_path.is_dir()
    assert (out_path / "config.json").is_file()
    assert tmp_path in out_path.parents
