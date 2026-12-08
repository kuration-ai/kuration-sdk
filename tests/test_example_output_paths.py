"""Examples that write to a temporary directory must say where, so a learner can open it."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_action_state_example_prints_the_dataset_it_wrote(tmp_path):
    pytest.importorskip("cv2", reason="example 07 needs the pixel-shift extra (OpenCV)")
    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),  # the example writes under tempfile.mkdtemp()
        "PYTHONPATH": os.pathsep.join(
            [str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]),
    }
    proc = subprocess.run(
        [sys.executable, "examples/07_action_state_consistency.py"],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True,
    )
    match = re.search(r"^curated dataset: (.+)$", proc.stdout, re.M)
    assert match, f"example 07 did not print its output path:\n{proc.stdout}"
    written = Path(match.group(1))
    assert written.parent.resolve() == tmp_path.resolve()
    assert (written / "config.json").is_file()
