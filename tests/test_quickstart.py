"""Keep the landing-page quick start executable and its claims honest."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from kuration import iter_shards


ROOT = Path(__file__).resolve().parents[1]


def test_documented_quickstart(tmp_path):
    out_dir = tmp_path / "quickstart-out"
    proc = subprocess.run(
        [sys.executable, "examples/quickstart.py", "--out", str(out_dir)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "42 candidate windows -> 12 selected" in proc.stdout
    assert "6 sessions, 288 rows" in proc.stdout
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "dataset_manifest.json").is_file()

    config = json.loads((out_dir / "config.json").read_text())
    assert [op["op"] for op in config["pipeline"]] == [
        "input", "window", "measure", "measure", "bin", "bin", "split",
        "sample", "options",
    ]
    shards = list(iter_shards(out_dir))
    assert len(shards) == 12
    assert shards[0]["signal"].shape == (12,)


def test_quickstart_writes_a_report_next_to_the_shards(tmp_path):
    out_dir = tmp_path / "quickstart-out"
    proc = subprocess.run(
        [sys.executable, "examples/quickstart.py", "--out", str(out_dir)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    report = out_dir / "report.html"
    assert f"report: {report} (open it in a browser)" in proc.stdout
    html = report.read_text()
    assert html.startswith("<!doctype html>")
    assert "12/42" in html                      # the selection, as the docs describe it
    assert "activity" in html and "fault_rate" in html and "→" in html
    # The extra file does not disturb the dataset's own integrity checks.
    from kuration import inspect_dataset

    verification = inspect_dataset(out_dir, verify=True).verification
    assert verification["valid"] and verification["checked"] == 12


def test_quickstart_rerun_needs_force_and_says_so(tmp_path):
    out_dir = tmp_path / "quickstart-out"
    command = [sys.executable, "examples/quickstart.py", "--out", str(out_dir)]
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    first_config = (out_dir / "config.json").read_text()

    again = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert again.returncode != 0
    assert "Traceback" not in again.stderr
    assert "re-run with --force" in again.stderr
    assert (out_dir / "config.json").read_text() == first_config  # nothing was overwritten

    forced = subprocess.run(command + ["--force"], cwd=ROOT, check=True, capture_output=True,
                            text=True)
    assert "42 candidate windows -> 12 selected" in forced.stdout
    assert len(list(iter_shards(out_dir))) == 12
