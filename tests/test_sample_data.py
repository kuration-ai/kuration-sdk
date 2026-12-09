"""The bundled sample sessions must give the README's Getting started pipeline real variety.

The README bins on the signal's spread (``activity``) and on ``fault_rate`` and then samples
equally per bin. If either column is flat, every window lands in one bin, the "diverse"
selection is an arbitrary pick, and the run warns. This runs the README block itself.
"""
from __future__ import annotations

import importlib.util
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _readme_getting_started_block() -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = [b for b in re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)
              if "sample_sessions_path" in b]
    assert len(blocks) == 1, "expected one README python block using sample_sessions_path"
    return blocks[0]


def test_bundled_sessions_match_their_generator():
    pq = pytest.importorskip("pyarrow.parquet")
    spec = importlib.util.spec_from_file_location(
        "make_sample_sessions", ROOT / "scripts" / "make_sample_sessions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from kuration.sample_data import sample_sessions_path

    files = sorted(Path(p) for p in Path(sample_sessions_path()).parent.glob("*.parquet"))
    assert [f.stem for f in files] == sorted(module.sample_sessions())
    for path in files:
        assert pq.read_table(path).to_pydict() == module.sample_sessions()[path.stem], path.name


def test_readme_getting_started_selects_across_real_bins(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # a constant binning axis warns
        exec(_readme_getting_started_block(), namespace)

    pipeline = next(v for v in namespace.values() if type(v).__name__ == "Pipeline")
    result = pipeline.collect()
    activity = {round(s.features["activity"], 6) for s in result.all_segments}
    fault_rate = {round(s.features["fault_rate"], 6) for s in result.all_segments}
    assert len(activity) > 3 and len(fault_rate) > 2
    assert len(result.all_segments) == 42 and len(result.selected) == 12
    # Equal sampling over 3 x 2 bins: the selection spans the activity range, not one corner.
    selected = sorted(s.features["activity"] for s in result.selected)
    pool = sorted(s.features["activity"] for s in result.all_segments)
    assert selected[0] < pool[len(pool) // 3] and selected[-1] > pool[2 * len(pool) // 3]
