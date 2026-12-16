"""The Colab quickstart notebook stays valid, installs only inside Colab, and its cells run.

The cells are executed in order (no Jupyter kernel needed) against the source tree, and the
results the notebook's prose describes are asserted, so a change that breaks the first thing a
new user runs fails here. CI also executes it in a real kernel (`notebook-ui` job).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "examples" / "notebooks" / "quickstart_colab.ipynb"
COLAB_URL = ("https://colab.research.google.com/github/kuration-ai/kuration-sdk/blob/main/"
             "examples/notebooks/quickstart_colab.ipynb")


def _cells(kind: str) -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == kind]


def test_notebook_is_clean_and_links_to_itself_in_colab():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None, (
                "commit the notebook without outputs")
    assert COLAB_URL in _cells("markdown")[0]
    # The README and the examples catalogue use the same link.
    assert COLAB_URL in (ROOT / "examples" / "README.md").read_text(encoding="utf-8")


def test_install_cell_installs_only_in_colab_and_names_every_extra_it_needs():
    install = _cells("code")[0]
    assert 'if "google.colab" in sys.modules:' in install
    extras = set(re.findall(r"kuration-sdk\[([^\]]+)\]", install))
    assert extras == {"action-state,methods,stats"}, extras


def test_install_cell_pins_a_released_minimum_version():
    """Colab installs from PyPI while CI runs the source tree, so name the oldest release it needs.

    Without a floor, an API added on `main` could break the notebook in Colab while CI stays
    green. The floor must already be released, so it cannot be newer than this checkout.
    """
    install = _cells("code")[0]
    pins = re.findall(r"kuration-sdk\[[^\]]+\]>=(\d+(?:\.\d+)*)", install)
    assert pins and len(set(pins)) == 1, f"pin a minimum version in the install cell: {pins}"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    current = re.search(r'^version = "(\d+(?:\.\d+)*)', pyproject, re.MULTILINE).group(1)

    def as_tuple(version: str) -> tuple[int, ...]:
        return tuple(int(part) for part in version.split("."))

    assert as_tuple(pins[0]) <= as_tuple(current), (
        f"the notebook pins kuration-sdk>={pins[0]}, newer than this checkout ({current})")


def test_notebook_cells_run_and_show_what_the_text_says(tmp_path, monkeypatch):
    pytest.importorskip("cv2")        # action-state: optical flow
    pytest.importorskip("sklearn")    # methods: the "rare" sampler
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", None)   # honour TMPDIR for mkdtemp
    namespace: dict = {"__name__": "__main__"}
    for index, source in enumerate(_cells("code")):
        exec(compile(source, f"{NOTEBOOK.name}[code {index}]", "exec"), namespace)

    # Part 1: only the clip whose taps never move the camera is flagged.
    assert namespace["verdict"] == {
        "consistent": ["clip_a", "clip_b", "clip_c"],
        "inconsistent": ["stuck_on_wall"],
        "inconclusive": [],
    }

    # Part 2: each selection over-represents what it targets, relative to the pool.
    np = namespace["np"]
    hard = namespace["hard"]
    selections = namespace["selections"]

    def hard_turn_share(segments):
        return np.mean([s.features["turning"] > hard for s in segments])

    def collision_share(segments):
        return np.mean([s.features["collisions"] > 0 for s in segments])

    pool = selections["pool (natural mix)"]
    assert len(selections["rare turning"]) == len(selections["weighted collisions"]) == 60
    assert hard_turn_share(selections["rare turning"]) > 3 * hard_turn_share(pool)
    assert collision_share(selections["weighted collisions"]) > 3 * collision_share(pool)

    # Part 3: shards, the rebuild config and the HTML report are written together.
    curated = namespace["workdir"] / "curated"
    assert curated.is_relative_to(tmp_path)
    for name in ("config.json", "dataset_manifest.json", "report.html", "train", "test"):
        assert (curated / name).exists(), name
