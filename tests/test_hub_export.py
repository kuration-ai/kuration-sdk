"""hub-export: a job and hand-off manifest from a Hub dataset, with no scrawler."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from kuration.core import hub_export as hx

GOLDEN = json.loads((Path(__file__).parent / "fixtures"
                     / "hub_export_scrawler_jobs.json").read_text())
SHA = "a" * 40
LAYOUT = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
SCALARS = {
    "observation.state": {"dtype": "float32", "shape": [1], "names": None},
    "reward": {"dtype": "float32", "shape": [1]},
    "done": {"dtype": "bool", "shape": [1]},
    "episode_index": {"dtype": "int64", "shape": [1]},
    "timestamp": {"dtype": "float32", "shape": [1]},
    "observation.image": {"dtype": "video", "shape": [3, 4, 4]},
}


def hub(version="v2.1", features=None, info=True, sha=SHA, tags=("license:apache-2.0",)):
    def fetch(url):
        if url.endswith("/api/datasets/acme/robo"):
            return {"sha": sha, "tags": list(tags), "gated": False,
                    "cardData": {"pretty_name": "Robo"}}
        if url.endswith(f"/resolve/{sha}/meta/info.json") and info:
            return {"codebase_version": version, "fps": 30, "data_path": LAYOUT,
                    "features": SCALARS if features is None else features}
        raise hx.HubNotFound("404")
    return fetch


@pytest.mark.parametrize("version,fmt", [("v2.1", "lerobot_v2"), ("v3.0", "lerobot_v3")])
def test_job_matches_what_scrawler_produces(version, fmt):
    job, _ = hx.export("acme/robo", fetch=hub(version))
    assert job == GOLDEN[fmt]


def test_job_is_pinned_and_accepted_by_validate():
    from kuration.core.cli.validate import validate_job
    job, _ = hx.export("hf__acme__robo", fetch=hub("v3.0"))
    assert job["adapter"]["load_kwargs"]["revision"] == SHA
    validate_job(job)


def test_manifest_license_gate():
    _, plain = hx.export("acme/robo", fetch=hub())
    entry = plain["datasets"][0]
    assert plain["schema"] == "scrawler.handoff/v1"
    assert entry["use"] == "metadata_only" and entry["license"]["spdx"] == "apache-2.0"
    assert entry["access"]["revision"] == SHA
    _, ok = hx.export("acme/robo", fetch=hub(), approved_by="Sam", note="research")
    lic = ok["datasets"][0]["license"]
    assert ok["datasets"][0]["use"] == "internal_only"
    assert lic["approved_by"] == "Sam" and lic["human_verified"] is True


def test_list_valued_columns_are_needs_conversion():
    feats = {**SCALARS, "action": {"dtype": "float32", "shape": [6]}}
    with pytest.raises(hx.NotReady, match="needs_conversion"):
        hx.export("acme/robo", fetch=hub(features=feats))


def test_not_lerobot_and_unpinned_are_refused():
    with pytest.raises(hx.NotReady, match="not a LeRobot dataset"):
        hx.export("acme/robo", fetch=hub(info=False))
    with pytest.raises(hx.NotReady, match="commit sha"):
        hx.export("acme/robo", fetch=hub(sha="main"))
    with pytest.raises(hx.NotReady, match="v2 or v3"):
        hx.export("acme/robo", fetch=hub(version="v1.0"))


def test_v3_without_episode_key_needs_mapping():
    feats = {k: v for k, v in SCALARS.items() if k != "episode_index"}
    with pytest.raises(hx.NotReady, match="needs_mapping"):
        hx.export("acme/robo", fetch=hub("v3.0", features=feats))


def test_ids_and_hub_host_guard():
    assert hx.hub_id("hf:a/b") == "a/b" and hx.hub_id("hf__a__b") == "a/b"
    with pytest.raises(ValueError):
        hx.read_hub("not an id", fetch=hub())
    with pytest.raises(ValueError, match="only https://huggingface.co"):
        hx.hub_get("https://example.com/x")


def test_cli_writes_files(tmp_path, monkeypatch, capsys):
    from kuration.core.cli import hub_export as cli
    monkeypatch.setattr(hx, "hub_get", hub())
    monkeypatch.setattr(sys, "argv", ["kur-hub-export", "acme/robo", "--out", str(tmp_path / "r")])
    cli.main()
    assert json.loads((tmp_path / "r" / "job.json").read_text()) == GOLDEN["lerobot_v2"]
    assert (tmp_path / "r" / "handoff.json").exists()
    assert "kur-curate" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["kur-hub-export", "acme/robo", "--out", str(tmp_path / "r")])
    with pytest.raises(SystemExit):
        cli.main()                                   # refuses to overwrite


def test_runs_without_scrawler_installed():
    """The module and its job path import and run with scrawler blocked."""
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'scrawler' or name.startswith('scrawler.'):\n"
        "            raise ImportError('scrawler is blocked')\n"
        "sys.meta_path.insert(0, Block())\n"
        "from kuration.core import hub_export as hx\n"
        "facts = hx.HubFacts('a/b', 'c' * 40, 'lerobot_v2',\n"
        "    {'x': {'dtype': 'float32', 'shape': [1]}}, None, None, None, 'data/*.parquet',\n"
        "    None, False)\n"
        "job = hx.job_for(facts)\n"
        "assert job['adapter']['type'] == 'parquet-dataset'\n"
        "assert not [m for m in sys.modules if m.split('.')[0] == 'scrawler']\n"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_source_never_imports_scrawler():
    src = Path(hx.__file__).read_text() + (Path(hx.__file__).parent
                                           / "cli" / "hub_export.py").read_text()
    assert "scrawler." not in src.replace("scrawler.handoff/v1", "")
    assert "import scrawler" not in src
