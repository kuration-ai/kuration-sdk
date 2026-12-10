"""YAML job specs: parity with JSON for every kur-* job CLI, the schema, and strict rejections."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from conftest import run_cli

yaml = pytest.importorskip("yaml")

from test_cli import _job, _make_csv  # noqa: E402

from kuration.core.cli._common import document_format, read_job  # noqa: E402
from kuration.core.cli.validate import SCHEMA_PATH, validate_job  # noqa: E402

ROOT = Path(__file__).parents[1]


class _NoAliasDumper(yaml.SafeDumper):
    """Spell shared sub-objects out; aliases are (deliberately) rejected by the job reader."""

    def ignore_aliases(self, data):
        return True


def _dump(value, **kwargs):
    return yaml.dump(value, Dumper=_NoAliasDumper, **{"sort_keys": False, **kwargs})


def _doc_job_samples() -> list[tuple[str, dict]]:
    """Every fenced JSON job (it names an adapter or segmenter) in the docs and README."""
    out = []
    for path in sorted([*ROOT.glob("docs/*.md"), ROOT / "README.md",
                        *ROOT.glob("examples/**/*.md")]):
        text = path.read_text(encoding="utf-8")
        for index, match in enumerate(re.finditer(r"^```json\n(.*?)^```", text, re.S | re.M)):
            try:
                block = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(block, dict) and ("adapter" in block or "segmenter" in block):
                out.append((f"{path.relative_to(ROOT)}#{index}", block))
    return out


def _test_job_samples(tmp_path) -> list[tuple[str, dict]]:
    csv_path = _make_csv(tmp_path)
    curate = _job(csv_path, tmp_path / "out")
    report = {k: v for k, v in curate.items()
              if k not in {"output", "train_hours", "test_hours", "out"}}
    experiment = {k: v for k, v in report.items() if k != "strategy"}
    experiment.update(target_size=6, baseline="a", arms=[
        {"name": "a", "strategy": curate["strategy"]},
        {"name": "b", "strategy": {**curate["strategy"], "name": "b"}}])
    return [("curate", curate), ("report", report), ("experiment", experiment)]


def _forms(job: dict) -> dict[str, str]:
    """The same job spelled several YAML ways (block, flow, and JSON itself)."""
    block = _dump(job)
    return {
        "block": block,
        "flow": _dump(job, default_flow_style=True, width=10_000),
        "json-as-yaml": json.dumps(job, indent=2),
        "commented": "# a job\n" + block.replace("\n", "  # note\n", 1),
    }


def _read(tmp_path, name: str, text: str) -> dict:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return read_job(str(path))


def test_doc_samples_are_found():
    assert len(_doc_job_samples()) >= 2


@pytest.mark.parametrize("suffix", [".yaml", ".yml", ".YAML"])
def test_every_sample_job_reads_identically_from_yaml(tmp_path, suffix):
    samples = _doc_job_samples() + _test_job_samples(tmp_path)
    for name, job in samples:
        expected = _read(tmp_path, "j.json", json.dumps(job))
        assert expected == job
        for form, text in _forms(job).items():
            assert _read(tmp_path, f"j{suffix}", text) == expected, f"{name} ({form})"


def test_yaml_and_json_validate_identically_against_the_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_PATH.read_text())
    for name, job in _doc_job_samples() + _test_job_samples(tmp_path):
        from_json = _read(tmp_path, "j.json", json.dumps(job))
        from_yaml = _read(tmp_path, "j.yaml", _dump(job))
        outcomes = []
        for candidate in (from_json, from_yaml):
            try:
                jsonschema.validate(candidate, schema)
                outcomes.append(None)
            except jsonschema.ValidationError as error:
                outcomes.append((list(error.absolute_path), error.message))
        assert outcomes[0] == outcomes[1], name

    bad = {"adapter": {"type": "timeseries"}, "segmenter": {"window": 4, "stride": 4},
           "workerz": 2}
    results = []
    for suffix, text in ((".json", json.dumps(bad)), (".yaml", _dump(bad))):
        candidate = _read(tmp_path, f"bad{suffix}", text)
        with pytest.raises(jsonschema.ValidationError) as caught:
            jsonschema.validate(candidate, schema)
        results.append(caught.value.message)
    assert results[0] == results[1]


def test_yaml_job_resolves_like_the_json_job(tmp_path):
    job = _job(_make_csv(tmp_path), tmp_path / "out")
    from_yaml = _read(tmp_path, "j.yaml", _dump(job))
    assert validate_job(from_yaml) == validate_job(job)


def test_json_reading_is_unchanged(tmp_path):
    (tmp_path / "ok.json").write_text('{"a": 1}')
    assert read_job(str(tmp_path / "ok.json")) == {"a": 1}
    (tmp_path / "dup.json").write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match=r"job spec .*dup\.json is ambiguous JSON: duplicate"):
        read_job(str(tmp_path / "dup.json"))
    (tmp_path / "bad.json").write_text("a: 1")  # a .json name is never reinterpreted as YAML
    with pytest.raises(ValueError, match="is not valid JSON"):
        read_job(str(tmp_path / "bad.json"))
    (tmp_path / "list.json").write_text("[]")
    with pytest.raises(ValueError, match="must contain a JSON object"):
        read_job(str(tmp_path / "list.json"))
    (tmp_path / "list.yaml").write_text("- a\n")
    with pytest.raises(ValueError, match="must contain a YAML mapping"):
        read_job(str(tmp_path / "list.yaml"))


def test_json_with_unknown_extension_and_truncated_json_keep_json_errors(tmp_path):
    (tmp_path / "job").write_text('{"a": 1}')
    assert read_job(str(tmp_path / "job")) == {"a": 1}
    (tmp_path / "trunc").write_text('{"a": ')
    with pytest.raises(ValueError, match="is not valid JSON"):
        read_job(str(tmp_path / "trunc"))
    (tmp_path / "empty").write_text("")
    with pytest.raises(ValueError, match="is not valid JSON"):
        read_job(str(tmp_path / "empty"))


def test_content_sniffing_for_unknown_extensions(tmp_path):
    assert document_format("j.txt", '  {"a": 1}') == "json"
    assert document_format("j.txt", "[1]") == "json"
    assert document_format("j.txt", "") == "json"
    assert document_format("j.txt", "a: 1\n") == "yaml"
    assert document_format("j.json", "a: 1\n") == "json"
    assert document_format("J.YML", '{"a": 1}') == "yaml"
    (tmp_path / "job.txt").write_text("seed: 3\n")
    assert read_job(str(tmp_path / "job.txt")) == {"seed": 3}


def test_yaml_scalars_follow_the_json_data_model(tmp_path):
    text = (
        "a: yes\nb: no\nc: on\nd: off\ne: 1_000\nf: '1:30'\ng: 2024-01-31\nh: ~\n"
        "i: true\nj: False\nk: 0x1F\nl: 1e3\nm: -2\nn: 0.5\no: null\np: 010\nq: ''\n"
    )
    job = _read(tmp_path, "j.yaml", text)
    assert job == {
        "a": "yes", "b": "no", "c": "on", "d": "off", "e": "1_000", "f": "1:30",
        "g": "2024-01-31", "h": None, "i": True, "j": False, "k": 31, "l": 1000.0,
        "m": -2, "n": 0.5, "o": None, "p": 10, "q": "",
    }
    assert type(job["l"]) is float and type(job["k"]) is int


def test_yaml_unicode_and_multiline_strings(tmp_path):
    job = _read(tmp_path, "j.yaml", "name: données\ntext: |\n  one\n  two\nfolded: >\n  a\n  b\n")
    assert job == {"name": "données", "text": "one\ntwo\n", "folded": "a b\n"}


@pytest.mark.parametrize("text, message, where", [
    ("a: &x 1\nb: *x\n", "alias '*x' is not supported", "line 2, column 4"),
    ("base: &b {x: 1}\nother:\n  <<: *b\n", "alias '*b' is not supported", "line 3"),
    ("1: a\n", "mapping key '1' is not a string", "line 1, column 1"),
    ("true: a\n", "mapping key 'true' is not a string", "line 1"),
    ("? [a, b]\n: c\n", "is not a string", "line 1"),
    ("a: 1\nb:\n  c: 1\n  c: 2\n", "duplicate mapping key 'c'", "line 4, column 3"),
    ("a: .inf\n", "non-finite number '.inf'", "line 1, column 4"),
    ("a: -.INF\n", "non-finite number", "line 1"),
    ("a: .nan\n", "non-finite number '.nan'", "line 1"),
    ("a: 1e999\n", "overflows to infinity", "line 1"),
    ("a: !!python/object/apply:os.system [echo hi]\n", "could not determine a constructor",
     "line 1"),
    ("a: !!timestamp 2024-01-31\n", "could not determine a constructor", "line 1"),
    ("a: !!binary aGk=\n", "could not determine a constructor", "line 1"),
    ("a: !!set {x}\n", "could not determine a constructor", "line 1"),
    ("a: 1\n---\nb: 2\n", "expected a single document", "line 2"),
    ("a: [1, 2\n", "is not valid YAML", "line"),
    ("a:\n\tb: 1\n", "is not valid YAML", "line 2"),
])
def test_unrepresentable_yaml_is_rejected_with_a_position(tmp_path, text, message, where):
    path = tmp_path / "j.yaml"
    path.write_text(text)
    with pytest.raises(ValueError) as caught:
        read_job(str(path))
    rendered = str(caught.value)
    assert rendered.startswith(f"job spec {path} is not valid")
    assert message in rendered, rendered
    assert where in rendered, rendered


def test_anchors_without_aliases_are_harmless(tmp_path):
    assert _read(tmp_path, "j.yaml", "a: &x 1\nb: 2\n") == {"a": 1, "b": 2}


def test_yaml_loader_does_not_leak_into_yaml_safe_load():
    import datetime

    from kuration.core.yamlutil import parse_yaml

    assert parse_yaml("a: yes\nb: 2024-01-31\n", label="x") == {"a": "yes", "b": "2024-01-31"}
    assert yaml.safe_load("a: yes") == {"a": True}  # PyYAML's own resolvers are untouched
    assert yaml.safe_load("b: 2024-01-31") == {"b": datetime.date(2024, 1, 31)}


def test_missing_pyyaml_is_an_install_hint_not_an_invalid_spec(tmp_path, monkeypatch):
    import kuration.core.yamlutil as yamlutil

    monkeypatch.setitem(sys.modules, "yaml", None)
    monkeypatch.setattr(yamlutil, "_LOADER", None)
    path = tmp_path / "j.yaml"
    path.write_text("a: 1\n")
    with pytest.raises(ImportError, match=r"kuration-sdk\[yaml\]"):
        read_job(str(path))
    (tmp_path / "j.json").write_text('{"a": 1}')
    assert read_job(str(tmp_path / "j.json")) == {"a": 1}  # JSON never needs PyYAML

    proc = run_cli("kuration.core.cli.validate", path, expect=1)
    assert proc.stderr.startswith("error: ImportError") and "INVALID" not in proc.stderr


def test_validate_cli_accepts_yaml_and_reports_positions(tmp_path):
    job = _job(_make_csv(tmp_path), tmp_path / "out")
    good = tmp_path / "good.yaml"
    good.write_text(_dump(job))
    proc = run_cli("kuration.core.cli.validate", good)
    assert "kind=curate" in proc.stdout
    pytest.importorskip("jsonschema")
    assert run_cli("kuration.core.cli.validate", good, "--json-schema").returncode == 0

    bad = tmp_path / "bad.yaml"
    bad.write_text("adapter: &a {type: x}\nsegmenter: *a\n")
    proc = run_cli("kuration.core.cli.validate", bad, expect=1)
    assert proc.stderr.startswith("INVALID:") and "line 2, column 12" in proc.stderr

    unknown = tmp_path / "unknown.yml"
    unknown.write_text(_dump({**job, "workerz": 2}))
    proc = run_cli("kuration.core.cli.validate", unknown, "--json-schema", expect=1)
    assert "INVALID" in proc.stderr


def test_json_and_yaml_jobs_give_the_same_explain_curate_report_experiment(tmp_path):
    csv_path = _make_csv(tmp_path)
    curate_json = _job(csv_path, tmp_path / "out_json")
    samples = dict(_test_job_samples(tmp_path))
    curate_yaml = {**curate_json, "out": str(tmp_path / "out_yaml")}

    def spec(name, job, suffix):
        path = tmp_path / f"{name}{suffix}"
        path.write_text(json.dumps(job) if suffix == ".json" else _dump(job))
        return path

    plans = []
    for suffix, job in ((".json", curate_json), (".yaml", curate_yaml)):
        proc = run_cli("kuration.core.cli.explain", spec("c", job, suffix), "--json")
        plans.append(json.dumps(json.loads(proc.stdout), sort_keys=True)
                     .replace("out_yaml", "out_json"))
    assert plans[0] == plans[1]

    run_cli("kuration.core.cli.curate", spec("c", curate_json, ".json"), "--quiet")
    run_cli("kuration.core.cli.curate", spec("c", curate_yaml, ".yml"), "--quiet")
    manifests = [json.loads((tmp_path / d / "dataset_manifest.json").read_text())
                 for d in ("out_json", "out_yaml")]
    assert manifests[0]["count"] == manifests[1]["count"] > 0
    assert manifests[0]["budget"] == manifests[1]["budget"]

    for kind in ("report", "experiment"):
        outs = []
        for suffix in (".json", ".yaml"):
            out = tmp_path / f"{kind}{suffix}.out.json"
            run_cli(f"kuration.core.cli.{kind}", spec(kind, samples[kind], suffix),
                    "--out", out)
            outs.append(json.loads(out.read_text()))
        assert outs[0] == outs[1], kind

    proc = run_cli("kuration.core.cli.preview", spec("p", samples["report"], ".yaml"), "--json")
    assert json.loads(proc.stdout)


def test_referenced_schema_document_may_be_yaml(tmp_path):
    job = _job(_make_csv(tmp_path), tmp_path / "out")
    schema = tmp_path / "schema.yaml"
    schema.write_text(_dump(job["schema"]))
    job["schema"] = str(schema)
    path = tmp_path / "j.yaml"
    path.write_text(_dump(job))
    assert validate_job(read_job(str(path)))["schema"] == "j"
