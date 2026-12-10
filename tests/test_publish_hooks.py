"""Dataset-published hooks: registration, discovery, call contract, failure policy, CLI wiring."""
from __future__ import annotations

import json
import sys
import warnings

import pytest
from conftest import run_cli
from test_cli import _job, _make_csv
from test_pipeline import _pipe

import kuration.core.plugins as plugin_state
from kuration import (
    DatasetPublished,
    PublishHookError,
    SchemaSpec,
    Segmenter,
    Tick,
    default_registry,
    inspect_dataset,
    list_components,
    load_plugins,
    load_strategy,
    register_publish_hook,
    write_dataset,
)
from kuration.core.cli.validate import SCHEMA_PATH, validate_job
from kuration.core.output import OutputSpec

SCHEMA = SchemaSpec.from_dict({
    "name": "hooks", "entity_axis": "e", "sample_hz": 1.0,
    "fields": {"x": {"kind": "scalar"}},
})


class MemAdapter:
    schema = SCHEMA

    def __init__(self):
        self.data = {f"s{i}": [Tick(t, {0: {"x": float(i + t)}}) for t in range(8)]
                     for i in range(3)}

    def ticks(self, source):
        return self.data[source]


@pytest.fixture(autouse=True)
def isolated_registry():
    """Every test starts and ends with the registry/plugin state it found."""
    snapshot = plugin_state._plugin_state_snapshot()
    scanned = plugin_state._ENTRY_POINTS_SCANNED
    yield
    plugin_state._restore_plugin_state(snapshot, None)
    plugin_state._ENTRY_POINTS_SCANNED = scanned


def _write(tmp_path, name="out", **kwargs):
    strategy = load_strategy({
        "define": {"xm": {"source": "e.x", "reduce": "mean"}},
        "selection": {"method": "top-k", "weights": {"xm": 1.0}},
    }, SCHEMA)
    spec = OutputSpec.from_dict({"shard_length": 4, "modalities": {
        "x": {"dtype": "float32", "shape": [], "source": "field:x"}}})
    return write_dataset(str(tmp_path / name), schema=SCHEMA, adapter=MemAdapter(),
                         sources=["s0", "s1", "s2"], strategy=strategy,
                         segmenter=Segmenter(4, 4), spec=spec, train_hours=1, seed=7, **kwargs)


# ---- registration and discovery ---------------------------------------------------------
def test_register_as_decorator_and_function_and_discovery():
    @register_publish_hook("acme/one", description="first", version="1")
    def one(event):
        pass

    register_publish_hook("acme/two", one, fatal=False, description="second")
    rows = {r["name"]: r for r in list_components("publish_hook")}
    assert set(rows) == {"acme/one", "acme/two"}
    assert rows["acme/one"]["capabilities"] == {"fatal": True}
    assert rows["acme/two"]["capabilities"] == {"fatal": False}
    assert rows["acme/one"]["kind"] == "publish_hook"
    assert default_registry.get("publish_hook", "acme/one") is one

    listing = run_cli("kuration.core.cli.discovery:list_main", "publish-hooks", "--json")
    assert {r["name"] for r in json.loads(listing.stdout)} == {"acme/one", "acme/two"}
    described = run_cli("kuration.core.cli.discovery:describe_main", "publish-hooks",
                        "acme/two", "--json")
    assert json.loads(described.stdout)["description"] == "second"


def test_registration_is_validated():
    with pytest.raises(ValueError, match="callable"):
        register_publish_hook("acme/bad", "not callable")
    with pytest.raises(ValueError, match="invalid component name"):
        register_publish_hook("not a name", lambda event: None)
    register_publish_hook("acme/dup", lambda event: None)
    with pytest.raises(ValueError, match="already registered"):
        register_publish_hook("acme/dup", lambda event: None)


# ---- no hook: no behaviour change --------------------------------------------------------
def test_without_hooks_nothing_runs_and_the_result_is_unchanged(tmp_path, monkeypatch):
    import kuration.core.output.hooks as hooks

    monkeypatch.setattr(hooks, "read_text", None, raising=False)  # would fail if touched
    result = _write(tmp_path)
    assert "publish_hooks" not in result
    assert set(result) == {"dataset", "shards", "split", "admitted", "results", "errors"}
    assert inspect_dataset(str(tmp_path / "out"))


# ---- call contract -----------------------------------------------------------------------
def test_hook_runs_once_after_commit_with_the_final_artifact(tmp_path):
    seen = []

    @register_publish_hook("acme/observe", description="records the event")
    def observe(event):
        seen.append(event)
        commit = json.loads((tmp_path / "out" / "dataset.commit.json").read_text())
        assert commit["state"] == "committed"
        assert inspect_dataset(event.out_dir)  # the artifact is already readable

    result = _write(tmp_path, context={"labels": {"team": "a"}, "n": 1})
    assert len(seen) == 1
    event = seen[0]
    assert isinstance(event, DatasetPublished)
    assert event.out_dir == str(tmp_path / "out")
    assert event.result is result
    on_disk = json.loads((tmp_path / "out" / "dataset_manifest.json").read_text())
    assert dict(event.manifest) == on_disk and event.manifest["count"] == len(result["shards"])
    assert event.params["seed"] == 7 and event.params["train_hours"] == 1
    assert event.params["workers"] == 1
    assert event.context == {"labels": {"team": "a"}, "n": 1}
    assert event.job is None
    assert result["publish_hooks"] == [{"name": "acme/observe", "status": "ok"}]

    with pytest.raises(TypeError):
        event.context["x"] = 1  # read-only
    with pytest.raises(AttributeError):
        event.out_dir = "elsewhere"  # frozen


def test_context_defaults_to_empty_and_each_hook_gets_private_copies(tmp_path):
    seen = {}

    @register_publish_hook("acme/a")
    def first(event):
        seen["a"] = event.context

    @register_publish_hook("acme/b")
    def second(event):
        seen["b"] = event.context

    _write(tmp_path, name="default")
    assert seen["a"] == {} and seen["b"] == {}
    ctx = {"k": {"v": 1}}
    _write(tmp_path, context=ctx)
    assert seen["a"] is not seen["b"]
    ctx["k"]["v"] = 2  # the caller's later mutation cannot reach what hooks saw
    assert seen["b"] == {"k": {"v": 1}}


def test_hooks_run_in_name_order(tmp_path):
    order = []
    for name in ("acme/z", "acme/a", "acme/m"):
        register_publish_hook(name, lambda event, name=name: order.append(name))
    _write(tmp_path)
    assert order == ["acme/a", "acme/m", "acme/z"]


# ---- failure policy ----------------------------------------------------------------------
def test_fatal_failure_raises_after_the_dataset_is_committed(tmp_path):
    ran = []

    @register_publish_hook("acme/boom")
    def boom(event):
        raise OSError("catalog unreachable\nsecond line")

    @register_publish_hook("acme/zafter")
    def after(event):
        ran.append("after")

    with pytest.raises(PublishHookError) as caught:
        _write(tmp_path)
    message = str(caught.value)
    assert "acme/boom" in message and "OSError" in message
    assert "catalog unreachable second line" in message
    assert "committed" in message and "unchanged" in message
    assert caught.value.failures == [{"name": "acme/boom", "fatal": True,
                                      "error_type": "OSError",
                                      "error": "catalog unreachable second line"}]
    assert isinstance(caught.value.__cause__, OSError)
    assert ran == ["after"]  # a failing hook does not starve the others
    assert inspect_dataset(str(tmp_path / "out"))  # artifact complete


def test_non_fatal_failure_warns_and_the_write_succeeds(tmp_path):
    @register_publish_hook("acme/soft", fatal=False)
    def soft(event):
        raise RuntimeError("down")

    with pytest.warns(RuntimeWarning, match=r"publish hook 'acme/soft' failed .*RuntimeError"):
        result = _write(tmp_path)
    assert result["publish_hooks"] == [
        {"name": "acme/soft", "status": "failed", "error_type": "RuntimeError",
         "error": "down"}]


def test_on_hook_error_overrides_the_per_hook_setting(tmp_path):
    register_publish_hook("acme/hard", lambda event: 1 / 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.warns(RuntimeWarning, match="ZeroDivisionError"):
            _write(tmp_path, name="warned", on_hook_error="warn")
    default_registry._entries["publish_hook"].clear()

    register_publish_hook("acme/soft", lambda event: 1 / 0, fatal=False)
    with pytest.raises(PublishHookError, match="ZeroDivisionError"):
        _write(tmp_path, name="raised", on_hook_error="raise")
    with pytest.raises(ValueError, match="on_hook_error must be 'raise' or 'warn'"):
        _write(tmp_path, name="invalid", on_hook_error="ignore")


def test_keyboard_interrupt_is_not_swallowed(tmp_path):
    def stop(event):
        raise KeyboardInterrupt

    register_publish_hook("acme/stop", stop, fatal=False)
    with pytest.raises(KeyboardInterrupt):
        _write(tmp_path)


# ---- plugin routes: entry point and job `plugins` ------------------------------------------
def _fake_entry_point(monkeypatch, name, initializer):
    class FakeEP:
        value = f"{name}_module:initialize"

        def load(self):
            return initializer

    FakeEP.name = name

    class FakeEPs(list):
        def select(self, **kwargs):
            return self if kwargs == {"group": "kuration.plugins"} else []

    initializer.__module__ = f"{name}_module"
    plugin_state._ENTRY_POINTS_SCANNED = False
    monkeypatch.setattr(plugin_state, "entry_points", lambda: FakeEPs([FakeEP()]))


def test_entry_point_hook_is_discovered_and_called(tmp_path, monkeypatch):
    calls = []

    def hook(event):
        calls.append(event.out_dir)

    hook.__module__ = "fake_hook_module"

    def initialize():
        register_publish_hook("fake/entry", hook, description="from an entry point")

    _fake_entry_point(monkeypatch, "fakehook", initialize)
    loaded = load_plugins()
    assert [item["name"] for item in loaded] == ["fakehook"]
    assert "fake/entry" in default_registry.names("publish_hook")
    _write(tmp_path)
    assert calls == [str(tmp_path / "out")]


def _hook_plugin(tmp_path, monkeypatch, name="job_hook_plugin", body=""):
    (tmp_path / f"{name}.py").write_text(
        "import json\n"
        "from kuration import register_publish_hook\n"
        "@register_publish_hook('jobplug/marker', description='writes a marker')\n"
        "def marker(event):\n"
        "    import pathlib\n"
        f"    {body or 'pass'}\n"
        "    pathlib.Path(str(event.out_dir) + '.marker.json').write_text(json.dumps({\n"
        "        'context': dict(event.context), 'job_keys': sorted(event.job),\n"
        "        'seed': event.params['seed'], 'count': event.manifest['count']}))\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return name


def _cleanup_plugin(name):
    sys.modules.pop(name, None)
    plugin_state._LOADED_MODULES.discard(name)


def test_cli_curate_calls_job_plugin_hook_with_context(tmp_path, monkeypatch):
    name = _hook_plugin(tmp_path, monkeypatch)
    try:
        job = _job(_make_csv(tmp_path), tmp_path / "out")
        job.update({"plugins": [name], "include_plugin_entry_points": False,
                    "context": {"owner": "me", "labels": {"k": "v"}}, "seed": 5})
        path = tmp_path / "job.json"
        path.write_text(json.dumps(job))
        run_cli("kuration.core.cli.curate", path, "--quiet")
        marker = json.loads((tmp_path / "out.marker.json").read_text())
        assert marker["context"] == {"owner": "me", "labels": {"k": "v"}}
        assert marker["seed"] == 5 and marker["count"] > 0
        assert {"adapter", "context", "plugins"} <= set(marker["job_keys"])
    finally:
        _cleanup_plugin(name)


def test_cli_curate_hook_failure_policy_comes_from_the_job(tmp_path, monkeypatch):
    name = _hook_plugin(tmp_path, monkeypatch, "failing_job_plugin", body="raise OSError('nope')")
    try:
        job = _job(_make_csv(tmp_path), tmp_path / "out")
        job.update({"plugins": [name], "include_plugin_entry_points": False})
        path = tmp_path / "job.json"
        path.write_text(json.dumps(job))
        proc = run_cli("kuration.core.cli.curate", path, "--quiet", expect=1)
        assert proc.stderr.startswith("error: PublishHookError")
        assert "committed" in proc.stderr and "nope" in proc.stderr
        assert inspect_dataset(str(tmp_path / "out"))  # the artifact is intact

        job.update({"on_hook_error": "warn", "out": str(tmp_path / "out2")})
        path.write_text(json.dumps(job))
        with pytest.warns(RuntimeWarning, match="nope"):
            proc = run_cli("kuration.core.cli.curate", path, "--quiet")
        assert proc.returncode == 0
    finally:
        _cleanup_plugin(name)


def test_job_can_exclude_entry_point_hooks(tmp_path, monkeypatch):
    calls = []

    def hook(event):
        calls.append(1)

    hook.__module__ = "fake_excluded_module"

    def initialize():
        register_publish_hook("fake/excluded", hook, description="entry point hook")

    _fake_entry_point(monkeypatch, "fakeexcluded", initialize)
    job = _job(_make_csv(tmp_path), tmp_path / "out")
    job["include_plugin_entry_points"] = False
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    run_cli("kuration.core.cli.curate", path, "--quiet")
    assert calls == []

    job.update({"include_plugin_entry_points": True, "out": str(tmp_path / "out2")})
    path.write_text(json.dumps(job))
    run_cli("kuration.core.cli.curate", path, "--quiet")
    assert calls == [1]


def test_curate_without_hooks_prints_exactly_what_it_did_before(tmp_path):
    job = _job(_make_csv(tmp_path), tmp_path / "out")
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    proc = run_cli("kuration.core.cli.curate", path, "--quiet")
    assert proc.stdout.startswith("wrote ") and proc.stderr == ""
    assert not list(tmp_path.glob("*.marker.json"))


# ---- job keys and schema -----------------------------------------------------------------
def test_job_context_and_on_hook_error_validation(tmp_path):
    job = _job(_make_csv(tmp_path), tmp_path / "out")
    assert validate_job({**job, "context": {"a": [1, {"b": None}]}, "on_hook_error": "warn"})
    with pytest.raises(ValueError, match="context must be an object"):
        validate_job({**job, "context": ["x"]})
    with pytest.raises(ValueError, match="on_hook_error must be 'raise' or 'warn'"):
        validate_job({**job, "on_hook_error": "ignore"})
    report = {k: v for k, v in job.items() if k not in {"output", "train_hours", "test_hours", "out"}}
    with pytest.raises(ValueError, match="unknown"):
        validate_job({**report, "on_hook_error": "warn"})


def test_job_schema_describes_the_new_keys(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_PATH.read_text())
    job = _job(_make_csv(tmp_path), tmp_path / "out")
    jsonschema.validate({**job, "context": {"a": 1}, "on_hook_error": "raise"}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**job, "context": "text"}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**job, "on_hook_error": "ignore"}, schema)
    jsonschema.validate(job, schema)  # jobs without the keys are untouched


# ---- Pipeline API ------------------------------------------------------------------------
def test_pipeline_count_and_hours_outputs_call_hooks_with_metadata(tmp_path):
    events = []
    register_publish_hook("acme/pipe", events.append)

    count = (_pipe().window(16).measure("hp").bin("hp", bins=4).sample(n=4)
             .with_metadata("catalog", "dataset", {"name": "demo"})
             .options(on_error="raise"))
    out = count.output(str(tmp_path / "count"))
    hours = (_pipe().window(16).measure("hp").bin("hp", bins=4).sample(hours=0.02)
             .with_metadata("catalog", "dataset", {"name": "demo"})
             .options(on_error="raise"))
    hours_out = hours.output(str(tmp_path / "hours"))

    assert [e.out_dir for e in events] == [str(tmp_path / "count"), str(tmp_path / "hours")]
    for event in events:
        assert event.context == {"catalog": {"dataset": {"name": "demo"}}}
        assert event.manifest["count"] > 0
    assert events[0].params["n"] == 4
    assert out["publish_hooks"] == [{"name": "acme/pipe", "status": "ok"}]
    assert hours_out["publish_hooks"] == [{"name": "acme/pipe", "status": "ok"}]
