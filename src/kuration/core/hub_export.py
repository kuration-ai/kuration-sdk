"""Hub export: a curate job and a hand-off manifest from a Hugging Face dataset.

    kur hub-export org/name --out request/

reads only what the Hub serves publicly (the dataset's commit sha, license tag and, for a
LeRobot dataset, `meta/info.json`), applies Kuration's own compatibility rules, and writes
`job.json` (a job `kur-validate` accepts, pinned to that commit) and `handoff.json` (the
`scrawler.handoff/v1` manifest). It needs no catalogue and no other package: a machine with
kuration-sdk can go from a Hub id to `kur-curate request/job.json`.

This is the self-contained form of what the closed `scrawler export kuration` does for Hub
datasets. The rules in `RULES` mirror scrawler's `config/kuration.yaml`; `tests/test_hub_export.py`
pins the produced job so drift between the two shows up as a failure.

Supported today: LeRobot v2 and v3 datasets. Anything else raises `NotReady` with the reason
(for example a plain parquet dataset needs a schema read, which this slice does not do).
Nothing is downloaded except the two small JSON documents above; the adapters read the data
from the Hub when the job runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

HANDOFF_SCHEMA = "scrawler.handoff/v1"
ENTITY_AXIS = "agent"
HUB = "https://huggingface.co"
_TEMPLATE = re.compile(r"\{[^}]*\}")
_DATASET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SKIP = frozenset({"index", "frame_index", "task_index", "episode_index", "timestamp"})
_CATEGORICAL = frozenset({"string", "str", "large_string", "bool", "category"})
_NUMERIC = ("float", "int", "uint", "double", "half")
_MEDIA = frozenset({"video", "image"})

# Mirror of scrawler config/kuration.yaml for the formats this slice reads.
RULES: dict[str, Any] = {
    # A float32[N] list column as one vector field: False today (vector fields need one
    # column per dim), so a LeRobot set with list-valued columns is needs_conversion.
    "list_columns": False,
    "readers": {
        # one parquet file per episode, so the file is the episode
        "lerobot_v2": {"adapter": "parquet-dataset", "options": {"source_per": "part"},
                       "requires": ("fields",), "recommends": ("time",)},
        # files pack many episodes: split on the episode column
        "lerobot_v3": {"adapter": "huggingface", "requires": ("fields", "episode"),
                       "recommends": ("time",)},
    },
}


class NotReady(Exception):
    """No job: the dataset is not one this export can make ready, or a pin is missing."""


class HubNotFound(NotReady):
    """The Hub has no such file or dataset (HTTP 404)."""


@dataclass(frozen=True)
class FieldMap:
    column: str
    name: str
    kind: str                     # scalar | categorical | vector
    width: int = 1


@dataclass
class Assessment:
    status: str                   # ready | needs_mapping | needs_conversion | incompatible
    reason: str
    adapter: str | None = None
    format: str | None = None
    options: dict = field(default_factory=dict)
    fields: list[FieldMap] = field(default_factory=list)


@dataclass
class HubFacts:
    """What the Hub says about one dataset, in the shape the rules read."""
    dataset: str                  # org/name
    revision: str                 # pinned commit sha, never a branch
    fmt: str                      # lerobot_v2 | lerobot_v3
    fields: dict[str, dict]       # column -> {dtype, shape}
    episode_key: str | None
    time_key: str | None
    fps: float | None
    data_layout: str
    license: str | None
    gated: bool
    title: str | None = None


def dsl_name(column: str) -> str:
    """A Kuration field name for a source column: `observation.state` -> `observation_state`."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", column)
    return f"f_{name}" if not name or name[0].isdigit() else name


def as_glob(template: str) -> str:
    """LeRobot path templates to globs: data/chunk-{chunk_index:03d}/x.parquet -> data/chunk-*/x.parquet."""
    return _TEMPLATE.sub("*", template)


# -- reading the Hub ---------------------------------------------------------------------

Fetch = Callable[[str], Any]


def hub_get(url: str) -> Any:
    """GET one JSON document from the Hub. `HF_TOKEN` is sent only to huggingface.co."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
        raise ValueError(f"refusing to fetch {url!r}: only https://huggingface.co is read")
    headers = {"User-Agent": "kuration-sdk-hub-export", "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:   # noqa: S310 - host checked above
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise HubNotFound(f"the Hub has no {parsed.path}") from None
        hint = " (gated or private: set HF_TOKEN)" if e.code in (401, 403) else ""
        raise NotReady(f"the Hub answered {e.code} for {parsed.path}{hint}") from None
    except urllib.error.URLError as e:
        raise NotReady(f"could not reach the Hub: {e.reason}") from None


def read_hub(dataset: str, *, fetch: Fetch | None = None) -> HubFacts:
    """Facts for a Hub dataset at its current commit. Raises NotReady."""
    fetch = fetch or hub_get
    dataset = hub_id(dataset)
    if not _DATASET_ID.match(dataset):
        raise ValueError(f"expected a Hub dataset id like org/name, got {dataset!r}")
    api = fetch(f"{HUB}/api/datasets/{dataset}")
    sha = api.get("sha") if isinstance(api, dict) else None
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise NotReady(f"{dataset}: the Hub gave no commit sha to pin")
    try:
        info = fetch(f"{HUB}/datasets/{dataset}/resolve/{sha}/meta/info.json")
    except HubNotFound:
        info = None
    if not isinstance(info, dict) or "codebase_version" not in info:
        raise NotReady(f"{dataset}: not a LeRobot dataset (no meta/info.json); only LeRobot "
                       "v2/v3 is supported by this export so far")
    cv = str(info.get("codebase_version") or "")
    fmt = "lerobot_v3" if cv.startswith("v3") else "lerobot_v2" if cv.startswith("v2") else None
    if fmt is None:
        raise NotReady(f"{dataset}: LeRobot codebase_version {cv!r} is not v2 or v3")
    feats = info.get("features") or {}
    fields = {k: {"dtype": f.get("dtype"), "shape": f.get("shape")}
              for k, f in feats.items() if isinstance(f, dict)}
    tag = next((t[len("license:"):] for t in api.get("tags") or []
                if isinstance(t, str) and t.startswith("license:")), None)
    card = api.get("cardData") if isinstance(api.get("cardData"), dict) else {}
    lic = tag or (card.get("license") if isinstance(card.get("license"), str) else None)
    fps = info.get("fps")
    return HubFacts(
        dataset=dataset, revision=sha, fmt=fmt, fields=fields,
        episode_key="episode_index" if "episode_index" in feats else None,
        time_key=next((k for k in ("timestamp", "Time", "time") if k in feats), None),
        fps=float(fps) if isinstance(fps, (int, float)) and not isinstance(fps, bool) else None,
        data_layout=str(info.get("data_path") or ""),
        license=lic, gated=bool(api.get("gated")),
        title=card.get("pretty_name") if isinstance(card.get("pretty_name"), str) else None)


# -- the assessment ----------------------------------------------------------------------

def map_fields(fields: dict, skip: set[str]) -> tuple[list[FieldMap], list[str]]:
    """(mappable fields, list-valued columns) from `{column: {dtype, shape}}`."""
    out: list[FieldMap] = []
    lists: list[str] = []
    for col, spec in fields.items():
        dtype = str((spec or {}).get("dtype") or "")
        if dtype in _MEDIA or col in skip or col in _SKIP:
            continue
        shape = (spec or {}).get("shape")
        shape = shape if isinstance(shape, list) else []
        width, unknown = 1, False
        for d in shape:
            if isinstance(d, int) and d > 0:
                width *= d
            else:
                unknown = True
        if dtype in _CATEGORICAL:
            out.append(FieldMap(col, dsl_name(col), "categorical"))
        elif not dtype.startswith(_NUMERIC):
            continue
        elif len(shape) > 1 or width > 1 or unknown:
            lists.append(col)
            out.append(FieldMap(col, dsl_name(col), "vector", 0 if unknown else width))
        else:
            out.append(FieldMap(col, dsl_name(col), "scalar"))
    return out, lists


def assess(facts: HubFacts, rules: dict | None = None) -> Assessment:
    rules = rules or RULES
    spec = rules["readers"][facts.fmt]
    adapter, options = spec["adapter"], dict(spec.get("options") or {})
    known = {"fields": bool(facts.fields), "time": facts.time_key is not None,
             "episode": facts.episode_key is not None}
    missing = [r for r in spec["requires"] if not known[r]]
    if missing:
        return Assessment("needs_mapping", f"{adapter} needs {', '.join(missing)}: not known "
                          "yet", adapter, facts.fmt, options)
    skip = {k for k in (facts.episode_key, facts.time_key) if k}
    fields, lists = map_fields(facts.fields, skip)
    if not fields:
        return Assessment("needs_mapping", "no per-step data columns found to curate on",
                          adapter, facts.fmt, options)
    if lists and not rules["list_columns"]:
        return Assessment("needs_conversion",
                          f"list-valued columns ({', '.join(lists[:4])}) need one column per "
                          "dim until Kuration reads them", adapter, facts.fmt, options, fields)
    if adapter == "huggingface" and facts.episode_key:
        options["source_column"] = facts.episode_key
    assumed = [f"{r}: each row is one timestep" for r in spec["recommends"] if not known[r]]
    reason = f"{facts.fmt} via {adapter}; " + (
        "fields known; assumed " + "; ".join(assumed) if assumed else "fields, time known")
    return Assessment("ready", reason, adapter, facts.fmt, options, fields)


# -- the job -----------------------------------------------------------------------------

def dataset_id_for(dataset: str) -> str:
    """The id the curated config.json records, as scrawler derives it: `org/name` -> `hf__org__name`."""
    return "hf__" + dataset.replace("/", "__")


def hub_id(value: str) -> str:
    """A Hub `org/name` from `org/name`, `hf:org/name` or the marketplace's `hf__org__name`."""
    if value.startswith("hf:"):
        return value[3:]
    if value.startswith("hf__") and "/" not in value:
        org, sep, name = value[4:].partition("__")
        if sep:
            return f"{org}/{name}"
    return value


def _uri_at(dataset: str, revision: str, path: str = "") -> str:
    base = f"hf://datasets/{dataset}@{revision}"
    return f"{base}/{path}" if path else base


def job_for(facts: HubFacts, *, out: str = "curated", train_hours: float = 1.0,
            window: int = 64, stride: int | None = None) -> dict:
    """A Kuration curate job for a ready dataset. Raises NotReady."""
    a = assess(facts)
    dataset_id = dataset_id_for(facts.dataset)
    if a.status != "ready":
        raise NotReady(f"{dataset_id}: {a.status} ({a.reason})")
    fields, mapping = {}, {}
    for f in a.fields:
        if f.kind == "vector":
            if f.width < 2:
                continue
            fields[f.name] = {"kind": "vector", "dims": [f"d{i}" for i in range(f.width)]}
        else:
            fields[f.name] = {"kind": f.kind}
        mapping[f.name] = f.column
    if not mapping:
        raise NotReady("no field Kuration can map")
    schema: dict[str, Any] = {"name": dataset_id, "entity_axis": ENTITY_AXIS, "fields": fields}
    if facts.fps:
        schema["sample_hz"] = facts.fps

    adapter: dict[str, Any] = {"type": a.adapter, "fields": mapping}
    if a.adapter == "huggingface":
        adapter.update(dataset=facts.dataset, split="train",
                       load_kwargs={"revision": facts.revision})
        if facts.episode_key:
            adapter["source_column"] = facts.episode_key
    else:                                              # parquet-dataset
        layout = as_glob(facts.data_layout) if facts.data_layout else "**/*.parquet"
        adapter.update(path=_uri_at(facts.dataset, facts.revision, layout), **a.options)
    if facts.time_key:
        adapter["time_column"] = facts.time_key

    scalar = next((n for n, f in fields.items() if f["kind"] == "scalar"), None)
    if scalar:
        source = f"{ENTITY_AXIS}.{scalar}"
    else:
        vec = next((n for n, f in fields.items() if f["kind"] == "vector"), None)
        if vec is None:
            raise NotReady("no numeric field to curate on")
        source = f"{ENTITY_AXIS}.{vec}.{fields[vec]['dims'][0]}"
    preset: dict[str, Any] = {"name": "numpy-timeseries"}
    if any(f["kind"] == "categorical" for f in fields.values()):
        preset["categorical"] = "omit"
    return {
        "job_schema_version": "1.0",
        "schema": schema,
        "adapter": adapter,
        "segmenter": {"window": window, "stride": stride or window},
        # A scaffold: uniform bins over one scalar's mean. Edit it before trusting a run.
        "strategy": {"name": "scaffold",
                     "define": {"m": {"source": source, "reduce": "mean"}},
                     "binning": {"axes": [{"metric": "m", "bins": 4}]},
                     "selection": {"method": "uniform-bins"}},
        "output_preset": preset,
        "train_hours": train_hours,
        "test_hours": 0.0,
        "out": out,
        "seed": 0,
    }


# -- the hand-off manifest ---------------------------------------------------------------

def manifest(facts: HubFacts, *, approved_by: str | None = None, note: str = "",
             now: datetime | None = None) -> dict:
    """The `scrawler.handoff/v1` document for one Hub dataset.

    `use` is `internal_only` when a person approved the license for this run, else
    `metadata_only`: this export has no license table, so it never says `allowed`.
    """
    now = now or datetime.now(timezone.utc)
    a = assess(facts)
    entry = {
        "dataset_id": dataset_id_for(facts.dataset),
        "parent_dataset": None,
        "uuid": None,
        "domain": None,
        "external_ids": [facts.dataset],
        "title": facts.title,
        "homepage": f"{HUB}/datasets/{facts.dataset}",
        "use": "internal_only" if approved_by else "metadata_only",
        "license": {
            "spdx": facts.license,
            "redistribution": None,
            "rung": None,
            "human_verified": approved_by is not None,
            **({"approved_by": approved_by, "approved_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "note": note} if approved_by else {}),
        },
        "access": {
            "uri": f"hf://datasets/{facts.dataset}",
            "revision": facts.revision,
            "gated": facts.gated,
            "format": [facts.fmt],
            "layout": {"data": facts.data_layout} if facts.data_layout else None,
            "episode_key": facts.episode_key,
            "time_key": facts.time_key,
            "fps": facts.fps,
            "fields": facts.fields,
        },
        "kuration": {"status": a.status, "adapter": a.adapter, "reason": a.reason},
        "episodes": None,
        "files": None,
    }
    body = {"selection": None, "datasets": [entry]}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
    return {"schema": HANDOFF_SCHEMA,
            "manifest_id": f"hm_{now:%Y-%m-%d}_{digest[:12]}",
            "created_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "producer": "kuration-sdk hub-export",
            **body}


def export(dataset: str, *, out: str = "curated", train_hours: float = 1.0, window: int = 64,
           stride: int | None = None, approved_by: str | None = None, note: str = "",
           fetch: Fetch | None = None) -> tuple[dict, dict]:
    """`(job, manifest)` for a Hub dataset. The job is resolved the way `kur-validate` does,
    so a job returned here is one the SDK accepts."""
    facts = read_hub(dataset, fetch=fetch)
    job = job_for(facts, out=out, train_hours=train_hours, window=window, stride=stride)
    from .cli.job import resolve_job
    resolve_job(job, enumerate_sources=False)
    return job, manifest(facts, approved_by=approved_by, note=note)
