"""Dataset-published hooks: a generic extension point called after an artifact is committed.

A *publish hook* is a callable registered under the ``publish_hook`` component kind (same style
as ``register_container`` / ``register_encoder``, discoverable with ``kur-list publish-hooks``,
loadable through the ``kuration.plugins`` entry-point group or a job's ``plugins`` list). Each
registered hook is called exactly once per written dataset, after every shard, the manifest, the
config and the commit record are durable, so it observes the final artifact::

    from kuration import register_publish_hook

    @register_publish_hook("acme/notify", description="Tell the catalog about new datasets")
    def notify(event):                      # event: DatasetPublished
        print(event.out_dir, event.manifest["count"], dict(event.context))

With no hook registered nothing runs and nothing is read or changed. The core never imports or
names any particular hook; hooks are plugged in from outside.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional

PUBLISH_HOOK_KIND = "publish_hook"
ON_HOOK_ERROR = ("raise", "warn")


class PublishHookError(RuntimeError):
    """One or more fatal publish hooks failed *after* the dataset was committed.

    The artifact itself is complete and unchanged; only the post-publication side effect failed.
    ``failures`` lists ``{"name", "fatal", "error_type", "error"}`` for every failed hook.
    """

    def __init__(self, message: str, failures: list[dict]):
        super().__init__(message)
        self.failures = failures


@dataclass(frozen=True)
class DatasetPublished:
    """What a publish hook receives (treat every field as read-only).

    ``out_dir``  the dataset directory or URI, exactly as it was written.
    ``result``   the :class:`~kuration.core.results.DatasetWriteResult` of the write.
    ``manifest`` the parsed final ``dataset_manifest.json`` (``shards``, ``count``, ``budget``).
    ``params``   the write parameters declared for the run (seed, hours, workers, ...).
    ``context``  the free-form ``context`` object of the job (or the pipeline metadata); a
                 read-only mapping, ``{}`` when none was given. Hooks own its meaning.
    ``job``      the whole job spec when the write came from a ``kur-curate`` job, else ``None``.
    """
    out_dir: str
    result: Mapping[str, Any]
    manifest: Mapping[str, Any]
    params: Mapping[str, Any]
    context: Mapping[str, Any]
    job: Optional[Mapping[str, Any]] = None


def register_publish_hook(name: str, hook: Optional[Callable] = None, *, fatal: bool = True,
                          **metadata):
    """Register ``hook(event: DatasetPublished) -> None``, directly or as a decorator.

    ``fatal`` (default ``True``) decides what a raised exception does when the job or caller
    does not override it: fatal hooks make the write raise :class:`PublishHookError`; non-fatal
    hooks only emit a ``RuntimeWarning``. The return value is ignored. ``metadata`` is the usual
    descriptor metadata (``description``, ``package``, ``version``, ...).
    """
    from ..registry import default_registry

    def decorate(component: Callable):
        default_registry.register_publish_hook(name, component, fatal=fatal, **metadata)
        return component

    if hook is None:
        return decorate
    decorate(hook)
    return None


def get_publish_hooks(registry=None) -> list[tuple[str, Callable, bool]]:
    """Registered hooks as ``(name, callable, fatal)`` in deterministic (name) order."""
    from ..registry import default_registry
    registry = registry or default_registry
    out = []
    for name in registry.names(PUBLISH_HOOK_KIND):
        descriptor = registry.descriptor(PUBLISH_HOOK_KIND, name)
        out.append((name, registry.get(PUBLISH_HOOK_KIND, name),
                    bool(descriptor.capabilities.get("fatal", True))))
    return out


def validate_on_hook_error(value) -> None:
    if value is not None and value not in ON_HOOK_ERROR:
        raise ValueError(f"on_hook_error must be 'raise' or 'warn', got {value!r}")


def _readonly(value: Optional[Mapping]) -> Mapping[str, Any]:
    return MappingProxyType(copy.deepcopy(dict(value or {})))


def run_publish_hooks(out_dir: str, result, *, params: Optional[Mapping] = None,
                      context: Optional[Mapping] = None, job: Optional[Mapping] = None,
                      registry=None, on_hook_error: Optional[str] = None) -> None:
    """Call every registered hook once for a committed dataset; a no-op without hooks.

    Hooks run in name order and all of them run even if an earlier one fails. ``on_hook_error``
    overrides every hook's own ``fatal`` flag: ``"raise"`` makes each failure fatal, ``"warn"``
    makes each a warning, ``None`` keeps the per-hook setting. Fatal failures are raised together
    as one :class:`PublishHookError` after all hooks ran. When hooks ran, the outcome list is
    stored on the result as ``result["publish_hooks"]``.
    """
    validate_on_hook_error(on_hook_error)
    hooks = get_publish_hooks(registry)
    if not hooks:
        return
    from ..io import read_text
    from ..jsonutil import parse_json
    manifest = parse_json(read_text(f"{out_dir}/dataset_manifest.json"),
                          label=f"manifest of {out_dir}")
    outcomes: list[dict] = []
    failures: list[dict] = []
    first_error: Optional[Exception] = None
    for name, hook, hook_fatal in hooks:
        fatal = hook_fatal if on_hook_error is None else on_hook_error == "raise"
        event = DatasetPublished(
            out_dir=str(out_dir), result=result, manifest=manifest,
            params=_readonly(params), context=_readonly(context),
            job=None if job is None else _readonly(job))
        try:
            hook(event)
        except Exception as error:
            failure = {"name": name, "fatal": fatal, "error_type": type(error).__name__,
                       "error": " ".join(str(error).split()) or "<no message>"}
            outcomes.append({"name": name, "status": "failed", **{
                k: failure[k] for k in ("error_type", "error")}})
            if fatal:
                failures.append(failure)
                first_error = first_error or error
            else:
                warnings.warn(
                    f"publish hook {name!r} failed after dataset {out_dir!r} was committed "
                    f"({failure['error_type']}: {failure['error']}); the dataset is complete "
                    "and this hook is non-fatal", RuntimeWarning, stacklevel=2)
        else:
            outcomes.append({"name": name, "status": "ok"})
    result["publish_hooks"] = outcomes
    if failures:
        detail = "; ".join(f"{f['name']!r} ({f['error_type']}: {f['error']})" for f in failures)
        raise PublishHookError(
            f"publish hook failed after dataset {out_dir!r} was committed: {detail}. "
            "The dataset is complete and unchanged; fix the hook, or set "
            "on_hook_error='warn' (job key) to make hook failures non-fatal.",
            failures) from first_error
