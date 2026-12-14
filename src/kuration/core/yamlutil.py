"""Strict, JSON-compatible YAML decoding for job specs.

A YAML job is only a different spelling of the JSON job: after decoding it must be exactly the
value a JSON document with the same content would have produced, so the JSON Schema and every
load-time validator apply unchanged. To keep that promise the decoder is deliberately narrower
than YAML:

* only the standard collection and scalar types are constructed (no Python objects, no
  ``!!binary``/``!!set``/``!!omap``/``!!timestamp``); any other tag is an error;
* scalars resolve with the YAML 1.2 core rules, so ``yes``, ``no``, ``on``, ``off``, ``1_000``
  and ``1:30`` stay strings instead of becoming YAML 1.1 booleans or integers;
* an unquoted date such as ``2024-01-31`` stays the string ``"2024-01-31"``;
* aliases (``*name``) are rejected, which also rules out ``<<: *base`` merges (YAML 1.2 has no
  merge key, so a literal ``<<`` is just an ordinary string key), so a document never depends
  on shared structure and cannot expand into a huge value;
* mapping keys must be strings and unique;
* ``.inf``, ``.nan`` and floats that overflow are rejected, matching strict JSON;
* exactly one document is allowed.

Every rejection names the line and column of the offending node. PyYAML is an optional
dependency (``pip install 'kuration-sdk[yaml]'``) imported only when a YAML document is read.
"""
from __future__ import annotations

import math
import re
from typing import Any

YAML_EXTRA_HINT = (
    "YAML job specs need the optional extra: pip install 'kuration-sdk[yaml]' "
    "(or: pip install pyyaml)"
)

_LOADER: Any = None


class _Rejected(Exception):
    """Internal marker carrying a human message and the offending YAML mark."""

    def __init__(self, message: str, mark: Any = None):
        super().__init__(message)
        self.message, self.mark = message, mark


def _position(mark: Any) -> str:
    if mark is None:
        return ""
    return f" (line {mark.line + 1}, column {mark.column + 1})"


def _build_loader():
    try:
        import yaml
    except ImportError as error:
        raise ImportError(YAML_EXTRA_HINT) from error

    class JSONCompatibleLoader(yaml.SafeLoader):
        """SafeLoader restricted to the JSON data model with YAML 1.2 core scalars."""

    keep = {
        "tag:yaml.org,2002:null", "tag:yaml.org,2002:bool", "tag:yaml.org,2002:int",
        "tag:yaml.org,2002:float", "tag:yaml.org,2002:str", "tag:yaml.org,2002:seq",
        "tag:yaml.org,2002:map",
    }
    constructors = {tag: fn for tag, fn in yaml.SafeLoader.yaml_constructors.items()
                    if tag in keep}
    constructors[None] = yaml.SafeLoader.yaml_constructors[None]  # unknown tag -> error
    JSONCompatibleLoader.yaml_constructors = constructors

    # YAML 1.2 core schema resolvers (PyYAML ships the 1.1 ones). Assigning the attribute on
    # the subclass gives it a private table instead of mutating SafeLoader's.
    JSONCompatibleLoader.yaml_implicit_resolvers = {}
    resolver = JSONCompatibleLoader.add_implicit_resolver
    resolver("tag:yaml.org,2002:bool",
             re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
    resolver("tag:yaml.org,2002:int",
             re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"), list("-+0123456789"))
    resolver("tag:yaml.org,2002:float",
             re.compile(r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
                        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"),
             list("-+0123456789."))
    resolver("tag:yaml.org,2002:null",
             re.compile(r"^(?:~|null|Null|NULL|)$"), ["~", "n", "N", ""])

    def construct_bool(loader, node):
        return loader.construct_scalar(node).lower() == "true"

    def construct_null(loader, node):
        loader.construct_scalar(node)
        return None

    def construct_int(loader, node):
        text = loader.construct_scalar(node)
        if text[:2] == "0o":
            return int(text[2:], 8)
        return int(text, 16) if text[:2].lower() == "0x" else int(text)

    def construct_float(loader, node):
        text = loader.construct_scalar(node).lower()
        if "inf" in text or "nan" in text:
            raise _Rejected(f"non-finite number {text!r} is not valid JSON", node.start_mark)
        value = float(text)
        if math.isinf(value):
            raise _Rejected(f"number {text!r} overflows to infinity", node.start_mark)
        return value

    def construct_mapping(loader, node):
        result: dict = {}
        for key_node, value_node in node.value:
            if key_node.tag != "tag:yaml.org,2002:str":
                raise _Rejected(
                    f"mapping key {getattr(key_node, 'value', '?')!r} is not a string; JSON "
                    "object keys are strings, so quote it", key_node.start_mark)
            key = loader.construct_object(key_node, deep=True)
            if key in result:
                raise _Rejected(f"duplicate mapping key {key!r}", key_node.start_mark)
            result[key] = loader.construct_object(value_node, deep=True)
        return result

    def construct_yaml_map(loader, node):
        data: dict = {}
        yield data
        data.update(construct_mapping(loader, node))

    add = JSONCompatibleLoader.add_constructor
    add("tag:yaml.org,2002:bool", construct_bool)
    add("tag:yaml.org,2002:null", construct_null)
    add("tag:yaml.org,2002:int", construct_int)
    add("tag:yaml.org,2002:float", construct_float)
    add("tag:yaml.org,2002:map", construct_yaml_map)

    def compose_node(self, parent, index):
        if self.check_event(yaml.events.AliasEvent):
            event = self.peek_event()
            raise _Rejected(
                f"alias '*{event.anchor}' is not supported in job specs; repeat the value "
                "instead of referencing an anchor", event.start_mark)
        return yaml.SafeLoader.compose_node(self, parent, index)

    JSONCompatibleLoader.compose_node = compose_node  # type: ignore[method-assign]
    return yaml, JSONCompatibleLoader


def parse_yaml(value: str | bytes, *, label: str) -> Any:
    """Decode one YAML document into plain JSON-model values (see the module docstring)."""
    global _LOADER
    if _LOADER is None:
        _LOADER = _build_loader()
    yaml, loader_cls = _LOADER
    try:
        return yaml.load(value, Loader=loader_cls)
    except _Rejected as error:
        raise ValueError(
            f"{label} is not valid JSON-compatible YAML: {error.message}"
            f"{_position(error.mark)}") from error
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        problem = getattr(error, "problem", None) or str(error)
        context = getattr(error, "context", None)
        detail = f"{context}: {problem}" if context else problem
        raise ValueError(f"{label} is not valid YAML: {detail}{_position(mark)}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"{label} is not valid UTF-8 YAML: {error}") from error


def parse_yaml_object(value: str | bytes, *, label: str) -> dict:
    """Decode one YAML document and require a mapping at the top level."""
    parsed = parse_yaml(value, label=label)
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must contain a YAML mapping")
    return parsed
