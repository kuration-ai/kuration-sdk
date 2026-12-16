"""The README's folded "Read more" blocks and absolute links.

Absolute links are required for PyPI (tests/test_readme_pypi.py), so a typo in a GitHub or docs
URL would never fail the local-link checks. These tests map those URLs back to files in this
repository.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
REPO = "https://github.com/kuration-ai/kuration-sdk/"
RAW = "https://raw.githubusercontent.com/kuration-ai/kuration-sdk/main/"
DOCS = "https://kuration-ai.github.io/kuration-sdk/"
COLAB = "https://colab.research.google.com/github/kuration-ai/kuration-sdk/blob/main/"


def _targets() -> list[str]:
    links = re.findall(r"\]\((https?://[^)\s]+)\)", README)
    return links + re.findall(r'<img src="(https?://[^"]+)"', README)


def _local(url: str) -> Path | None:
    """The repository file an absolute URL points at, or None for an external site."""
    url = url.split("#", 1)[0]
    for prefix in (f"{REPO}blob/main/", f"{REPO}tree/main/", RAW, COLAB):
        if url.startswith(prefix):
            return ROOT / url[len(prefix):]
    if url.startswith(DOCS):
        page = url[len(DOCS):].strip("/")
        if not page:
            return ROOT / "docs" / "index.md"
        return ROOT / "docs" / (page if "." in page else f"{page}.md")
    return None


def test_every_repository_and_docs_link_resolves():
    checked, missing = 0, []
    for url in _targets():
        path = _local(url)
        if path is None:
            continue
        checked += 1
        if not path.exists():
            missing.append(f"{url} -> {path.relative_to(ROOT)}")
    assert checked > 20
    assert not missing, "README links to files that do not exist:\n" + "\n".join(missing)


def test_read_more_blocks_are_well_formed_and_hide_no_heading():
    """A heading inside a closed block would break its Contents link; markdown after
    <summary> only renders when a blank line follows it."""
    inside = code = False
    blocks = 0
    lines = README.splitlines()
    for number, line in enumerate(lines):
        if line.startswith("```"):
            code = not code
        if code:
            continue
        if line == "<details>":
            assert not inside, f"nested <details> at line {number + 1}"
            inside, blocks = True, blocks + 1
        elif line == "</details>":
            assert inside, f"stray </details> at line {number + 1}"
            inside = False
        elif line.startswith("<summary>"):
            assert line.endswith("</summary>") and lines[number + 1] == ""
        elif inside and re.match(r"#{1,3} ", line):
            raise AssertionError(f"heading folded away at line {number + 1}: {line}")
    assert blocks and not inside
