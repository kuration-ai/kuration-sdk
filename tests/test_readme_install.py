"""The README's install lines must match what the SDK and CI actually need."""
from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).parents[1]


def _section(markdown: str, heading: str) -> str:
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^#{{1,2}} |\Z)", markdown, re.M | re.S)
    assert match, f"README.md has no '## {heading}' section"
    return match.group(1)


def _extras(text: str, pattern: str) -> set[str]:
    found = re.findall(pattern, text)
    assert len(found) == 1, f"expected one match for {pattern!r}, found {found}"
    return {extra.strip() for extra in found[0].split(",")}


def test_readme_contributor_install_matches_the_ci_test_environment():
    """Following the README's contributor line must give the environment CI tests in.

    The minimum-dependencies job installs these extras and then runs the whole suite, so a
    contributor who installs fewer sees failures that CI never shows.
    """
    readme = _section((ROOT / "README.md").read_text(encoding="utf-8"), "Contributing")
    workflow = (ROOT / ".github/workflows/ci-core.yml").read_text(encoding="utf-8")
    readme_extras = _extras(readme, r'pip install -e "\.\[([^\]]+)\]"')
    ci_extras = _extras(workflow, r"-e '\.\[([^\]]+)\]'\n\s+- name: Import minimum cloud backends")
    assert readme_extras == ci_extras, (
        f"README contributor extras {sorted(readme_extras)} differ from the CI test "
        f"environment {sorted(ci_extras)} in .github/workflows/ci-core.yml"
    )


def test_readme_getting_started_names_the_supported_python():
    """Older Pythons fail with a pip error that does not mention the version requirement."""
    section = _section((ROOT / "README.md").read_text(encoding="utf-8"), "Getting started")
    install = section.index("pip install")
    assert "Python 3.11" in section[:install], (
        "README 'Getting started' must state the Python 3.11+ requirement before `pip install`"
    )
