"""CITATION.cff drives GitHub's "Cite this repository"; keep it present and in step with the
README's paper list and the package metadata."""
from __future__ import annotations

from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).parents[1]


def test_citation_file_names_the_readme_papers_and_package_authors():
    path = ROOT / "CITATION.cff"
    assert path.is_file(), "add CITATION.cff so GitHub offers 'Cite this repository'"
    citation = path.read_text(encoding="utf-8")
    assert re.search(r"^cff-version: 1\.2\.0$", citation, re.M)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    papers = set(re.findall(r"https://arxiv\.org/abs/(\d{4}\.\d{4,5})", readme))
    cited = set(re.findall(r"arXiv\.(\d{4}\.\d{4,5})", citation))
    assert papers and papers == cited, f"README papers {papers} vs CITATION.cff {cited}"

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for author in project["authors"]:
        family = author["name"].split()[-1]
        assert f"family-names: {family}" in citation, f"{author['name']} missing from CITATION.cff"
