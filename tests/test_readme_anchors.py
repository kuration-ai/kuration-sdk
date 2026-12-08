"""Every in-page README link (`](#...)` or `href="#..."`) must name a heading GitHub renders."""
from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).parents[1]


def _github_slugs(markdown: str) -> set[str]:
    """Heading ids as GitHub assigns them, skipping `#` lines inside fenced code blocks."""
    slugs: set[str] = set()
    seen: dict[str, int] = {}
    in_fence = False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        match = None if in_fence else re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", line)
        if match is None:
            continue
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", match.group(1))  # keep link text only
        text = text.replace("`", "").strip().lower()
        slug = re.sub(r"[^\w\- ]", "", text).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        slugs.add(slug if count == 0 else f"{slug}-{count}")
    return slugs


def test_github_slugs_follow_github_rules():
    markdown = (
        "# A `code` [link](x)\n"
        "## Iv. Spatial coverage (general)\n"
        "```bash\n# not a heading\n```\n"
        "## A code link\n"
    )
    assert _github_slugs(markdown) == {
        "a-code-link", "iv-spatial-coverage-general", "a-code-link-1",
    }


def test_readme_in_page_links_resolve_to_headings():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(#([^)\s]+)\)", readme) + re.findall(r'href="#([^"]+)"', readme)
    assert targets, "expected the README to contain in-page links"
    missing = sorted(set(targets) - _github_slugs(readme))
    assert not missing, f"README.md links to anchors with no matching heading: {missing}"
