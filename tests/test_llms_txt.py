"""docs/llms.txt (the documentation map for coding assistants) stays generated and complete."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = "https://raw.githubusercontent.com/kuration-ai/kuration-sdk/main/"


def _generator():
    spec = importlib.util.spec_from_file_location("make_llms_txt",
                                                  ROOT / "scripts" / "make_llms_txt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_llms_txt_is_up_to_date_with_the_docs_nav():
    committed = (ROOT / "docs" / "llms.txt").read_text(encoding="utf-8")
    assert committed == _generator().render(), "run: python scripts/make_llms_txt.py"


def test_llms_txt_follows_the_format_and_links_resolve_to_repository_files():
    text = (ROOT / "docs" / "llms.txt").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "# Kuration SDK" and lines[2].startswith("> ")
    links = re.findall(r"\]\((https?://[^)]+)\)", text)
    assert links and all(link.startswith(RAW) for link in links)
    missing = [link for link in links if not (ROOT / link[len(RAW):]).is_file()]
    assert not missing, missing
    # Every page in the docs nav is listed (directly or through the file it includes).
    nav = _generator().nav_sections((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    titles = {title for _, pages in nav for title, _ in pages}
    assert titles and all(f"- [{title}](" in text for title in titles)
