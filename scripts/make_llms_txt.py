"""Generate docs/llms.txt: a map of the documentation for coding assistants.

llms.txt (https://llmstxt.org) is a plain Markdown file at the site root that tells an LLM
what the project is and where the pages are. Each entry links to the page's raw Markdown
source on GitHub (smaller and cleaner for a model than the rendered HTML), grouped as in the
mkdocs.yml nav, with the page's first sentence as its description. MkDocs copies the file to
https://kuration-ai.github.io/kuration-sdk/llms.txt.

    python scripts/make_llms_txt.py          # rewrite docs/llms.txt
    python scripts/make_llms_txt.py --check  # exit 1 if docs/llms.txt is out of date
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "llms.txt"
RAW = "https://raw.githubusercontent.com/kuration-ai/kuration-sdk/main/"
SUMMARY = (
    "Kuration is a Python SDK (Python 3.11+, `pip install kuration-sdk`) that curates large "
    "Physical AI datasets (gameplay video, robot and sensor time series) into training-ready "
    "shards for world models. A chained `kuration.input(...)` pipeline windows the sources, "
    "measures per-window features, filters and samples them, and writes shards plus a "
    "`config.json` that rebuilds the same run. `kuration.gameplay` adds video operators: "
    "action-state consistency (optical flow per key press), collision detection and SLAM "
    "trajectory curation."
)
NOTES = [
    "The pipeline API (`from kuration import input`) is the default; prefer it in examples.",
    "The NumPy core has no required heavy dependencies; optional features need extras such as "
    "`kuration-sdk[parquet]`, `[methods]`, `[video]`, `[gameplay]`, `[torch]`, `[s3]`. "
    "`pipeline.explain()` names the extras a planned run needs.",
    "Runs are deterministic for a given seed and package versions.",
]
# Pages whose first sentence does not describe the page (it opens with a side note or a list).
DESCRIPTIONS = {
    "schema.md": "`SchemaSpec`: the fields, kinds and media columns a dataset declares, which the "
                 "metric DSL validates against.",
    "dsl.md": "The metric DSL: a closed JSON grammar (source, map, filter, reduce, scope) "
              "compiled against the schema into per-window metrics.",
    "strategies.md": "What a pipeline compiles to: the strategy JSON stored in `config.json` "
                     "(metrics, bin axes, selection method) and replayed from disk.",
    "output.md": "Output layer: `OutputSpec`, encoders, shard containers (npz, parquet, hdf5, "
                 "json), manifests, checksums and verification.",
    "domains.md": "How the dataset-agnostic core is separated from the shipped domain modules "
                  "(`kuration.gameplay`, `kuration.selection`).",
}
INCLUDE = re.compile(r'^--8<--\s+"([^"]+)"\s*$')
NAV_ITEM = re.compile(r"^(?P<indent>\s*)- (?P<title>[^:]+):(?: (?P<page>\S+\.md))?\s*$")


def nav_sections(mkdocs: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """[(section, [(title, page.md), ...]), ...] from the mkdocs.yml nav block."""
    block = mkdocs.split("\nnav:\n", 1)[1].split("\n\n", 1)[0]
    sections: list[tuple[str, list[tuple[str, str]]]] = []
    for line in block.splitlines():
        match = NAV_ITEM.match(line)
        if not match:
            continue
        title, page = match["title"].strip(), match["page"]
        if page is None:
            sections.append((title, []))
        elif len(match["indent"]) <= 2:
            sections.append((title, [(title, page)]))
        else:
            sections[-1][1].append((title, page))
    return sections


def first_sentence(markdown: str) -> str:
    """The first sentence of the first prose paragraph, Markdown links reduced to their text."""
    for paragraph in re.split(r"\n\s*\n", markdown):
        text = paragraph.strip()
        if not text or text.startswith(("#", "```", "|", "<", "!", "-", "*", ">", "1.")):
            continue
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", " ".join(text.split()))
        sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
        return sentence if len(sentence) <= 220 else sentence[:217].rstrip() + "..."
    return ""


def render() -> str:
    lines = ["# Kuration SDK", "", f"> {SUMMARY}", ""]
    lines += [f"- {note}" for note in NOTES]
    sections = nav_sections((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    for section, pages in sections:
        lines += ["", f"## {section}", ""]
        for title, page in pages:
            source = (ROOT / "docs" / page).read_text(encoding="utf-8")
            include = INCLUDE.match(source.strip())
            if include:  # a docs page that only includes a repository file: link that file
                path = include[1]
                description = first_sentence((ROOT / path).read_text(encoding="utf-8"))
            else:
                path = f"docs/{page}"
                description = DESCRIPTIONS.get(page) or first_sentence(source)
            entry = f"- [{title}]({RAW}{path})"
            lines.append(f"{entry}: {description}" if description else entry)
    lines += [
        "", "## Examples", "",
        f"- [Examples catalogue]({RAW}examples/README.md): runnable scripts and notebooks, "
        "synthetic and public-data.",
        f"- [Quick start script]({RAW}examples/quickstart.py): the tested first run.",
        "", "## Optional", "",
        f"- [README]({RAW}README.md): project landing page.",
        f"- [Design thesis]({RAW}DESIGN.md): progressive disclosure and the extension ladder.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    text = render()
    if "--check" in sys.argv[1:]:
        if TARGET.read_text(encoding="utf-8") != text:
            print("docs/llms.txt is out of date: run python scripts/make_llms_txt.py")
            return 1
        return 0
    TARGET.write_text(text, encoding="utf-8")
    print(TARGET)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
