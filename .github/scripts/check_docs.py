"""Verify relative links in project guides and syntax of bundled notebooks."""

import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]


def links(source, text):
    for link in re.findall(r"\]\(([^)\n]+)\)", text):
        url = urlsplit(link)
        if url.scheme or not url.path:
            continue
        target = (source.parent / unquote(url.path)).resolve()
        if not target.is_relative_to(ROOT) or not target.exists():
            raise ValueError(f"{source.name} points to missing or external file {link!r}")


if __name__ == "__main__":
    documents = [
        *ROOT.glob("*.md"),
        *ROOT.glob("docs/*.md"),
        ROOT / "digitized/imperial/README.md",
        ROOT / "volve/README.md",
    ]
    for document in documents:
        links(document, document.read_text(encoding="utf-8"))
    for notebook in ROOT.glob("examples/*.ipynb"):
        for cell in json.loads(notebook.read_bytes())["cells"]:
            source = "".join(cell["source"])
            if cell["cell_type"] == "code":
                compile(source, notebook.name, "exec")
            elif cell["cell_type"] == "markdown":
                links(notebook, source)
    print("Local guide links and notebook syntax passed.")
