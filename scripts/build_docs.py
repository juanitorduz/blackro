"""Build the documentation site, with a generated page and index card per example notebook.

The pages embed the stored outputs of the notebooks. They are staged in the gitignored
`docs/example_pages/` and removed after the build.

Usage:

```bash
python scripts/build_docs.py build      # generate, build, clean up
python scripts/build_docs.py preview    # same, but serve with live reload
```
"""

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "docs" / "examples"
# The `dir` of the Examples section in great-docs.yml. great-docs publishes every notebook in
# that directory as a page, except below a path that starts with an underscore.
PAGES_DIR = REPO_ROOT / "docs" / "example_pages"
NOTEBOOKS_DIR = "_src"
THUMBNAILS_DIR = "thumbnails"
# Notebook headings end with this suffix, which the page titles drop.
TITLE_SUFFIX = " with `blackro`"
# Tag of the cell whose figure is the thumbnail of the index card.
THUMBNAIL_TAG = "thumbnail"
COMMANDS = ("build", "preview")


def notebook_title(notebook: dict[str, Any]) -> str:
    """Read the page title from the first line of a notebook.

    Parameters
    ----------
    notebook
        The parsed notebook document.

    Returns
    -------
    str
        The level-1 heading without the trailing ``" with `blackro`"``.
    """
    heading = "".join(notebook["cells"][0]["source"]).splitlines()[0]
    return heading.removeprefix("# ").removesuffix(TITLE_SUFFIX)


def notebook_thumbnail(notebook: dict[str, Any]) -> bytes:
    """Read the figure of the cell that is tagged `thumbnail`.

    Parameters
    ----------
    notebook
        The parsed notebook document.

    Returns
    -------
    bytes
        The PNG file.

    Raises
    ------
    ValueError
        If no tagged cell has a PNG output.
    """
    for cell in notebook["cells"]:
        if THUMBNAIL_TAG in cell["metadata"].get("tags", []):
            for output in cell["outputs"]:
                if "image/png" in output.get("data", {}):
                    return base64.b64decode("".join(output["data"]["image/png"]))
    msg = f"no cell tagged {THUMBNAIL_TAG!r} has a figure"
    raise ValueError(msg)


def generate_pages() -> list[Path]:
    """Stage the notebooks and write a `.qmd` page for each.

    Returns
    -------
    list[pathlib.Path]
        The pages.

    Raises
    ------
    KeyError
        If a notebook has no `description` in its metadata.
    ValueError
        If a notebook has no thumbnail.
    """
    # A killed build can leave old pages behind.
    clean_pages()
    (PAGES_DIR / NOTEBOOKS_DIR).mkdir(parents=True)
    (PAGES_DIR / THUMBNAILS_DIR).mkdir()
    pages: list[Path] = []
    for path in sorted(EXAMPLES_DIR.glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        shutil.copy2(path, PAGES_DIR / NOTEBOOKS_DIR / path.name)
        thumbnail = f"{THUMBNAILS_DIR}/{path.stem}.png"
        (PAGES_DIR / thumbnail).write_bytes(notebook_thumbnail(notebook))
        page = PAGES_DIR / f"{path.stem}.qmd"
        # `notebook-view: false` stops Quarto from rendering a second copy of the notebook,
        # whose relative links would not resolve.
        page.write_text(
            f"""---
title: {json.dumps(notebook_title(notebook))}
description: {json.dumps(notebook["metadata"]["description"])}
image: {thumbnail}
notebook-view: false
---

{{{{< embed {NOTEBOOKS_DIR}/{path.name} echo=true >}}}}
""",
            encoding="utf-8",
        )
        pages.append(page)
    return pages


def clean_pages() -> None:
    """Delete the staging directory."""
    shutil.rmtree(PAGES_DIR, ignore_errors=True)


def main() -> int:
    """Generate the pages, run the requested great-docs command, then clean up.

    Returns
    -------
    int
        The exit code of the great-docs command.
    """
    command = sys.argv[1] if len(sys.argv) > 1 else "build"
    if command not in COMMANDS:
        print(f"usage: build_docs.py [{'|'.join(COMMANDS)}]", file=sys.stderr)
        return 2
    try:
        generate_pages()
        return subprocess.run(["great-docs", command], check=False).returncode  # noqa: S603, S607
    finally:
        clean_pages()


if __name__ == "__main__":
    raise SystemExit(main())
