"""Build the documentation site, generating the example pages on the fly.

Each notebook in `docs/examples/` is shown through a thin `.qmd` wrapper that embeds the stored
outputs of the notebook (no re-execution) from a transient `_src/` copy. The wrappers set
`notebook-view: false`, so Quarto renders no separate notebook preview pages under `_src/`.

great-docs 0.18.0 publishes every `.qmd`, `.md` and `.ipynb` file at any depth of a section's
`dir` as a page, except paths with a `_`- or `.`-prefixed component, so a wrapper next to its
notebook would give two pages per example. The wrappers, `_src/` and `thumbnails/` are therefore
staged in the gitignored `docs/example_pages/`, the `dir` of the Examples section in
`great-docs.yml`, and the section's `output: docs/examples` keeps the published URLs at
`docs/examples/<name>.html`.

The section index that great-docs generates renders pages as image cards when their front matter
carries `description` and `image` fields. Each wrapper therefore gets a card description (the
notebook's `metadata.description`, falling back to the first sentence of its intro paragraph) and
a thumbnail PNG extracted from the stored outputs of the notebook into a transient `thumbnails/`
subdirectory (the first figure of the cell tagged `thumbnail`, falling back to the first figure
in the notebook).

All of that is derived from the notebooks, so it is generated just before the build and removed
afterwards, even if the build fails. The notebooks themselves stay in `docs/examples/`.

The versioned site of the reference project is not ported yet and can be added from
`numpyro_forecast/scripts/build_docs.py` after the first release.

Usage:

```bash
python scripts/build_docs.py build      # generate, build, clean up
python scripts/build_docs.py preview    # same, but serve with live reload
```
"""

import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
# The committed notebooks; the build reads them and writes nothing here.
EXAMPLES_DIR = REPO_ROOT / "docs" / "examples"
# Build-time staging directory, the Examples section's `dir` in great-docs.yml:
# the wrappers, the notebook copies in `_src/` (the leading underscore stops
# great-docs publishing them as pages) and the card thumbnails in `thumbnails/`.
PAGES_DIR = REPO_ROOT / "docs" / "example_pages"
# Notebook headings follow "<Title> with `blackro`"; drop the suffix.
TITLE_SUFFIX = " with `blackro`"
# Cell tag marking the figure to use as the notebook's index-card thumbnail.
THUMBNAIL_TAG = "thumbnail"
COMMANDS = ("build", "preview")


def load_notebook(path: Path) -> dict[str, Any]:
    """Load the JSON document of a notebook.

    Parameters
    ----------
    path
        Path to the `.ipynb` file.

    Returns
    -------
    dict[str, Any]
        The parsed notebook document.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def notebook_title(notebook: dict[str, Any], path: Path) -> str:
    """Derive a page title from the first level-1 heading of a notebook.

    Parameters
    ----------
    notebook
        The parsed notebook document.
    path
        Path to the `.ipynb` file, used as a fallback title source.

    Returns
    -------
    str
        The first markdown `# ` heading without the trailing ``" with `blackro`"`` suffix, or a
        title derived from the file name when no heading is found.
    """
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        source = "".join(cell.get("source", []))
        for line in source.splitlines():
            if line.startswith("# "):
                return line[2:].strip().removesuffix(TITLE_SUFFIX)
    return path.stem.replace("_", " ").capitalize()


def _strip_markdown(text: str) -> str:
    """Reduce inline markdown to plain text for use in raw HTML.

    Parameters
    ----------
    text
        Markdown text.

    Returns
    -------
    str
        The text with links reduced to their label and emphasis and code markers removed
        (great-docs injects card descriptions into HTML unescaped).
    """
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text.replace("**", "").replace("`", "").replace("*", "")


def _intro_first_sentence(notebook: dict[str, Any]) -> str:
    """Extract the first sentence of the intro paragraph after the level-1 heading.

    Parameters
    ----------
    notebook
        The parsed notebook document.

    Returns
    -------
    str
        The first sentence of the first non-heading paragraph in the first markdown cell,
        stripped of inline markdown, or `""` if none exists.
    """
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "markdown":
            continue
        source = "".join(cell.get("source", []))
        for paragraph in re.split(r"\n\s*\n", source):
            paragraph = " ".join(paragraph.split())
            if not paragraph or paragraph.startswith("#"):
                continue
            sentence = re.split(r"(?<=[.!?])\s", _strip_markdown(paragraph), maxsplit=1)[0]
            return sentence.strip()
        return ""
    return ""


def notebook_description(notebook: dict[str, Any]) -> str:
    """Derive the index-card description for a notebook.

    Parameters
    ----------
    notebook
        The parsed notebook document.

    Returns
    -------
    str
        The notebook's `metadata.description` if set (plain text by convention: great-docs
        injects it into HTML unescaped), otherwise the first sentence of the intro paragraph, or
        `""` if neither exists.
    """
    description = notebook.get("metadata", {}).get("description", "")
    if description:
        return str(description).strip()
    return _intro_first_sentence(notebook)


def _cell_image(cell: dict[str, Any]) -> str | None:
    """Return the base64 payload of the first PNG output of a cell.

    Parameters
    ----------
    cell
        A notebook cell.

    Returns
    -------
    str | None
        The base64-encoded PNG (nbformat stores it as a string or a list of strings), or `None`
        if the cell has no PNG output.
    """
    for output in cell.get("outputs", []):
        png = output.get("data", {}).get("image/png")
        if png is not None:
            return "".join(png) if isinstance(png, list) else png
    return None


def extract_thumbnail(notebook: dict[str, Any], dest: Path) -> bool:
    """Write the thumbnail figure of a notebook to `dest`.

    Uses the first PNG output of the first cell tagged `thumbnail`, falling back to the first
    PNG output in the notebook.

    Parameters
    ----------
    notebook
        The parsed notebook document.
    dest
        Path of the PNG file to write.

    Returns
    -------
    bool
        `True` if a figure was found and written, `False` otherwise (the page then falls back to
        the plain link list of great-docs).
    """
    cells = [c for c in notebook.get("cells", []) if c.get("cell_type") == "code"]
    tagged = [c for c in cells if THUMBNAIL_TAG in c.get("metadata", {}).get("tags", [])]
    for cell in [*tagged, *cells]:
        payload = _cell_image(cell)
        if payload is not None:
            dest.write_bytes(base64.b64decode(payload))
            return True
    return False


def generate_pages() -> list[Path]:
    """Stage the notebooks and write a `.qmd` wrapper for each.

    The staging directory is emptied first, so a wrapper left by a hard-killed build cannot
    publish a second page.

    Returns
    -------
    list[pathlib.Path]
        The wrapper files that were created (`clean_pages()` removes the whole staging
        directory).
    """
    clean_pages()
    embed_dir = PAGES_DIR / "_src"
    thumbnails_dir = PAGES_DIR / "thumbnails"
    embed_dir.mkdir(parents=True)
    thumbnails_dir.mkdir()
    created: list[Path] = []
    for path in sorted(EXAMPLES_DIR.glob("*.ipynb")):
        notebook = load_notebook(path)
        shutil.copy2(path, embed_dir / path.name)
        front_matter = [
            f"title: {json.dumps(notebook_title(notebook, path))}",
            # Without this, the embed shortcode also renders a `_src/<name>-preview.html` copy
            # of the notebook one directory deeper, where the notebook's relative links to
            # other examples and to the reference do not resolve.
            "notebook-view: false",
        ]
        description = notebook_description(notebook)
        if description:
            front_matter.append(f"description: {json.dumps(description)}")
        if extract_thumbnail(notebook, thumbnails_dir / f"{path.stem}.png"):
            front_matter.append(f"image: thumbnails/{path.stem}.png")
        wrapper = PAGES_DIR / f"{path.stem}.qmd"
        wrapper.write_text(
            "---\n"
            + "\n".join(front_matter)
            + f"\n---\n\n{{{{< embed _src/{path.name} echo=true >}}}}\n",
            encoding="utf-8",
        )
        created.append(wrapper)
    return created


def clean_pages() -> None:
    """Delete the staging directory: the wrappers and the `_src` and `thumbnails` copies."""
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
    generate_pages()
    try:
        return subprocess.run(["great-docs", command], check=False).returncode  # noqa: S603, S607
    finally:
        clean_pages()


if __name__ == "__main__":
    raise SystemExit(main())
