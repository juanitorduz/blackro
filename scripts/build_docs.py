#   Copyright 2026 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Build the documentation site, with a generated page and index card per example notebook.

The pages embed the stored outputs of the notebooks. They are staged in the gitignored
`docs/example_pages/` and removed after the build.

The site has two versions: the newest release tag is the site root, and this checkout is
`/v/dev/`. Both render from this checkout, and the API reference of the release keeps only
the pages of the symbols that the tag has. The script builds from a copy of `great-docs.yml`
with a `versions:` block, the gitignored `great-docs.versions.yml`. With `--unversioned` the
site is this checkout alone, which is what a PR preview shows.

Usage:

```bash
python scripts/build_docs.py build                  # generate, build, clean up
python scripts/build_docs.py build --unversioned    # same, for this checkout alone
python scripts/build_docs.py preview                # same, but serve with live reload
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
EXAMPLES_DIR = REPO_ROOT / "docs" / "examples"
# The `dir` of the Examples section in great-docs.yml. great-docs publishes every notebook in
# that directory as a page, except below a path that starts with an underscore.
PAGES_DIR = REPO_ROOT / "docs" / "example_pages"
NOTEBOOKS_DIR = "_src"
THUMBNAILS_DIR = "thumbnails"
# Notebook headings end with this suffix, which the page titles drop.
TITLE_SUFFIX = " with BlackRo"
# Tag of the cell whose figure is the thumbnail of the index card.
THUMBNAIL_TAG = "thumbnail"
COMMANDS = ("build", "preview")
UNVERSIONED = "--unversioned"
CONFIG_PATH = REPO_ROOT / "great-docs.yml"
# great-docs lays out the build from the directory of its configuration file.
VERSIONS_CONFIG_PATH = REPO_ROOT / "great-docs.versions.yml"
SITE_DIR = REPO_ROOT / "great-docs" / "_site"
# great-docs reads the snapshot of a release from a path relative to the repository root.
SNAPSHOT = ".great-docs-cache/api-snapshots/{tag}.json"
# A release tag is the bare version, as the release workflow requires.
RELEASE_TAG = re.compile(r"\d+\.\d+\.\d+")
# great-docs writes these pages with the target `/`, which on GitHub Pages is another site.
ALIASES = ("latest", "stable")
REDIRECT = """<!DOCTYPE html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=../../">
<title>BlackRo</title>
<a href="../../">Latest release</a>
"""


def notebook_title(notebook: dict[str, Any]) -> str:
    """Read the page title from the first line of a notebook.

    Parameters
    ----------
    notebook
        The parsed notebook document.

    Returns
    -------
    str
        The level-1 heading without the trailing `" with BlackRo"`.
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


def newest_release(tags: list[str]) -> str | None:
    """Pick the newest release tag.

    Parameters
    ----------
    tags
        Tag names. A tag that is not `MAJOR.MINOR.PATCH` is not a release.

    Returns
    -------
    str | None
        The tag with the highest version number, or `None` without a release tag.
    """
    releases = [tag for tag in tags if RELEASE_TAG.fullmatch(tag)]
    return max(releases, key=lambda tag: tuple(map(int, tag.split("."))), default=None)


def release_versions(tag: str) -> str:
    """Write the API snapshot of a release and the `versions:` block that points to it.

    great-docs reads the package at the tag without an import. For the release it keeps
    the reference pages whose names are in the snapshot, and it writes an empty page for
    every other name in it. A member of a class has no page of its own
    (`members_on_same_page` in `great-docs.yml`), so the snapshot drops the members.

    Parameters
    ----------
    tag
        The release tag.

    Returns
    -------
    str
        The YAML block for the end of the configuration: this checkout as `dev`, then the
        release as the latest version.

    Raises
    ------
    subprocess.CalledProcessError
        If great-docs cannot read the package at the tag.
    """
    relative = SNAPSHOT.format(tag=tag)
    path = REPO_ROOT / relative
    # shortcut: an entry that is imported from another package is not in a snapshot without
    # an import, import the tag as numpyro_forecast does when the reference lists one.
    subprocess.run(  # noqa: S603
        ["great-docs", "api-snapshot", tag, "--output", str(path), "--force"],  # noqa: S607
        check=True,
    )
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    symbols = snapshot["symbols"]
    snapshot["symbols"] = {
        name: symbol for name, symbol in symbols.items() if name.rpartition(".")[0] not in symbols
    }
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    return f"""
versions:
  - {{tag: dev, prerelease: true}}
  - {{tag: "{tag}", latest: true, api_snapshot: {relative}}}
"""


def finish_versions() -> None:
    """Check the reference of the release in the built site and repair the alias pages.

    Raises
    ------
    RuntimeError
        If the release has no reference page, or has one that this checkout does not have.
        Both versions render from this checkout, so in both cases great-docs did not use the
        snapshot as this script expects.
    """
    release = {page.name for page in (SITE_DIR / "reference").glob("*.html")}
    dev = {page.name for page in (SITE_DIR / "v" / "dev" / "reference").glob("*.html")}
    # The index page alone is an empty reference.
    if len(release) < 2 or not release <= dev:
        msg = (
            f"the release has {len(release)} reference pages, "
            f"and this checkout does not have {sorted(release - dev)}"
        )
        raise RuntimeError(msg)
    for alias in ALIASES:
        (SITE_DIR / "v" / alias / "index.html").write_text(REDIRECT, encoding="utf-8")


def main() -> int:
    """Generate the pages, run the requested great-docs command, then clean up.

    Returns
    -------
    int
        The exit code of the great-docs command.
    """
    arguments = [argument for argument in sys.argv[1:] if argument != UNVERSIONED]
    command = arguments[0] if arguments else "build"
    if command not in COMMANDS:
        print(f"usage: build_docs.py [{'|'.join(COMMANDS)}] [{UNVERSIONED}]", file=sys.stderr)
        return 2
    great_docs = ["great-docs", command]
    tag = None
    try:
        generate_pages()
        if UNVERSIONED not in sys.argv:
            tags = subprocess.run(
                ["git", "tag", "--list"],  # noqa: S607
                capture_output=True,
                text=True,
                check=True,
            )
            tag = newest_release(tags.stdout.split())
        # Without a release tag, as in a fork, the site is this checkout alone.
        print(f"Release at the site root: {tag}", flush=True)
        if tag is not None:
            config = CONFIG_PATH.read_text(encoding="utf-8")
            VERSIONS_CONFIG_PATH.write_text(config + release_versions(tag), encoding="utf-8")
            great_docs += ["--config", str(VERSIONS_CONFIG_PATH)]
        code = subprocess.run(great_docs, check=False).returncode  # noqa: S603
        if code == 0 and tag is not None and command == "build":
            finish_versions()
        return code
    finally:
        clean_pages()
        VERSIONS_CONFIG_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
