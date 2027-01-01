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
import base64
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
# Stands in for the figure that a notebook stores as base64 text. The script copies the bytes
# without reading them, so they do not have to be an image.
FIGURE = b"figure"


@pytest.fixture
def build_docs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    module = importlib.import_module("build_docs")
    monkeypatch.setattr(module, "EXAMPLES_DIR", tmp_path / "examples")
    monkeypatch.setattr(module, "PAGES_DIR", tmp_path / "pages")
    module.EXAMPLES_DIR.mkdir()
    return module


def write_notebook(build_docs, tag):
    figure = {"data": {"image/png": base64.b64encode(FIGURE).decode()}}
    notebook = {
        "metadata": {"description": 'A "quoted" card.'},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Toy with BlackRo\n", "Hi"]},
            {"cell_type": "code", "metadata": {"tags": [tag]}, "outputs": [{}, figure]},
        ],
    }
    (build_docs.EXAMPLES_DIR / "toy.ipynb").write_text(json.dumps(notebook))


def test_a_notebook_becomes_a_page_with_a_card(build_docs):
    write_notebook(build_docs, tag="thumbnail")
    [page] = build_docs.generate_pages()
    _, front_matter, body = page.read_text().split("---\n")
    assert yaml.safe_load(front_matter) == {
        "title": "Toy",
        "description": 'A "quoted" card.',
        "image": "thumbnails/toy.png",
        "notebook-view": False,
    }
    assert body.strip() == "{{< embed _src/toy.ipynb echo=true >}}"
    assert (page.parent / "thumbnails" / "toy.png").read_bytes() == FIGURE
    assert (page.parent / "_src" / "toy.ipynb").exists()
    build_docs.clean_pages()
    assert not page.parent.exists()


def test_a_notebook_without_a_thumbnail_fails_the_build(build_docs):
    write_notebook(build_docs, tag="other")
    with pytest.raises(ValueError, match="thumbnail"):
        build_docs.generate_pages()


@pytest.fixture
def great_docs(build_docs, tmp_path, monkeypatch):
    """Stand in for git and great-docs, and return the configs of the builds, which fail."""
    config = tmp_path / "great-docs.yml"
    config.write_text("display_name: BlackRo\n")
    monkeypatch.setattr(build_docs, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(build_docs, "CONFIG_PATH", config)
    monkeypatch.setattr(build_docs, "VERSIONS_CONFIG_PATH", tmp_path / "versions.yml")
    configs = []

    def run(command, **_):
        if command[0] == "git":
            # The newest release is not the last one in the order of the letters.
            return subprocess.CompletedProcess(command, 0, stdout="0.10.0\n0.9.0\nv1.0.0\n")
        if command[1] == "api-snapshot":
            output = Path(command[command.index("--output") + 1])
            output.parent.mkdir(parents=True)
            symbols = {name: {} for name in ("mcmc.nuts", "vi.VI", "vi.VI.run")}
            output.write_text(json.dumps({"symbols": symbols}))
            return subprocess.CompletedProcess(command, 0)
        used = Path(command[3]) if "--config" in command else config
        configs.append(yaml.safe_load(used.read_text()))
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", run)
    return configs


def test_the_newest_release_is_the_site_root_of_a_build(
    build_docs, great_docs, tmp_path, monkeypatch
):
    monkeypatch.setattr(sys, "argv", ["build_docs.py", "build"])
    assert build_docs.main() == 1
    [config] = great_docs
    dev, release = config.pop("versions")
    assert config == {"display_name": "BlackRo"}
    assert dev == {"tag": "dev", "prerelease": True}
    assert (release["tag"], release["latest"]) == ("0.10.0", True)
    # A member has no page, and great-docs writes a page for every symbol of the snapshot.
    snapshot = json.loads((tmp_path / release["api_snapshot"]).read_text())
    assert list(snapshot["symbols"]) == ["mcmc.nuts", "vi.VI"]
    assert not build_docs.VERSIONS_CONFIG_PATH.exists()


def test_an_unversioned_build_shows_the_checkout_alone(build_docs, great_docs, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_docs.py", "build", "--unversioned"])
    build_docs.main()
    assert great_docs == [{"display_name": "BlackRo"}]


def test_a_release_page_that_the_checkout_lacks_fails_the_build(build_docs, tmp_path, monkeypatch):
    monkeypatch.setattr(build_docs, "SITE_DIR", tmp_path)
    release, dev = tmp_path / "reference", tmp_path / "v" / "dev" / "reference"
    release.mkdir()
    dev.mkdir(parents=True)

    for page in (release / "index.html", release / "vi.VI.run.html", dev / "index.html"):
        page.touch()

    with pytest.raises(RuntimeError, match=r"vi\.VI\.run"):
        build_docs.finish_versions()
