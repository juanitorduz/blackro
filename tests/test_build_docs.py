import base64
import importlib
import json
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
            {"cell_type": "markdown", "metadata": {}, "source": ["# Toy with `blackro`\n", "Hi"]},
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
