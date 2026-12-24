"""Tests for the example-page helpers in `scripts/build_docs.py`."""

import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "scripts" / "build_docs.py"
_EXAMPLES = sorted((_ROOT / "docs" / "examples").glob("*.ipynb"))

_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQAB"
    "h6FO1AAAAABJRU5ErkJggg=="
)
_PNG_B64 = base64.b64encode(_PNG_BYTES).decode("ascii")


@pytest.fixture(scope="module")
def build_docs() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_docs", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_docs"] = module
    spec.loader.exec_module(module)
    return module


def _markdown_cell(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [source]}


def _code_cell(png: str | list[str] | None, tags: list[str] | None = None) -> dict[str, Any]:
    outputs = [] if png is None else [{"output_type": "display_data", "data": {"image/png": png}}]
    return {
        "cell_type": "code",
        "metadata": {"tags": tags} if tags is not None else {},
        "source": [],
        "outputs": outputs,
    }


def _png_size(png: bytes) -> tuple[int, int]:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


class TestNotebookTitle:
    def test_suffix_is_removed(self, build_docs: ModuleType) -> None:
        notebook = {"cells": [_code_cell(None), _markdown_cell("# NUTS with `blackro`\n\nText.")]}
        assert build_docs.notebook_title(notebook, Path("nuts.ipynb")) == "NUTS"

    def test_fallback_to_file_name(self, build_docs: ModuleType) -> None:
        notebook = {"cells": [_markdown_cell("## Not a title")]}
        assert build_docs.notebook_title(notebook, Path("eight_schools.ipynb")) == "Eight schools"


class TestNotebookDescription:
    def test_metadata_key_wins(self, build_docs: ModuleType) -> None:
        notebook = {
            "metadata": {"description": "Hand-written card copy."},
            "cells": [_markdown_cell("# Title\n\nIntro sentence. More text.")],
        }
        assert build_docs.notebook_description(notebook) == "Hand-written card copy."

    def test_fallback_extracts_intro_first_sentence(self, build_docs: ModuleType) -> None:
        source = (
            "# Title with `blackro`\n\n"
            "This ports [**a blog post**](https://example.com) to `blackro`. Second sentence."
        )
        notebook = {"metadata": {}, "cells": [_markdown_cell(source)]}
        assert build_docs.notebook_description(notebook) == "This ports a blog post to blackro."

    def test_empty_when_no_intro(self, build_docs: ModuleType) -> None:
        notebook = {"metadata": {}, "cells": [_markdown_cell("# Title only")]}
        assert build_docs.notebook_description(notebook) == ""


class TestExtractThumbnail:
    def test_tagged_cell_wins_over_first_image(
        self, build_docs: ModuleType, tmp_path: Path
    ) -> None:
        tagged_png = base64.b64encode(b"tagged-figure").decode("ascii")
        notebook = {
            "metadata": {},
            "cells": [_code_cell(_PNG_B64), _code_cell(tagged_png, tags=["thumbnail"])],
        }
        dest = tmp_path / "thumb.png"
        assert build_docs.extract_thumbnail(notebook, dest)
        assert dest.read_bytes() == b"tagged-figure"

    def test_fallback_to_first_image(self, build_docs: ModuleType, tmp_path: Path) -> None:
        notebook = {
            "metadata": {},
            "cells": [_code_cell(None), _code_cell(_PNG_B64), _code_cell(_PNG_B64)],
        }
        dest = tmp_path / "thumb.png"
        assert build_docs.extract_thumbnail(notebook, dest)
        assert dest.read_bytes() == _PNG_BYTES

    def test_list_payload_is_joined(self, build_docs: ModuleType, tmp_path: Path) -> None:
        mid = len(_PNG_B64) // 2
        notebook = {"metadata": {}, "cells": [_code_cell([_PNG_B64[:mid], _PNG_B64[mid:]])]}
        dest = tmp_path / "thumb.png"
        assert build_docs.extract_thumbnail(notebook, dest)
        assert dest.read_bytes() == _PNG_BYTES

    def test_nothing_written_without_figures(self, build_docs: ModuleType, tmp_path: Path) -> None:
        notebook = {"metadata": {}, "cells": [_code_cell(None), _markdown_cell("text")]}
        dest = tmp_path / "thumb.png"
        assert not build_docs.extract_thumbnail(notebook, dest)
        assert not dest.exists()


def test_generate_and_clean_pages(
    build_docs: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    examples = tmp_path / "examples"
    pages = tmp_path / "example_pages"
    examples.mkdir()
    pages.mkdir()
    (pages / "old.qmd").write_text("---\ntitle: Old\n---\n")
    monkeypatch.setattr(build_docs, "EXAMPLES_DIR", examples)
    monkeypatch.setattr(build_docs, "PAGES_DIR", pages)
    notebook = {
        "metadata": {"description": 'A "quoted" card.'},
        "cells": [_markdown_cell("# Toy with `blackro`"), _code_cell(_PNG_B64)],
    }
    (examples / "toy.ipynb").write_text(json.dumps(notebook))
    (examples / "bare.ipynb").write_text(json.dumps({"metadata": {}, "cells": []}))

    created = build_docs.generate_pages()

    assert created == [pages / "bare.qmd", pages / "toy.qmd"]
    assert sorted(path.name for path in pages.glob("*.qmd")) == ["bare.qmd", "toy.qmd"]
    text = (pages / "toy.qmd").read_text()
    assert yaml.safe_load(text.split("---\n")[1]) == {
        "title": "Toy",
        "notebook-view": False,
        "description": 'A "quoted" card.',
        "image": "thumbnails/toy.png",
    }
    assert "{{< embed _src/toy.ipynb echo=true >}}" in text
    assert (pages / "thumbnails" / "toy.png").read_bytes() == _PNG_BYTES
    assert (pages / "_src" / "toy.ipynb").exists()
    assert yaml.safe_load((pages / "bare.qmd").read_text().split("---\n")[1]) == {
        "title": "Bare",
        "notebook-view": False,
    }
    assert sorted(path.name for path in examples.iterdir()) == ["bare.ipynb", "toy.ipynb"]

    build_docs.clean_pages()
    assert not pages.exists()
    build_docs.clean_pages()


@pytest.mark.skipif(not _EXAMPLES, reason="docs/examples/ has no notebook yet")
@pytest.mark.parametrize("path", _EXAMPLES, ids=[path.stem for path in _EXAMPLES])
def test_committed_notebooks_have_card_metadata(
    build_docs: ModuleType, tmp_path: Path, path: Path
) -> None:
    notebook = build_docs.load_notebook(path)
    assert notebook["metadata"].get("description"), f"{path.name} has no description metadata"
    tagged = [
        cell
        for cell in notebook["cells"]
        if build_docs.THUMBNAIL_TAG in cell.get("metadata", {}).get("tags", [])
    ]
    assert tagged, f"{path.name} has no cell tagged thumbnail"
    dest = tmp_path / f"{path.stem}.png"
    assert build_docs.extract_thumbnail({"cells": tagged}, dest), (
        f"{path.name}: the thumbnail cell has no PNG output"
    )
    width, height = _png_size(dest.read_bytes())
    assert 1.3 <= width / height <= 2.5, f"{path.name}: thumbnail is {width}x{height}"
