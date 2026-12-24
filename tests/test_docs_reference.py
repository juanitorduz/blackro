"""Keep the great-docs API reference in sync with the public package surface.

The `reference:` section of `great-docs.yml` is curated by hand. Every public function and class
defined in a package module must be listed there, and every listed name must still resolve.
"""

import importlib
import inspect
import pkgutil
from pathlib import Path

import yaml

import blackro

GREAT_DOCS_YML = Path(__file__).resolve().parent.parent / "great-docs.yml"


def _documented_names() -> set[str]:
    config = yaml.safe_load(GREAT_DOCS_YML.read_text(encoding="utf-8"))
    names: set[str] = set()
    for section in config.get("reference", []):
        for item in section.get("contents", []):
            names.add(item if isinstance(item, str) else item["name"])
    return names


def _public_api() -> set[str]:
    prefix = f"{blackro.__name__}."
    api: set[str] = set()
    for info in pkgutil.walk_packages(blackro.__path__, prefix=prefix):
        relative = info.name.removeprefix(prefix)
        if any(part.startswith("_") for part in relative.split(".")):
            continue
        module = importlib.import_module(info.name)
        for name, obj in inspect.getmembers(
            module, lambda o: inspect.isfunction(o) or inspect.isclass(o)
        ):
            if not name.startswith("_") and getattr(obj, "__module__", "") == info.name:
                api.add(f"{relative}.{name}")
    return api


def test_public_api_is_documented() -> None:
    missing = _public_api() - _documented_names()
    assert not missing, (
        f"Public API missing from great-docs.yml reference: {sorted(missing)}. "
        "Add each to the appropriate `reference:` section."
    )


def test_documented_names_resolve() -> None:
    unresolved: list[str] = []
    for qualified in sorted(_documented_names()):
        modname, _, attr = qualified.rpartition(".")
        try:
            module = importlib.import_module(f"blackro.{modname}")
        except ModuleNotFoundError:
            unresolved.append(qualified)
            continue
        if not hasattr(module, attr):
            unresolved.append(qualified)
    assert not unresolved, f"great-docs.yml references names that no longer exist: {unresolved}."
