"""Smoke tests for the package: metadata, public surface, and the hard requirements."""

import ast
import importlib
import pkgutil
import re
from importlib.metadata import requires
from pathlib import Path

import blackro

ROOT = Path(__file__).resolve().parent.parent
SOURCES = sorted([*(ROOT / "blackro").rglob("*.py"), *(ROOT / "scripts").rglob("*.py")])


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def private_package_imports(source: str) -> list[str]:
    """Return one line per import of a private `blackro` name in `source`.

    A name is private when it, or a module on its dotted path, starts with an underscore.
    Relative imports always resolve inside the package.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and module.split(".")[0] != "blackro":
                continue
            names = [alias.name for alias in node.names]
            if any(map(_is_private, [*module.split("."), *names])):
                found.append(f"{node.lineno}: from {'.' * node.level}{module} import {names}")
        elif isinstance(node, ast.Import):
            found += [
                f"{node.lineno}: import {alias.name}"
                for alias in node.names
                if alias.name.split(".")[0] == "blackro"
                and any(map(_is_private, alias.name.split(".")))
            ]
    return found


def test_the_guards_scan_the_package() -> None:
    names = {path.relative_to(ROOT).as_posix() for path in SOURCES}
    assert {"blackro/mcmc.py", "blackro/names.py", "scripts/build_docs.py"} <= names


def test_version() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", blackro.__version__)


def test_all_matches_the_public_names() -> None:
    assert set(blackro.__all__) == {
        "MCLMC",
        "NUTS",
        "BlackJAXKernel",
        "KernelState",
        "__version__",
        "keyed_minibatch",
        "mclmc_adaptation",
        "minibatch_model",
        "prior_and_likelihood",
    }
    assert all(hasattr(blackro, name) for name in blackro.__all__)


def test_the_package_depends_on_blackjax_and_numpyro_only() -> None:
    base = [r for r in requires("blackro") or [] if "extra ==" not in r]
    assert sorted(re.split(r"[<>=!~ ]", r, maxsplit=1)[0] for r in base) == ["blackjax", "numpyro"]


def test_the_package_ships_its_type_hints() -> None:
    assert (Path(blackro.__file__).parent / "py.typed").exists()


def test_every_function_has_complete_type_hints() -> None:
    missing: list[str] = []
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            arguments += [a for a in (node.args.vararg, node.args.kwarg) if a is not None]
            untyped = [a.arg for a in arguments if a.annotation is None and a.arg != "self"]
            if untyped or node.returns is None:
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name} {untyped}")
    assert not missing, missing


def test_no_module_imports_a_private_name_of_another_module() -> None:
    private = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in SOURCES
        for line in private_package_imports(path.read_text(encoding="utf-8"))
    ]
    assert not private, private


def test_the_private_import_guard_finds_every_form() -> None:
    forms = [
        "from blackro.mcmc import _read",
        "from .mcmc import _read",
        "from blackro._private import helper",
        "from . import _private",
        "import blackro._private",
    ]
    assert all(private_package_imports(form) for form in forms)
    allowed = ["from blackro.mcmc import KernelState", "from blackro import __version__"]
    assert not any(private_package_imports(form) for form in allowed)
    assert not private_package_imports("from numpyro.infer.util import _guess_max_plate_nesting")


def test_every_module_imports() -> None:
    modules = [m.name for m in pkgutil.walk_packages(blackro.__path__, "blackro.")]
    assert {"blackro.mcmc", "blackro.names", "blackro.sgmcmc", "blackro.util"} <= set(modules)
    for name in modules:
        importlib.import_module(name)
