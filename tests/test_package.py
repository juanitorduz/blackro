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
    private: list[str] = []
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("blackro"):
                private += [
                    f"{path.relative_to(ROOT)}:{node.lineno} {alias.name}"
                    for alias in node.names
                    if alias.name.startswith("_")
                ]
    assert not private, private


def test_every_module_imports() -> None:
    modules = [m.name for m in pkgutil.walk_packages(blackro.__path__, "blackro.")]
    assert {"blackro.mcmc", "blackro.names", "blackro.sgmcmc", "blackro.util"} <= set(modules)
    for name in modules:
        importlib.import_module(name)
