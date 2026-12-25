"""Smoke tests for the package: metadata, public surface, and the hard requirements."""

import ast
import importlib
import inspect
import pkgutil
import re
from importlib.metadata import requires
from pathlib import Path

import blackjax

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


ENTRIES = {
    "nuts",
    "hmc",
    "mclmc",
    "adjusted_mclmc",
    "adjusted_mclmc_dynamic",
    "mhmc",
    "dhmc",
    "dmhmc",
    "rmhmc",
    "ghmc",
    "mala",
    "barker",
    "rmh",
    "irmh",
    "additive_step_random_walk",
    "slice_sampling",
    "coordinate_slice",
    "gist_step_size",
    "gist_trajectory_length",
    "elliptical_slice",
    "mgrad_gaussian",
    "laplace_hmc",
    "laplace_mhmc",
    "laplace_dhmc",
    "laplace_dmhmc",
    "sgld",
    "sghmc",
    "sgnht",
    "csgld",
    "meanfield_vi",
    "fullrank_vi",
    "pathfinder",
    "multipathfinder",
    "svgd",
    "tempered_smc",
    "adaptive_tempered_smc",
    "persistent_sampling_smc",
    "adaptive_persistent_sampling_smc",
    "inner_kernel_tuning",
    "pretuning",
    "nss",
    "nsswig",
}
WITHOUT_AN_ENTRY = {
    "orbital_hmc": "its orbit weights are NaN where exp of the log density underflows",
    "schrodinger_follmer": "its draws are too wide on a posterior that is not of unit scale",
    "partial_posteriors_smc": "its evidence and weights are wrong in blackjax 1.7",
}
WRAPPED_IN_ADAPTATION = {
    "mclmc_find_L_and_step_size": "mclmc_adaptation",
    "adjusted_mclmc_find_L_and_step_size": "adjusted_mclmc_adaptation",
    "chees_adaptation": "chees_adaptation",
}
SAME_OBJECT_AS_AN_ENTRY = {
    "multinomial_hmc": "mhmc",
    "dynamic_hmc": "dhmc",
    "barker_proposal": "barker",
}
CONSTRUCTOR_OF_AN_ENTRY = {
    "rmh_as_top_level_api": "rmh",
    "irmh_as_top_level_api": "irmh",
    "normal_random_walk": "additive_step_random_walk",
}
NOT_ALGORITHMS = {
    "window_adaptation",
    "window_adaptation_low_rank",
    "staged_adaptation",
    "pathfinder_adaptation",
    "meads_adaptation",
    "mclmc_lrd_warmup",
    "ess",
    "rhat",
    "ess_bulk",
    "ess_tail",
    "pareto_khat",
    "dual_averaging",
    "lbfgs",
    "progress_bar",
    "SamplingAlgorithm",
    "VIAlgorithm",
    "__version__",
    "GenerateSamplingAPI",
    "GenerateVariationalAPI",
    "GeneratePathfinderAPI",
    "generate_top_level_api_from",
    "hmc_family",
    "smc_family",
    "ns_family",
    "Callable",
}
TYPES_AND_TOOLS = {
    "BlackJAXKernel",
    "KernelState",
    "VI",
    "VIResult",
    "SMC",
    "SMCResult",
    "NS",
    "NSResult",
    "keyed_minibatch",
    "prior_and_likelihood",
    "inference_adapter",
    "__version__",
}


def test_every_blackjax_name_has_an_entry_or_a_reason() -> None:
    public = {
        name
        for name in dir(blackjax)
        if not name.startswith("_") and not inspect.ismodule(getattr(blackjax, name))
    }
    names = set(blackjax.__all__) | public
    other_names = [set(SAME_OBJECT_AS_AN_ENTRY), set(CONSTRUCTOR_OF_AN_ENTRY)]
    groups = [ENTRIES, set(WITHOUT_AN_ENTRY), set(WRAPPED_IN_ADAPTATION), NOT_ALGORITHMS]
    assert sorted(name for group in groups + other_names for name in group) == sorted(names)
    for name in ENTRIES:
        assert inspect.isfunction(getattr(blackro, name)), name
    for alias, name in SAME_OBJECT_AS_AN_ENTRY.items():
        assert getattr(blackjax, alias) is getattr(blackjax, name), alias
    for alias in ("rmh", "irmh"):
        constructor = getattr(blackjax, f"{alias}_as_top_level_api")
        assert constructor is getattr(blackjax, alias).differentiable
    assert set(CONSTRUCTOR_OF_AN_ENTRY.values()) <= ENTRIES
    assert not set(WITHOUT_AN_ENTRY) & set(dir(blackro))
    assert all(hasattr(blackro, wrapper) for wrapper in WRAPPED_IN_ADAPTATION.values())


def test_all_matches_the_public_names() -> None:
    wrappers = set(WRAPPED_IN_ADAPTATION.values()) | {"adjusted_mclmc_dynamic_adaptation"}
    assert set(blackro.__all__) == ENTRIES | wrappers | TYPES_AND_TOOLS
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
