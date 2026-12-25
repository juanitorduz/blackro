"""Tests of `blackro.names`: the values, their targets, and the no-literal guard."""

import ast
from pathlib import Path

import blackjax
import pytest
from blackjax.mcmc.mclmc import MCLMCInfo
from blackjax.mcmc.nuts import NUTSInfo

from blackro import KernelState, names
from blackro.names import Field, Info, Parameter, SiteType, State

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_LITERALS: dict[str, frozenset[str]] = {
    "blackro/mcmc.py": frozenset({"default"}),
}
"""Literals that equal a `names` value but are not that name, per file relative to the root.

An entry exempts every occurrence of the value in that file. Prefer a rewrite that leaves no
bare constant, and give the reason for every entry here.

- `blackro/mcmc.py`, `"default"`: the default of the public parameter `adaptation` and its
  `Literal` type, which a reader of the signature must see. The comparison uses `names.DEFAULT`.
"""


def test_values_are_plain_strings_that_never_change() -> None:
    assert (Field.Z, Field.DIVERGING) == ("z", "diverging")
    assert Field.POTENTIAL_ENERGY == "potential_energy"
    assert (Field.ENERGY, Field.NUM_STEPS) == ("energy", "num_steps")
    assert (Field.ACCEPT_PROB, Field.ADAPT_STATE) == ("accept_prob", "adapt_state")
    assert (SiteType.SAMPLE, SiteType.PLATE) == ("sample", "plate")
    assert (SiteType.PARAM, SiteType.MUTABLE) == ("param", "mutable")
    assert type(Field.Z) is str
    assert names.POSTPROCESS_SEED == 0
    assert (names.DEFAULT, names.SAMPLE_DIM) == ("default", "sample")
    assert (Parameter.STEP_SIZE, Parameter.L) == ("step_size", "L")


def test_every_field_is_an_attribute_of_the_kernel_state() -> None:
    fields = {v for k, v in vars(Field).items() if not k.startswith("_")}
    assert fields <= set(dir(KernelState))


def test_blackjax_still_has_the_names_the_package_reads() -> None:
    assert {Info.IS_DIVERGENT, Info.ENERGY, Info.NUM_INTEGRATION_STEPS} <= set(NUTSInfo._fields)
    assert Info.ACCEPTANCE_RATE in NUTSInfo._fields
    assert Info.NONANS in MCLMCInfo._fields
    state = blackjax.nuts.init({"x": 0.0}, lambda z: -(z["x"] ** 2))
    assert {State.POSITION, State.LOGDENSITY} <= set(state._fields)


def _library_names() -> set[str]:
    values: set[str] = set()
    for key, value in vars(names).items():
        if key.startswith("_"):
            continue
        if isinstance(value, str):
            values.add(value)
        elif isinstance(value, type) and value.__module__ == names.__name__:
            values.update(v for k, v in vars(value).items() if not k.startswith("_"))
    return values


def test_library_names_track_the_names_module(monkeypatch: pytest.MonkeyPatch) -> None:
    inside = type("Inside", (), {"__module__": names.__name__, "VALUE": "inside_value"})
    outside = type("Outside", (), {"VALUE": "outside_value"})
    monkeypatch.setattr(names, "Inside", inside, raising=False)
    monkeypatch.setattr(names, "CONSTANT", "constant_value", raising=False)
    monkeypatch.setattr(names, "_PRIVATE", "private_value", raising=False)
    monkeypatch.setattr(names, "Outside", outside, raising=False)
    values = _library_names()
    assert {"inside_value", "constant_value"} <= values
    assert not {"private_value", "outside_value"} & values


def _exempt_constants(tree: ast.Module) -> set[int]:
    exempt: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                    exempt.add(id(stmt.value))
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            exempt.update(id(n) for n in ast.walk(node.value) if isinstance(n, ast.Constant))
    return exempt


def _name_literals(path: Path, values: set[str]) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    exempt = _exempt_constants(tree)
    allowed = ALLOWED_LITERALS.get(path.relative_to(ROOT).as_posix(), frozenset())
    return [
        f"{path.relative_to(ROOT)}:{node.lineno}: {node.value!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value in values
        and node.value not in allowed
        and id(node) not in exempt
    ]


def test_package_code_spells_no_library_name_literal() -> None:
    values = _library_names()
    module = Path(names.__file__).resolve()
    paths = sorted(
        p
        for p in [*(ROOT / "blackro").rglob("*.py"), *(ROOT / "scripts").rglob("*.py")]
        if p.resolve() != module
    )
    assert paths
    found = [hit for path in paths for hit in _name_literals(path, values)]
    assert not found, f"Use blackro.names instead of these literals: {found}"


def test_the_guard_finds_a_literal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "module.py"
    source.write_text('"""A docstring with diverging."""\nFIELD = "diverging"\n', encoding="utf-8")
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    assert _name_literals(source, _library_names()) == ["module.py:2: 'diverging'"]
