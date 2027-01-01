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
"""The public surface follows BlackJAX, the docs reference and `blackro.names`."""

import ast
import importlib
from pathlib import Path

import blackjax
import yaml

import blackro
from blackro import names

ROOT = Path(__file__).resolve().parent.parent
WITHOUT_AN_ENTRY = {
    "orbital_hmc": "its orbit weights are NaN where exp of the log density underflows",
    "schrodinger_follmer": "its draws are too wide on a posterior that is not of unit scale",
    "partial_posteriors_smc": "its evidence and weights are wrong in blackjax 1.7",
}
ALIASES = {"multinomial_hmc": "mhmc", "dynamic_hmc": "dhmc", "barker_proposal": "barker"}


def test_every_blackjax_algorithm_has_an_entry_or_a_reason():
    generators = (
        blackjax.GenerateSamplingAPI,
        blackjax.GenerateVariationalAPI,
        blackjax.GeneratePathfinderAPI,
    )
    algorithms = {name for name, api in vars(blackjax).items() if isinstance(api, generators)}
    missing = algorithms - set(blackro.__all__)
    assert missing == WITHOUT_AN_ENTRY.keys() | ALIASES.keys()
    assert all(getattr(blackjax, a) is getattr(blackjax, name) for a, name in ALIASES.items())


def test_the_docs_reference_lists_the_public_api():
    config = yaml.safe_load((ROOT / "great-docs.yml").read_text(encoding="utf-8"))
    listed = [name for section in config["reference"] for name in section["contents"]]
    for qualified in listed:
        module, _, name = qualified.partition(".")
        assert hasattr(importlib.import_module(f"blackro.{module}"), name), qualified
    assert set(blackro.__all__) - {"__version__"} <= {q.partition(".")[2] for q in listed}


def test_the_package_reads_shared_names_from_the_names_module():
    classes = [value for value in vars(names).values() if isinstance(value, type)]
    shared = {
        value
        for scope in (names, *classes)
        for key, value in vars(scope).items()
        if isinstance(value, str) and not key.startswith("_")
    }
    # The signatures show `adaptation="default"` on purpose.
    shared -= {names.DEFAULT}
    found = []
    for path in [*(ROOT / "blackro").glob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        exported = {
            id(item)
            for node in tree.body
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__"
            for item in ast.walk(node.value)
        }
        found += [
            f"{path.name}:{node.lineno}: {node.value!r}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value in shared and id(node) not in exported
        ]
    assert [hit for hit in found if not hit.startswith("names.py")] == []
