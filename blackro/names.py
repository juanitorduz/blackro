"""Names and constants of the package, in one place.

blackro connects two libraries, so most of its fixed values are names that one side defines and
the other side reads: the NumPyro names that `~~blackro.mcmc.KernelState` answers to, the
BlackJAX attributes that the kernel reads by name, and the NumPyro site types that the model
checks match. They live here, so the names that the package reads through `getattr` and
compares against change in one place when BlackJAX or NumPyro renames them.

Each name is a `Final` string attribute of a plain class, never a `StrEnum` member: NumPyro and
BlackJAX pass these values on as plain strings (`getattr`, trace keys, `extra_fields`), a `Final`
attribute is a plain `str` at runtime, and `ty` still reports a typo such as `Field.DIVERGINGG`.
The values are public API: users spell them in `extra_fields`, so they never change.

Package code imports these constants instead of spelling the literals (also inside `==`, `in`,
`hasattr` and `getattr`; `tests/test_names.py` enforces it). Tests, notebooks, docstrings and the
README keep the literals on purpose: they pin the values. This module imports nothing from the
package, so every module can import it without a cycle.

What stays a literal:

- a key of NumPyro's message protocol (`site["type"]`, `site["fn"]`),
- the default of a public parameter (`target_acceptance_rate=0.8`),
- a parameter name or a value inside an error message,
- a number that follows from the line it is on (the three keys of a three-way split).
"""

from typing import Final


class Field:
    """NumPyro names of `~~blackro.mcmc.KernelState`.

    `numpyro.infer.MCMC` collects a field by these names (`extra_fields`), and ArviZ's NumPyro
    converter renames some of them in `sample_stats`.

    Attributes
    ----------
    Z
        `"z"`, the unconstrained position; the sample field of the kernel.
    DIVERGING
        `"diverging"`, whether the last step diverged; collected by default.
    POTENTIAL_ENERGY
        `"potential_energy"`, minus the log density. ArviZ stores its negative as `lp`.
    ENERGY
        `"energy"`, the Hamiltonian energy of the last transition.
    NUM_STEPS
        `"num_steps"`, the integration steps of the last transition. ArviZ stores it as
        `n_steps` and derives `tree_depth` from it.
    ACCEPT_PROB
        `"accept_prob"`, the acceptance rate. ArviZ stores it as `acceptance_rate`.
    ADAPT_STATE
        `"adapt_state"`, the tuned parameters. ArviZ stores `adapt_state.step_size` as
        `step_size`.
    """

    Z: Final = "z"
    DIVERGING: Final = "diverging"
    POTENTIAL_ENERGY: Final = "potential_energy"
    ENERGY: Final = "energy"
    NUM_STEPS: Final = "num_steps"
    ACCEPT_PROB: Final = "accept_prob"
    ADAPT_STATE: Final = "adapt_state"


class Info:
    """BlackJAX names of the diagnostics that the package reads from a sampler's `info`.

    Attributes
    ----------
    IS_DIVERGENT
        `"is_divergent"`, the flag of a failed step in the HMC family.
    NONANS
        `"nonans"`, the flag of MCLMC; `False` means that the step failed.
    ENERGY
        `"energy"`, the Hamiltonian energy; read as `Field.ENERGY`.
    NUM_INTEGRATION_STEPS
        `"num_integration_steps"`, the integration steps; read as `Field.NUM_STEPS`.
    ACCEPTANCE_RATE
        `"acceptance_rate"`, the acceptance rate; read as `Field.ACCEPT_PROB`.
    """

    IS_DIVERGENT: Final = "is_divergent"
    NONANS: Final = "nonans"
    ENERGY: Final = "energy"
    NUM_INTEGRATION_STEPS: Final = "num_integration_steps"
    ACCEPTANCE_RATE: Final = "acceptance_rate"


class State:
    """BlackJAX names of the sampler state that the package reads by name.

    Attributes
    ----------
    POSITION
        `"position"`, the attribute that holds the position. SGLD and SGHMC use the bare
        position as their state, which `~~blackro.sgmcmc.keyed_minibatch()` detects by this
        name.
    LOGDENSITY
        `"logdensity"`, the log density at the position; read as `Field.POTENTIAL_ENERGY`.
    """

    POSITION: Final = "position"
    LOGDENSITY: Final = "logdensity"


class SiteType:
    """NumPyro site types that the package matches in a model trace.

    Attributes
    ----------
    SAMPLE
        `"sample"`, a `numpyro.sample` or `numpyro.factor` site.
    PLATE
        `"plate"`, a `numpyro.plate` site.
    PARAM
        `"param"`, a `numpyro.param` site.
    MUTABLE
        `"mutable"`, a `numpyro.mutable` site.
    """

    SAMPLE: Final = "sample"
    PLATE: Final = "plate"
    PARAM: Final = "param"
    MUTABLE: Final = "mutable"


MCLMC_BUDGET_FACTOR: Final = 3
"""Factor between the adaptation budget and the step count that BlackJAX's MCLMC tuner takes.

BlackJAX reads that count as the length of the later sampling run and spends about a third of
it on tuning.
"""

POSTPROCESS_SEED: Final = 0
"""Seed of the subsampled plates when a position is mapped back to the sites of the model."""
