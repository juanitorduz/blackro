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


SVGD_LENGTH_SCALE: Final = "length_scale"
"""BlackJAX's name of the one parameter of its default kernel of `svgd`, in `kernel_parameters`."""

MULTIPATHFINDER_POOL_FACTOR: Final = 10
"""Size of the pool that `multipathfinder` resamples from by default, in units of `num_draws`."""

MULTIPATHFINDER_MIN_SAMPLES: Final = 200
"""BlackJAX's default of `num_samples` per path, the floor of the default of `multipathfinder`."""

NS_LIVE_PER_DELETE: Final = 20
"""Live points per deleted point in the default `num_delete` of the nested sampling entries."""

NS_MIN_INNER_STEPS: Final = 5
"""Floor of the default `num_inner_steps` of the nested sampling entries, as BlackJAX advises."""

NS_INNER_STEPS_PER_DIMENSION: Final = 2
"""Default `num_inner_steps` of the nested sampling entries per dimension, as BlackJAX advises."""

NS_VOLUME_PATHS: Final = 100
"""Simulated sequences of prior volumes per nested sampling run, BlackJAX's default of `shape`."""

MCLMC_PRECONDITIONER_DIVISOR: Final = 3
"""Divisor of the extra steps that BlackJAX's MCLMC tuner takes for the preconditioner.

With `diagonal_preconditioning` the tuner adds one step for every three of its second stage.
`~~blackro.adaptation.mclmc_adaptation()` counts them in its budget.
"""

ADJUSTED_MCLMC_MIN_STEPS: Final = 1.1
"""Smallest `target_num_integration_steps` that BlackJAX's adjusted MCLMC tuner can reach.

It is BlackJAX's `_AVG_FLOOR`: the tuner keeps the step size below the trajectory length
divided by it, so below it the step size goes to zero.
"""


class Parameter:
    """BlackJAX parameter names that the MCMC entries route, set or read by name.

    An entry passes most keywords on without naming them. These are the ones with a place of
    their own: a tuner returns them, BlackJAX takes them outside the constructor, or the entry
    needs their value.

    Attributes
    ----------
    STEP_SIZE
        `"step_size"`, tuned by the default adaptations; an argument of `step` for the
        stochastic gradient samplers.
    INVERSE_MASS_MATRIX
        `"inverse_mass_matrix"`, tuned by the default adaptations.
    L
        `"L"`, the momentum decoherence length of MCLMC, tuned by its adaptation.
    MAX_NUM_DOUBLINGS
        `"max_num_doublings"` of NUTS. The window adaptation hands it to its kernel and
        returns it, and ArviZ needs it to flag saturated trees.
    NUM_INTEGRATION_STEPS
        `"num_integration_steps"` of HMC, which the window adaptation hands on the same way.
    INTEGRATION_STEPS_PARAMS
        `"integration_steps_params"`, the number of integration steps of the adjusted MCLMC
        samplers, set by their adaptations.
    INTEGRATION_STEPS_FN
        `"integration_steps_fn"`, the draw of that number in `adjusted_mclmc_dynamic`, set by
        its adaptation.
    TEMPERATURE
        `"temperature"`, an argument of `step` for the stochastic gradient samplers.
    STEP_SIZE_DIFF
        `"step_size_diff"`, an argument of `step` for `csgld`.
    STEP_SIZE_STOCH
        `"step_size_stoch"`, an argument of `step` for `csgld`.
    INIT_XI
        `"init_xi"`, an argument of `init` for `sgnht`.
    MEAN
        `"mean"`, the mean of the reference Gaussian of `elliptical_slice` and
        `mgrad_gaussian`.
    COV
        `"cov"`, its covariance for `elliptical_slice`.
    COVARIANCE
        `"covariance"`, its covariance for `mgrad_gaussian`.
    COV_SVD
        `"cov_svd"`, the decomposed covariance that `mgrad_gaussian` also takes.
    """

    STEP_SIZE: Final = "step_size"
    INVERSE_MASS_MATRIX: Final = "inverse_mass_matrix"
    L: Final = "L"
    MAX_NUM_DOUBLINGS: Final = "max_num_doublings"
    NUM_INTEGRATION_STEPS: Final = "num_integration_steps"
    INTEGRATION_STEPS_PARAMS: Final = "integration_steps_params"
    INTEGRATION_STEPS_FN: Final = "integration_steps_fn"
    TEMPERATURE: Final = "temperature"
    STEP_SIZE_DIFF: Final = "step_size_diff"
    STEP_SIZE_STOCH: Final = "step_size_stoch"
    INIT_XI: Final = "init_xi"
    MEAN: Final = "mean"
    COV: Final = "cov"
    COVARIANCE: Final = "covariance"
    COV_SVD: Final = "cov_svd"


class Tempering:
    """BlackJAX names and blackro defaults of the entries of `blackro.smc`.

    Attributes
    ----------
    TEMPERING_PARAM
        `"tempering_param"`, the tempering parameter; a key of `info` in
        `~~blackro.smc.SMCResult`, next to `Info.ACCEPTANCE_RATE`.
    MCMC_PARAMETERS
        `"mcmc_parameters"`, the argument that `blackjax.inner_kernel_tuning` and
        `blackjax.pretuning` set themselves for the algorithm they wrap.
    UPDATE_PARTICLES_FN
        `"update_particles_fn"`, the argument that `blackjax.pretuning` sets itself for the
        algorithm it wraps.
    NESTED
        `"smc_returns_state_with_parameter_override"`, the argument of
        `blackjax.inner_kernel_tuning` for a wrapped algorithm that is itself a wrapper.
    STEP_SIZE
        `0.25`, the step size of the default inner kernel, in units of the standard deviation
        of the particles.
    NUM_INTEGRATION_STEPS
        `4`, the integration steps of the default inner kernel.
    """

    TEMPERING_PARAM: Final = "tempering_param"
    MCMC_PARAMETERS: Final = "mcmc_parameters"
    UPDATE_PARTICLES_FN: Final = "update_particles_fn"
    NESTED: Final = "smc_returns_state_with_parameter_override"
    STEP_SIZE: Final = 0.25
    NUM_INTEGRATION_STEPS: Final = 4


SAMPLE_DIM: Final = "sample"
"""Name of the one sample dimension of a run that is not MCMC, as ArviZ names it for SVI."""

DEFAULT: Final = "default"
"""Value of `adaptation` that selects the default tuner of an MCMC entry."""

POSTPROCESS_SEED: Final = 0
"""Seed of the subsampled plates when a position is mapped back to the sites of the model."""
