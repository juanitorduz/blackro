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
"""BlackJAX's MCLMC, adjusted MCLMC and ChEES tuners as `adaptation(logdensity_fn, **options)`.

The window, staged, Pathfinder and MEADS adaptations need no wrapper: pass them through
`functools.partial`, as in the examples of `~~blackro.mcmc.BlackJAXKernel`.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import blackjax
import jax.numpy as jnp
from blackjax.adaptation.base import AdaptationResults, return_all_adapt_info
from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState
from blackjax.base import AdaptationAlgorithm
from blackjax.mcmc.adjusted_mclmc_dynamic import make_random_trajectory_length_fn
from blackjax.mcmc.integrators import isokinetic_mclachlan
from jax import Array, random
from optax import GradientTransformation

from blackro.names import (
    ADAPTATION_NUM_STEPS,
    ADJUSTED_MCLMC_MIN_STEPS,
    MCLMC_PRECONDITIONER_DIVISOR,
)
from blackro.typing import LogDensityFn, Position, PyTree, StepFn


def mclmc_adaptation(
    logdensity_fn: LogDensityFn,
    *,
    frac_tune1: float = 0.1,
    frac_tune2: float = 0.1,
    frac_tune3: float = 0.1,
    desired_energy_var: float = 5e-4,
    trust_in_estimate: float = 1.5,
    num_effective_samples: float = 150,
    diagonal_preconditioning: bool = True,
    params: MCLMCAdaptationState | None = None,
    l_factor: float = 0.4,
    integrator: Callable[..., Any] = isokinetic_mclachlan,
) -> AdaptationAlgorithm:
    """Tune `L`, the step size and the diagonal preconditioner of `blackjax.mclmc`.

    The options are those of `blackjax.mclmc_find_L_and_step_size`, which tunes in three stages:
    the step size, then the preconditioner, then `L`.

    Parameters
    ----------
    logdensity_fn
        Log density over the unconstrained position.
    frac_tune1
        Share of the first stage, which tunes the step size.
    frac_tune2
        Share of the second stage, which estimates the variances for `L` and for the
        preconditioner.
    frac_tune3
        Share of the third stage, which sets `L` from the autocorrelation of the chain.
    desired_energy_var
        Energy variance per dimension that the tuner aims for. Lower means less bias and
        smaller steps.
    trust_in_estimate
        How much the step size update trusts one estimate of the energy error.
    num_effective_samples
        Number of recent steps that the running averages of the first two stages remember.
    diagonal_preconditioning
        Tune a diagonal preconditioner. With `False` the tuner returns ones.
    params
        `L`, step size and preconditioner that the tuner starts from. `None` is BlackJAX's
        default start.
    l_factor
        Factor between the autocorrelation length of the third stage and `L`.
    integrator
        Integrator used while tuning. Give the same one to `blackjax.mclmc`.

    Returns
    -------
    AdaptationAlgorithm
        Its `run(rng_key, position, num_steps)` takes a budget of sampler steps, spends it to
        within two steps when the fractions sum to at most 1, and returns `L`, `step_size` and
        `inverse_mass_matrix`.

    Raises
    ------
    ValueError
        If the three fractions are all zero.

    Notes
    -----
    - The fractions are relative shares of the budget. In BlackJAX they are fractions of the
      later sampling run, so the wrapper scales BlackJAX's step count until the stages together
      spend the budget.
    - BlackJAX's tuner can collapse to a step size of zero, for example from a start far in the
      tails. The wrapper returns such a step size as NaN, so that every later step reports a
      divergence. A tiny positive step size is not marked, so check the effective sample size.
    """
    # The share of BlackJAX's step count that the stages use.
    spent = frac_tune1 + frac_tune2 + frac_tune3
    if diagonal_preconditioning:
        spent += frac_tune2 / MCLMC_PRECONDITIONER_DIVISOR
    spent = _positive(spent)

    def run(
        rng_key: Array, position: Position, num_steps: int = ADAPTATION_NUM_STEPS
    ) -> tuple[AdaptationResults, PyTree]:
        key_init, key_tune = random.split(rng_key)
        state = blackjax.mclmc.init(position, logdensity_fn, key_init)
        kernel = blackjax.mclmc.build_kernel(integrator=integrator)
        state, tuned, num_tuning_steps = blackjax.mclmc_find_L_and_step_size(
            kernel,
            round(num_steps / spent),  # the stages then spend `num_steps`
            state,
            key_tune,
            logdensity_fn=logdensity_fn,
            frac_tune1=frac_tune1,
            frac_tune2=frac_tune2,
            frac_tune3=frac_tune3,
            desired_energy_var=desired_energy_var,
            trust_in_estimate=trust_in_estimate,
            num_effective_samples=num_effective_samples,
            diagonal_preconditioning=diagonal_preconditioning,
            params=params,
            l_factor=l_factor,
        )
        tuned = tuned._replace(step_size=jnp.where(tuned.step_size > 0, tuned.step_size, jnp.nan))
        return AdaptationResults(state, tuned._asdict()), num_tuning_steps

    # BlackJAX types `run` without `num_steps`.
    return AdaptationAlgorithm(run)  # ty: ignore[invalid-argument-type]


def adjusted_mclmc_adaptation(
    logdensity_fn: LogDensityFn,
    *,
    target: float,
    frac_tune1: float = 0.1,
    frac_tune2: float = 0.1,
    frac_tune3: float = 0.0,
    diagonal_preconditioning: bool = True,
    params: MCLMCAdaptationState | None = None,
    max: Literal["avg", "max"] = "avg",
    num_windows: int = 1,
    tuning_factor: float = 1.3,
    target_num_integration_steps: float = 2.0,
    integrator: Callable[..., Any] = isokinetic_mclachlan,
    L_proposal_factor: float = jnp.inf,
) -> AdaptationAlgorithm:
    """Tune the step size, the preconditioner and the number of steps of `blackjax.adjusted_mclmc`.

    The options are those of `blackjax.adjusted_mclmc_find_L_and_step_size`. The sampler takes a
    fixed number of integration steps per transition. For `blackjax.adjusted_mclmc_dynamic` use
    `~~blackro.adaptation.adjusted_mclmc_dynamic_adaptation()`.

    Parameters
    ----------
    logdensity_fn
        Log density over the unconstrained position.
    target
        Acceptance rate that the step size aims for. BlackJAX has no default; its own callers
        use 0.9.
    frac_tune1
        Share of the stage that tunes the step size. It runs twice when the second stage is
        not empty.
    frac_tune2
        Share of the stage that estimates the variances for the preconditioner.
    frac_tune3
        Share of the stage that sets the trajectory length from the autocorrelation of the
        chain. When it is not zero, the first stage runs once more after it.
    diagonal_preconditioning
        Tune a diagonal preconditioner. With `False` the tuner returns ones.
    params
        Step size and preconditioner that the tuner starts from. BlackJAX replaces its `L`
        with `target_num_integration_steps` times its step size. `None` is BlackJAX's default
        start.
    max
        `"avg"` or `"max"`: scale the trajectory length with the average or with the largest
        variance. BlackJAX advises the average.
    num_windows
        Number of times the three stages are repeated. The fractions are divided by it.
    tuning_factor
        Factor on the trajectory length that the second stage estimates.
    target_num_integration_steps
        Number of integration steps per transition that the step size is tuned for. It must
        be a whole number, and at least 2.
    integrator
        Integrator used while tuning. Give the same one to `blackjax.adjusted_mclmc`.
    L_proposal_factor
        Momentum refreshment inside a trajectory while tuning; infinity means none. Give the
        same one to `blackjax.adjusted_mclmc`.

    Returns
    -------
    AdaptationAlgorithm
        Its `run(rng_key, position, num_steps)` takes a budget of sampler steps, see *Notes*, and
        returns `step_size`, `inverse_mass_matrix` and `integration_steps_params`, the 1-tuple
        with the number of integration steps. The second value of `run` is the number of
        integration steps that the tuner took.

    Raises
    ------
    ValueError
        If `target_num_integration_steps` is not a whole number or is below 2, or if the three
        fractions are all zero.

    Notes
    -----
    - The fractions are relative shares of the budget. BlackJAX rounds the length of every
      stage down, so a few steps stay unspent: at most three per window, and two more per
      window when `frac_tune3` is not zero. This holds for fractions that sum to at most 1 and
      a second stage that is off (`frac_tune2=0`) or at least one step long.
    - Standardize the data. One sampler step can cost tens of thousands of integration steps on
      unstandardized data, and a compiled loop cannot be interrupted.
    - The sampler gets the tuned `L / step_size`, rounded to the nearest integer, as the number
      of integration steps. It equals `target_num_integration_steps`.
    - When the tuned step size is zero or NaN, the wrapper sets the log density of the returned
      state to NaN, so that every later step reports a divergence. A tiny positive step size
      is not marked, so check the effective sample size.
    """
    if not float(target_num_integration_steps).is_integer():
        msg = (
            f"target_num_integration_steps={target_num_integration_steps} is not a whole number,"
            " and blackjax.adjusted_mclmc takes a fixed number of integration steps. Use"
            " blackjax.adjusted_mclmc_dynamic with adjusted_mclmc_dynamic_adaptation for an"
            " average number of steps."
        )
        raise ValueError(msg)
    kernel = blackjax.adjusted_mclmc.build_kernel(integrator=integrator)

    def init(position: Position, rng_key: Array) -> PyTree:
        return blackjax.adjusted_mclmc.init(position, logdensity_fn)

    def parameters(tuned: MCLMCAdaptationState) -> dict[str, Any]:
        num_integration_steps = jnp.round(tuned.L / tuned.step_size).astype(int)
        return dict(
            step_size=tuned.step_size,
            inverse_mass_matrix=tuned.inverse_mass_matrix,
            integration_steps_params=(num_integration_steps,),
        )

    return _adjusted_mclmc_adaptation(
        logdensity_fn,
        partial(kernel, L_proposal_factor=L_proposal_factor),
        init,
        parameters,
        target=target,
        frac_tune1=frac_tune1,
        frac_tune2=frac_tune2,
        frac_tune3=frac_tune3,
        diagonal_preconditioning=diagonal_preconditioning,
        params=params,
        max=max,
        num_windows=num_windows,
        tuning_factor=tuning_factor,
        target_num_integration_steps=target_num_integration_steps,
    )


def adjusted_mclmc_dynamic_adaptation(
    logdensity_fn: LogDensityFn,
    *,
    target: float,
    frac_tune1: float = 0.1,
    frac_tune2: float = 0.1,
    frac_tune3: float = 0.0,
    diagonal_preconditioning: bool = True,
    params: MCLMCAdaptationState | None = None,
    max: Literal["avg", "max"] = "avg",
    num_windows: int = 1,
    tuning_factor: float = 1.3,
    target_num_integration_steps: float = 2.0,
    integrator: Callable[..., Any] = isokinetic_mclachlan,
    L_proposal_factor: float = jnp.inf,
) -> AdaptationAlgorithm:
    """Tune the step size, the preconditioner and the steps of `blackjax.adjusted_mclmc_dynamic`.

    The options are those of `blackjax.adjusted_mclmc_find_L_and_step_size`. The sampler draws
    the number of integration steps at every transition, with BlackJAX's
    `make_random_trajectory_length_fn(True)`: a uniform draw whose average is
    `target_num_integration_steps`.

    Parameters
    ----------
    logdensity_fn
        Log density over the unconstrained position.
    target
        Acceptance rate that the step size aims for. BlackJAX has no default; its own callers
        use 0.9.
    frac_tune1
        Share of the stage that tunes the step size. It runs twice when the second stage is
        not empty.
    frac_tune2
        Share of the stage that estimates the variances for the preconditioner.
    frac_tune3
        Share of the stage that sets the trajectory length from the autocorrelation of the
        chain. When it is not zero, the first stage runs once more after it.
    diagonal_preconditioning
        Tune a diagonal preconditioner. With `False` the tuner returns ones.
    params
        Step size and preconditioner that the tuner starts from. BlackJAX replaces its `L`
        with `target_num_integration_steps` times its step size. `None` is BlackJAX's default
        start.
    max
        `"avg"` or `"max"`: scale the trajectory length with the average or with the largest
        variance. BlackJAX advises the average.
    num_windows
        Number of times the three stages are repeated. The fractions are divided by it.
    tuning_factor
        Factor on the trajectory length that the second stage estimates.
    target_num_integration_steps
        Average number of integration steps per transition that the step size is tuned for,
        at least 1.1. BlackJAX advises 2.0, and 1.2 for the shortest trajectories.
    integrator
        Integrator used while tuning. Give the same one to `blackjax.adjusted_mclmc_dynamic`.
    L_proposal_factor
        Momentum refreshment inside a trajectory while tuning; infinity means none. Give the
        same one to `blackjax.adjusted_mclmc_dynamic`.

    Returns
    -------
    AdaptationAlgorithm
        Its `run(rng_key, position, num_steps)` takes a budget of sampler steps, see *Notes*, and
        returns `step_size`, `inverse_mass_matrix`, `integration_steps_fn` and
        `integration_steps_params`, the 1-tuple with the average number of integration steps.
        The second value of `run` is the number of integration steps that the tuner took.

    Raises
    ------
    ValueError
        If `target_num_integration_steps` is below 1.1, where the step size of BlackJAX's tuner
        goes to zero, or if the three fractions are all zero.

    Notes
    -----
    The notes of `~~blackro.adaptation.adjusted_mclmc_adaptation()` on the fractions, the data
    and a failed step size apply. The sampler gets the tuned `L / step_size` unrounded.
    """
    integration_steps_fn = make_random_trajectory_length_fn(True)
    kernel = blackjax.adjusted_mclmc_dynamic.build_kernel(
        integration_steps_fn=integration_steps_fn, integrator=integrator
    )

    def init(position: Position, rng_key: Array) -> PyTree:
        return blackjax.adjusted_mclmc_dynamic.init(position, logdensity_fn, rng_key)

    def parameters(tuned: MCLMCAdaptationState) -> dict[str, Any]:
        return dict(
            step_size=tuned.step_size,
            inverse_mass_matrix=tuned.inverse_mass_matrix,
            integration_steps_fn=integration_steps_fn,
            integration_steps_params=(tuned.L / tuned.step_size,),
        )

    return _adjusted_mclmc_adaptation(
        logdensity_fn,
        partial(kernel, L_proposal_factor=L_proposal_factor),
        init,
        parameters,
        target=target,
        frac_tune1=frac_tune1,
        frac_tune2=frac_tune2,
        frac_tune3=frac_tune3,
        diagonal_preconditioning=diagonal_preconditioning,
        params=params,
        max=max,
        num_windows=num_windows,
        tuning_factor=tuning_factor,
        target_num_integration_steps=target_num_integration_steps,
    )


def chees_adaptation(
    logdensity_fn: LogDensityFn,
    *,
    num_chains: int,
    step_size: float,
    optim: GradientTransformation,
    jitter_amount: float = 1.0,
    target_acceptance_rate: float = 0.651,
    decay_rate: float = 0.5,
    max_leapfrog_steps: int = 1_000,
    adaptation_info_fn: Callable[..., Any] = return_all_adapt_info,
    mass_matrix_estimation: Literal["diagonal"] | None = None,
    mass_matrix_window_fraction: float = 0.5,
    max_sampling_steps: int = 1_000,
) -> AdaptationAlgorithm:
    """Tune the step size and the trajectory length of `blackjax.dhmc` with ChEES, on all chains.

    The options are those of `blackjax.chees_adaptation` and of its `run`. ChEES tunes one
    step size and one trajectory length for all chains, so the kernel needs `cross_chain=True`
    and `MCMC` needs `chain_method="vectorized"`.

    Parameters
    ----------
    logdensity_fn
        Log density over the unconstrained position.
    num_chains
        Number of chains. It must be `num_chains` of `MCMC`.
    step_size
        Step size that the tuning starts from. BlackJAX has no default; its own test uses 0.1.
    optim
        Optax optimizer of the trajectory length, for example `optax.adam(0.02)`. BlackJAX has
        no default.
    jitter_amount
        Share of the trajectory length that is jittered: 1.0 draws the length between zero and
        the tuned one, 0.0 keeps it fixed.
    target_acceptance_rate
        Harmonic mean of the acceptance rates of the chains that the step size aims for.
    decay_rate
        Weight of the old steps in the moving averages of the step size and the trajectory
        length: 0.0 keeps only the last step, and 1.0 weights all steps equally.
    max_leapfrog_steps
        Largest number of integration steps of one transition while tuning.
    adaptation_info_fn
        Selects what `run` keeps of every tuning step in its second return value.
    mass_matrix_estimation
        `None` tunes with a unit mass matrix. `"diagonal"` estimates a diagonal one from all
        chains.
    mass_matrix_window_fraction
        Last share of the tuning steps that the mass matrix is estimated on.
    max_sampling_steps
        Number of sampling steps after which the jitter sequence repeats. Set it to
        `num_samples` of `MCMC` when that is larger.

    Returns
    -------
    AdaptationAlgorithm
        Its `run(rng_key, positions, num_steps)` takes the positions of all chains, with
        `num_chains` as the leading axis of every array, and a budget of sampler steps per
        chain. It returns `step_size`, `inverse_mass_matrix`, `integration_steps_params` and
        the two functions that draw the trajectory length, `next_random_arg_fn` and
        `integration_steps_fn`.

    Raises
    ------
    ValueError
        If BlackJAX rejects the value of an option, for example of `mass_matrix_estimation`.

    Notes
    -----
    - Start the chains near the posterior, at points that differ (`init_params` of `MCMC.run`).
      All chains share one step size, and a chain that starts far out can stay at its start.
      Such a chain reports every draw as divergent.
    - BlackJAX's `jitter_generator` is not available, because the function that the tuner
      returns for it cannot leave the compiled adaptation.
    """
    # BlackJAX types `run` with a key and a position only.
    adaptation: Any = blackjax.chees_adaptation(
        logdensity_fn,
        num_chains,
        jitter_amount=jitter_amount,
        target_acceptance_rate=target_acceptance_rate,
        decay_rate=decay_rate,
        max_leapfrog_steps=max_leapfrog_steps,
        adaptation_info_fn=adaptation_info_fn,
        mass_matrix_estimation=mass_matrix_estimation,
        mass_matrix_window_fraction=mass_matrix_window_fraction,
    )

    def run(
        rng_key: Array, positions: Position, num_steps: int = ADAPTATION_NUM_STEPS
    ) -> tuple[AdaptationResults, PyTree]:
        return adaptation.run(
            rng_key,
            positions,
            step_size,
            optim,
            num_steps,
            max_sampling_steps=max_sampling_steps,
        )

    # BlackJAX types `run` without `num_steps`.
    return AdaptationAlgorithm(run)  # ty: ignore[invalid-argument-type]


def _adjusted_mclmc_adaptation(
    logdensity_fn: LogDensityFn,
    kernel: StepFn,
    init: Callable[[Position, Array], PyTree],
    parameters: Callable[[MCLMCAdaptationState], dict[str, Any]],
    *,
    frac_tune1: float,
    frac_tune2: float,
    frac_tune3: float,
    target_num_integration_steps: float,
    **options: Any,
) -> AdaptationAlgorithm:
    """Build the tuner that both adjusted MCLMC samplers share.

    `init` builds the first state of the sampler, and `parameters` turns what BlackJAX tuned
    into the arguments of the sampler.
    """
    if target_num_integration_steps < ADJUSTED_MCLMC_MIN_STEPS:
        msg = (
            f"target_num_integration_steps={target_num_integration_steps} is below"
            f" {ADJUSTED_MCLMC_MIN_STEPS}, where the step size of BlackJAX's tuner goes to zero"
        )
        raise ValueError(msg)
    # BlackJAX runs the first stage again after the second and after the third stage.
    repeats = (frac_tune2 > 0) + (frac_tune3 > 0)
    spent = _positive(frac_tune1 * (1 + repeats) + frac_tune2 + frac_tune3)

    def run(
        rng_key: Array, position: Position, num_steps: int = ADAPTATION_NUM_STEPS
    ) -> tuple[AdaptationResults, PyTree]:
        key_init, key_tune = random.split(rng_key)
        state, tuned, num_integration_steps = blackjax.adjusted_mclmc_find_L_and_step_size(
            kernel,
            logdensity_fn,
            round(num_steps / spent),
            init(position, key_init),
            key_tune,
            frac_tune1=frac_tune1,
            frac_tune2=frac_tune2,
            frac_tune3=frac_tune3,
            target_num_integration_steps=target_num_integration_steps,
            **options,
        )
        # A NaN log density makes every later step report a divergence.
        logdensity = jnp.where(tuned.step_size > 0, state.logdensity, jnp.nan)
        state = state._replace(logdensity=logdensity)
        return AdaptationResults(state, parameters(tuned)), num_integration_steps

    # BlackJAX types `run` without `num_steps`.
    return AdaptationAlgorithm(run)  # ty: ignore[invalid-argument-type]


def _positive(spent: float) -> float:
    """Return the spent share, or raise `ValueError` when no stage spends anything."""
    if spent <= 0:
        msg = "frac_tune1, frac_tune2 and frac_tune3 must not all be zero"
        raise ValueError(msg)
    return spent
