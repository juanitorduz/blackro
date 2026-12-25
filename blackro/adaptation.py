"""BlackJAX adaptations that do not already have the `AdaptationAlgorithm` shape.

BlackJAX's window, low-rank, staged and Pathfinder adaptations are called as
`adaptation(algorithm, logdensity_fn)`, and MEADS as `meads_adaptation(logdensity_fn, num_chains)`.
They need nothing from this module: pass them to `~~blackro.mcmc.BlackJAXKernel` through
`functools.partial`, as its examples show. The MCLMC tuner is a plain function with another
signature, so it gets a wrapper here.
"""

from collections.abc import Callable
from typing import Any

import blackjax
import jax.numpy as jnp
from blackjax.adaptation.base import AdaptationResults
from blackjax.base import AdaptationAlgorithm
from blackjax.mcmc.integrators import isokinetic_mclachlan
from jax import Array, random

from blackro.names import MCLMC_BUDGET_FACTOR


def mclmc_adaptation(
    logdensity_fn: Callable[..., Array],
    *,
    desired_energy_var: float = 5e-4,
    integrator: Callable[..., Any] = isokinetic_mclachlan,
) -> AdaptationAlgorithm:
    """Tune `L`, the step size and the diagonal preconditioner of `blackjax.mclmc`.

    Parameters
    ----------
    logdensity_fn
        Log density over the unconstrained position.
    desired_energy_var
        Energy variance per dimension that the tuner aims for. Lower means less bias and
        smaller steps.
    integrator
        Integrator used while tuning. Give the same one to `blackjax.mclmc`.

    Returns
    -------
    AdaptationAlgorithm
        Its `run(rng_key, position, num_steps)` spends `num_steps` sampler steps, to within
        two steps.

    Notes
    -----
    BlackJAX's tuner can collapse to a step size of zero, for example from a start far in the
    tails in single precision, and it leaves that check to the caller. A collapsed step size is
    returned as NaN here, so that every later step reports a failure instead of a chain that
    silently never moves.
    """

    def run(
        rng_key: Array, position: dict[str, Array], num_steps: int = 1_000
    ) -> tuple[AdaptationResults, Any]:
        key_init, key_tune = random.split(rng_key)
        state = blackjax.mclmc.init(position, logdensity_fn, key_init)
        kernel = blackjax.mclmc.build_kernel(integrator=integrator)
        state, tuned, num_tuning_steps = blackjax.mclmc_find_L_and_step_size(
            kernel,
            MCLMC_BUDGET_FACTOR * num_steps,
            state,
            key_tune,
            logdensity_fn=logdensity_fn,
            desired_energy_var=desired_energy_var,
        )
        tuned = tuned._replace(step_size=jnp.where(tuned.step_size > 0, tuned.step_size, jnp.nan))
        return AdaptationResults(state, tuned._asdict()), num_tuning_steps

    # BlackJAX types `run` without `num_steps`.
    return AdaptationAlgorithm(run)  # ty: ignore[invalid-argument-type]
