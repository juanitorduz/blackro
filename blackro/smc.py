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
"""Sequential Monte Carlo with BlackJAX's tempering algorithms on NumPyro models.

`blackro.<name>(model, ...)` returns a `~~blackro.smc.SMC`. Its `run` moves draws from the prior to
the posterior and returns them with the log evidence.
"""

import operator
from collections.abc import Callable
from typing import Any, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from blackjax import GenerateSamplingAPI
from blackjax.smc import extend_params, resampling, tempered
from blackjax.smc.tuning.from_particles import inverse_mass_matrix_from_particles
from jax import Array, lax, random
from jax.typing import ArrayLike

from blackro.names import SMC_MIN_PARTICLES, Info, Tempering
from blackro.typing import (
    InitFn,
    LogDensityFn,
    Model,
    Position,
    PyTree,
    ResamplingFn,
    Sites,
    StepFn,
)
from blackro.util import check_keywords, keywords, mark_unconverged, prior_and_likelihood

# State of the algorithm, iteration, log evidence, info buffers.
_Carry = tuple[PyTree, Array, Array, dict[str, Array]]
# Builds the algorithm from the prior draws, the log prior and the log likelihood.
_Build = Callable[[Position, LogDensityFn, LogDensityFn], Any]


class SMCResult(NamedTuple):
    """Result of `~~blackro.smc.SMC.run`; every leaf is an array.

    Attributes
    ----------
    samples
        The sites of the model with one leading axis of `num_particles` equally weighted
        posterior draws: the constrained latent sites and the deterministic sites. Marked when
        the run did not converge: a floating-point site is `NaN`, and a site of another type
        holds the smallest value of its type (`False` for a boolean site).
    log_evidence
        Estimate of the log evidence of the model; `NaN` when the run did not converge.
    converged
        Whether the tempering parameter reached 1.
    tempering_param
        The tempering parameter at which the run stopped.
    num_iterations
        Number of iterations of the algorithm.
    state
        The state of the tempering algorithm as BlackJAX left it, unconstrained: a
        `TemperedSMCState` with `particles` and `weights`, or a `PersistentSMCState` with all
        iterations. The state of a wrapper is unwrapped.
    parameters
        The parameters of the inner kernel after the last iteration: `mcmc_parameters` as
        given, or the parameters that a wrapper tuned.
    info
        One record per iteration, in arrays of the length of the schedule or of
        `max_iterations`: `"acceptance_rate"`, the mean acceptance rate of the inner kernel
        (`NaN` for a kernel that reports none), and `"tempering_param"`. Both are `NaN` after
        the last iteration.
    """

    samples: Sites
    log_evidence: Array
    converged: Array
    tempering_param: Array
    num_iterations: Array
    state: PyTree
    parameters: dict[str, Any]
    info: dict[str, Array]


class _Row(NamedTuple):
    """How one BlackJAX algorithm takes its schedule and its sizes."""

    algorithm: GenerateSamplingAPI
    # Whether the algorithm sets its own schedule; otherwise the caller gives one.
    adaptive: bool
    persistent: bool
    # How `step` takes the next value of the caller's schedule.
    step: Callable[..., tuple[PyTree, PyTree]]
    # BlackJAX's argument that sizes the memory of the algorithm, from the number of iterations.
    sizes: Callable[[int], dict[str, int]]
    # The BlackJAX function that receives the `**extra_parameters` of the algorithm.
    extra: Callable[..., Any] | None = None


_TABLE = (
    _Row(
        blackjax.tempered_smc,
        adaptive=False,
        persistent=False,
        step=lambda step, rng_key, state, value: step(rng_key, state, tempering_param=value),
        sizes=lambda num: {},
    ),
    _Row(
        blackjax.adaptive_tempered_smc,
        adaptive=True,
        persistent=False,
        step=lambda step, rng_key, state, value: step(rng_key, state),
        sizes=lambda num: {},
        extra=tempered.build_kernel,
    ),
    _Row(
        blackjax.persistent_sampling_smc,
        adaptive=False,
        persistent=True,
        step=lambda step, rng_key, state, value: step(rng_key, state, lmbda=value),
        sizes=lambda num: dict(n_schedule=num),
    ),
    _Row(
        blackjax.adaptive_persistent_sampling_smc,
        adaptive=True,
        persistent=True,
        step=lambda step, rng_key, state, value: step(rng_key, state),
        sizes=lambda num: dict(max_iterations=num),
    ),
)


class SMC:
    """A tempering algorithm of BlackJAX on a NumPyro model, ready to run.

    Build it with an entry of this module, for example `~~blackro.smc.adaptive_tempered_smc()`.
    The constructor can change. For an algorithm without an entry, use
    `~~blackro.util.prior_and_likelihood()`.

    Parameters
    ----------
    model
        NumPyro model.
    num_particles
        Number of particles.
    row
        How the BlackJAX algorithm takes its schedule and its sizes.
    build
        Called as `build(particles, logprior_fn, loglikelihood_fn)`, returns the algorithm.
    schedule
        Tempering parameters of the iterations, or `None` for an adaptive algorithm.
    num_iterations
        Length of the schedule, or the cap on the iterations.
    resampling_fn
        Resamples the final particles by their weights.
    mcmc_parameters
        Parameters of the inner kernel, or `None` under a wrapper, whose state holds them.

    Attributes
    ----------
    model
        The NumPyro model.
    num_particles
        Number of particles.
    """

    def __init__(
        self,
        model: Model,
        num_particles: int,
        row: _Row,
        build: _Build,
        *,
        schedule: np.ndarray | None,
        num_iterations: int,
        resampling_fn: ResamplingFn,
        mcmc_parameters: dict[str, Any] | None,
    ) -> None:
        self.model = model
        self.num_particles = num_particles
        self._row = row
        self._build = build
        self._schedule = schedule
        self._num_iterations = num_iterations
        self._resampling_fn = resampling_fn
        self._mcmc_parameters = mcmc_parameters

    def run(self, rng_key: Array, *model_args: Any, **model_kwargs: Any) -> SMCResult:
        """Draw the particles from the prior and temper them to the posterior.

        Parameters
        ----------
        rng_key
            PRNG key for the particles, the iterations and the final resampling.
        *model_args
            Positional arguments of the model.
        **model_kwargs
            Keyword arguments of the model.

        Returns
        -------
        SMCResult
            The posterior draws on the sites of the model, the log evidence, whether the run
            converged, and what BlackJAX ended with.

        Raises
        ------
        ValueError
            If `~~blackro.util.prior_and_likelihood()` rejects the model.

        Notes
        -----
        `run` can be wrapped in `jax.jit`, and in `jax.vmap` over keys, where every run continues
        until the slowest one ends. A compiled function cannot raise, so check `converged`.
        """
        key_prior, key_loop, key_samples = random.split(rng_key, 3)
        particles, logprior_fn, loglikelihood_fn, postprocess_fn = prior_and_likelihood(
            key_prior, self.model, self.num_particles, model_args, model_kwargs
        )
        algorithm = self._build(particles, logprior_fn, loglikelihood_fn)
        row, wrapped = self._row, self._mcmc_parameters is None
        schedule = None if self._schedule is None else jnp.asarray(self._schedule)

        def tempering(state: PyTree) -> PyTree:
            return state.sampler_state if wrapped else state

        def unfinished(carry: _Carry) -> Array:
            state, i, _, _ = carry
            if schedule is not None:
                return i < self._num_iterations
            return (i < self._num_iterations) & (tempering(state).tempering_param < 1)

        def body(
            carry: _Carry,
        ) -> _Carry:
            state, i, log_evidence, info = carry
            key_step = random.fold_in(key_loop, i)
            value = None if schedule is None else schedule[i]
            state, step_info = row.step(algorithm.step, key_step, state, value)
            if not row.persistent:
                log_evidence = log_evidence + step_info.log_likelihood_increment
            record = {
                Info.ACCEPTANCE_RATE: jnp.mean(
                    getattr(step_info.update_info, Info.ACCEPTANCE_RATE, jnp.nan)
                ),
                Tempering.TEMPERING_PARAM: tempering(state).tempering_param,
            }
            info = {name: buffer.at[i].set(record[name]) for name, buffer in info.items()}
            return state, i + 1, log_evidence, info

        # Iterations that the loop does not reach stay NaN.
        info = {
            name: jnp.full((self._num_iterations,), jnp.nan)
            for name in (Info.ACCEPTANCE_RATE, Tempering.TEMPERING_PARAM)
        }
        state, num_iterations, log_evidence, info = lax.while_loop(
            unfinished,
            body,
            (algorithm.init(particles), jnp.zeros((), int), jnp.zeros(()), info),
        )
        inner = tempering(state)
        tempering_param = jnp.asarray(inner.tempering_param)
        converged = tempering_param >= 1
        if row.persistent:
            # BlackJAX already resampled and moved these particles at tempering parameter 1.
            draws, log_evidence = inner.particles, inner.log_Z
        else:
            # BlackJAX weights after it moves, so the last correction is still in the weights.
            index = self._resampling_fn(key_samples, inner.weights, self.num_particles)
            draws = jax.tree.map(lambda leaf: leaf[index], inner.particles)
        samples = jax.vmap(postprocess_fn)(draws)
        parameters = state.parameter_override if wrapped else self._mcmc_parameters
        return SMCResult(
            samples={k: mark_unconverged(converged, v) for k, v in samples.items()},
            log_evidence=jnp.where(converged, log_evidence, jnp.nan),
            converged=converged,
            tempering_param=tempering_param,
            num_iterations=num_iterations,
            state=inner,
            parameters=jax.tree.map(jnp.asarray, parameters),
            info=info,
        )


def tempered_smc(
    model: Model,
    *,
    schedule: ArrayLike,
    num_particles: int,
    mcmc_step_fn: StepFn | None = None,
    mcmc_init_fn: InitFn | None = None,
    mcmc_parameters: dict[str, Any] | None = None,
    resampling_fn: ResamplingFn = resampling.systematic,
    **parameters: Any,
) -> SMC:
    """Run `blackjax.tempered_smc` on a NumPyro model: tempered SMC with a fixed schedule.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    schedule
        The tempering parameters of the iterations, increasing, one per iteration. The start
        at 0 is not part of it, and the last value is exactly 1.
    num_particles
        Number of particles.
    mcmc_step_fn
        The inner kernel, called as `mcmc_step_fn(rng_key, state, logdensity_fn, **parameters)`,
        for example `blackjax.hmc.build_kernel()`. Without the three arguments of the inner
        kernel the entry uses the default kernel of `~~blackro.smc.inner_kernel_tuning()`.
    mcmc_init_fn
        Builds the state of the inner kernel, called as `mcmc_init_fn(position, logdensity_fn)`,
        for example `blackjax.hmc.init`.
    mcmc_parameters
        The parameters of the inner kernel, each an array with a leading axis: of length 1
        for a value that all particles share, or of length `num_particles`.
    resampling_fn
        A resampling function of `blackjax.smc.resampling`. The entry also resamples the final
        particles with it.
    **parameters
        The other arguments of `blackjax.tempered_smc`, for example `num_mcmc_steps`, with
        BlackJAX's defaults.

    Returns
    -------
    SMC
        An object whose `run(rng_key, *model_args, **model_kwargs)` returns an
        `~~blackro.smc.SMCResult`.

    Raises
    ------
    TypeError
        For a keyword that `blackjax.tempered_smc` does not take, for an inner kernel that is
        given in part, and for a size that is not an integer.
    ValueError
        If the schedule decreases, has a negative or `NaN` value, or does not end at exactly 1,
        and for fewer than 2 particles.

    Notes
    -----
    - A poor schedule shows in the log evidence before it shows in the posterior. Geometric steps
      from a small value usually work better than linear ones, and
      `~~blackro.smc.adaptive_tempered_smc()` finds the schedule itself.
    - A large last step leaves few distinct draws, because the draws are the particles resampled
      by their last weights, `result.state.weights`.
    - `jnp.linspace(0, 1, n + 1)[1:]` and `jnp.geomspace(1e-3, 1, n)` end at exactly 1. A
      cumulative sum of equal steps often does not.

    Examples
    --------
    ```python
    smc = blackro.tempered_smc(model, schedule=jnp.geomspace(1e-3, 1.0, 20), num_particles=1_000)
    result = smc.run(random.key(0), x, y)
    ```
    """
    return _tempering(
        tempered_smc.__name__,
        model,
        blackjax.tempered_smc,
        num_particles=num_particles,
        schedule=schedule,
        mcmc_step_fn=mcmc_step_fn,
        mcmc_init_fn=mcmc_init_fn,
        mcmc_parameters=mcmc_parameters,
        resampling_fn=resampling_fn,
        parameters=parameters,
    )


def adaptive_tempered_smc(
    model: Model,
    *,
    num_particles: int,
    max_iterations: int = 200,
    target_ess: float = 0.5,
    mcmc_step_fn: StepFn | None = None,
    mcmc_init_fn: InitFn | None = None,
    mcmc_parameters: dict[str, Any] | None = None,
    resampling_fn: ResamplingFn = resampling.systematic,
    **parameters: Any,
) -> SMC:
    """Run `blackjax.adaptive_tempered_smc` on a NumPyro model: the schedule follows the ESS.

    Every iteration raises the tempering parameter until the effective sample size of the
    particles is `target_ess * num_particles`, and the run ends when the parameter is 1.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    num_particles
        Number of particles.
    max_iterations
        Largest number of iterations. BlackJAX has no such bound; a run that reaches it
        below tempering parameter 1 has `converged=False`.
    target_ess
        Effective sample size that an iteration keeps, as a fraction of `num_particles`.
        BlackJAX has no default for it.
    mcmc_step_fn
        The inner kernel, as in `~~blackro.smc.tempered_smc()`. Without the three arguments of
        the inner kernel the entry uses the default kernel of
        `~~blackro.smc.inner_kernel_tuning()`.
    mcmc_init_fn
        Builds the state of the inner kernel.
    mcmc_parameters
        The parameters of the inner kernel, each an array with a leading axis of length 1 or
        `num_particles`.
    resampling_fn
        A resampling function of `blackjax.smc.resampling`. The entry also resamples the final
        particles with it.
    **parameters
        The other arguments of `blackjax.adaptive_tempered_smc`, for example `num_mcmc_steps`
        and `root_solver`, with BlackJAX's defaults, and those of its `**extra_parameters`.

    Returns
    -------
    SMC
        An object whose `run(rng_key, *model_args, **model_kwargs)` returns an
        `~~blackro.smc.SMCResult`.

    Raises
    ------
    TypeError
        For a keyword that `blackjax.adaptive_tempered_smc` does not take, for an inner kernel
        that is given in part, and for a size that is not an integer.
    ValueError
        For fewer than 2 particles, and for `max_iterations` below 1.

    Examples
    --------
    ```python
    smc = blackro.adaptive_tempered_smc(model, num_particles=2_000)
    result = jax.jit(smc.run)(random.key(0), x, y)
    result.log_evidence, result.converged, result.num_iterations
    ```
    """
    return _tempering(
        adaptive_tempered_smc.__name__,
        model,
        blackjax.adaptive_tempered_smc,
        num_particles=num_particles,
        max_iterations=max_iterations,
        mcmc_step_fn=mcmc_step_fn,
        mcmc_init_fn=mcmc_init_fn,
        mcmc_parameters=mcmc_parameters,
        resampling_fn=resampling_fn,
        parameters=dict(parameters, target_ess=target_ess),
    )


def persistent_sampling_smc(
    model: Model,
    *,
    schedule: ArrayLike,
    num_particles: int,
    mcmc_step_fn: StepFn | None = None,
    mcmc_init_fn: InitFn | None = None,
    mcmc_parameters: dict[str, Any] | None = None,
    resampling_fn: ResamplingFn = resampling.systematic,
    **parameters: Any,
) -> SMC:
    """Run `blackjax.persistent_sampling_smc` on a NumPyro model, with a fixed schedule.

    Persistent sampling keeps the particles of all iterations and weights them together, so an
    iteration resamples from all of them.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    schedule
        The tempering parameters of the iterations, increasing, one per iteration. The start
        at 0 is not part of it, and the last value is exactly 1. BlackJAX's `n_schedule` is
        its length.
    num_particles
        Number of particles of one iteration.
    mcmc_step_fn
        The inner kernel, as in `~~blackro.smc.tempered_smc()`. Without the three arguments of
        the inner kernel the entry uses the default kernel of
        `~~blackro.smc.inner_kernel_tuning()`.
    mcmc_init_fn
        Builds the state of the inner kernel.
    mcmc_parameters
        The parameters of the inner kernel, each an array with a leading axis of length 1 or
        `num_particles`.
    resampling_fn
        A resampling function of `blackjax.smc.resampling`.
    **parameters
        The other arguments of `blackjax.persistent_sampling_smc`, for example
        `num_mcmc_steps`, with BlackJAX's defaults.

    Returns
    -------
    SMC
        An object whose `run(rng_key, *model_args, **model_kwargs)` returns an
        `~~blackro.smc.SMCResult`.

    Raises
    ------
    TypeError
        For a keyword that `blackjax.persistent_sampling_smc` does not take, `n_schedule`
        included, for an inner kernel that is given in part, and for a size that is not an
        integer.
    ValueError
        If the schedule decreases, has a negative or `NaN` value, or does not end at exactly 1,
        and for fewer than 2 particles.

    Notes
    -----
    - The state holds `len(schedule) + 1` copies of the particles.
    - `samples` are the particles of the last iteration, which BlackJAX resampled and moved at
      tempering parameter 1. `result.state.persistent_particles` and
      `result.state.persistent_weights` hold the larger weighted sample of all iterations.
    - A poor schedule shows in the log evidence first, as for `~~blackro.smc.tempered_smc()`.

    Examples
    --------
    ```python
    schedule = jnp.geomspace(1e-3, 1.0, 20)
    smc = blackro.persistent_sampling_smc(model, schedule=schedule, num_particles=1_000)
    result = smc.run(random.key(0), x, y)
    ```
    """
    return _tempering(
        persistent_sampling_smc.__name__,
        model,
        blackjax.persistent_sampling_smc,
        num_particles=num_particles,
        schedule=schedule,
        mcmc_step_fn=mcmc_step_fn,
        mcmc_init_fn=mcmc_init_fn,
        mcmc_parameters=mcmc_parameters,
        resampling_fn=resampling_fn,
        parameters=parameters,
    )


def adaptive_persistent_sampling_smc(
    model: Model,
    *,
    num_particles: int,
    max_iterations: int,
    mcmc_step_fn: StepFn | None = None,
    mcmc_init_fn: InitFn | None = None,
    mcmc_parameters: dict[str, Any] | None = None,
    resampling_fn: ResamplingFn = resampling.systematic,
    **parameters: Any,
) -> SMC:
    """Run `blackjax.adaptive_persistent_sampling_smc` on a NumPyro model.

    Persistent sampling whose schedule follows the effective sample size of the particles of
    all iterations.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    num_particles
        Number of particles of one iteration.
    max_iterations
        Largest number of iterations, required as in BlackJAX because it sizes the memory.
        BlackJAX does not enforce it and this entry does: a run that reaches it below
        tempering parameter 1 has `converged=False`.
    mcmc_step_fn
        The inner kernel, as in `~~blackro.smc.tempered_smc()`. Without the three arguments of
        the inner kernel the entry uses the default kernel of
        `~~blackro.smc.inner_kernel_tuning()`.
    mcmc_init_fn
        Builds the state of the inner kernel.
    mcmc_parameters
        The parameters of the inner kernel, each an array with a leading axis of length 1 or
        `num_particles`.
    resampling_fn
        A resampling function of `blackjax.smc.resampling`.
    **parameters
        The other arguments of `blackjax.adaptive_persistent_sampling_smc`, for example
        `target_ess` and `num_mcmc_steps`, with BlackJAX's defaults.

    Returns
    -------
    SMC
        An object whose `run(rng_key, *model_args, **model_kwargs)` returns an
        `~~blackro.smc.SMCResult`.

    Raises
    ------
    TypeError
        For a keyword that `blackjax.adaptive_persistent_sampling_smc` does not take, for an
        inner kernel that is given in part, and for a size that is not an integer.
    ValueError
        For fewer than 2 particles, and for `max_iterations` below 1.

    Notes
    -----
    - The state holds `max_iterations + 1` copies of the particles, also when the run stops early.
    - `target_ess` is in units of `num_particles` and may exceed 1, because the effective sample
      size counts the particles of all iterations. With BlackJAX's default of 3 the first three
      iterations stay at tempering parameter 0, so set `max_iterations` well above `target_ess`.
    - `samples` are the particles of the last iteration, as for
      `~~blackro.smc.persistent_sampling_smc()`.

    Examples
    --------
    ```python
    smc = blackro.adaptive_persistent_sampling_smc(model, num_particles=1_000, max_iterations=60)
    result = smc.run(random.key(0), x, y)
    ```
    """
    return _tempering(
        adaptive_persistent_sampling_smc.__name__,
        model,
        blackjax.adaptive_persistent_sampling_smc,
        num_particles=num_particles,
        max_iterations=max_iterations,
        mcmc_step_fn=mcmc_step_fn,
        mcmc_init_fn=mcmc_init_fn,
        mcmc_parameters=mcmc_parameters,
        resampling_fn=resampling_fn,
        parameters=parameters,
    )


def inner_kernel_tuning(
    model: Model,
    *,
    smc_algorithm: GenerateSamplingAPI,
    num_particles: int,
    schedule: ArrayLike | None = None,
    max_iterations: int | None = None,
    mcmc_step_fn: StepFn | None = None,
    mcmc_init_fn: InitFn | None = None,
    mcmc_parameter_update_fn: Callable[..., dict[str, Any]] | None = None,
    initial_parameter_value: dict[str, Any] | None = None,
    resampling_fn: ResamplingFn = resampling.systematic,
    **parameters: Any,
) -> SMC:
    """Run `blackjax.inner_kernel_tuning` on a NumPyro model.

    The wrapper computes the parameters of the inner kernel again from the particles after
    every iteration of the algorithm that it wraps.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    smc_algorithm
        The BlackJAX algorithm to wrap, as in BlackJAX: `blackjax.tempered_smc`,
        `blackjax.adaptive_tempered_smc`, `blackjax.persistent_sampling_smc` or
        `blackjax.adaptive_persistent_sampling_smc`.
    num_particles
        Number of particles.
    schedule
        The tempering parameters of the iterations, ending at exactly 1; for a wrapped
        algorithm with a fixed schedule, and only then.
    max_iterations
        Largest number of iterations; for a wrapped algorithm that sets its own schedule, and
        only then. It has no default here.
    mcmc_step_fn
        The inner kernel, called as `mcmc_step_fn(rng_key, state, logdensity_fn, **parameters)`.
        Without the four arguments of the inner kernel the entry uses the default kernel, see
        *Notes*.
    mcmc_init_fn
        Builds the state of the inner kernel, called as `mcmc_init_fn(position, logdensity_fn)`.
    mcmc_parameter_update_fn
        Called as `mcmc_parameter_update_fn(rng_key, state, info)` with the state and the info
        of the wrapped algorithm after an iteration; returns the parameters of the inner kernel
        for the next one, in the format of `mcmc_parameters`.
    initial_parameter_value
        The parameters of the inner kernel for the first iteration.
    resampling_fn
        A resampling function of `blackjax.smc.resampling`.
    **parameters
        `num_mcmc_steps` of `blackjax.inner_kernel_tuning`, and the arguments of
        `smc_algorithm`, for example `target_ess`, which `blackjax.adaptive_tempered_smc`
        requires.

    Returns
    -------
    SMC
        An object whose `run(rng_key, *model_args, **model_kwargs)` returns an
        `~~blackro.smc.SMCResult`. Its `parameters` are the tuned parameters after the last
        iteration.

    Raises
    ------
    TypeError
        For a keyword that neither `blackjax.inner_kernel_tuning` nor `smc_algorithm` takes,
        a required argument of `smc_algorithm` that is missing, an inner kernel that is given
        in part, a `schedule` or `max_iterations` that `smc_algorithm` does not use, and a size
        that is not an integer.
    ValueError
        If `smc_algorithm` is not one of the four algorithms, for fewer than 2 particles, for
        `max_iterations` below 1, and if the schedule decreases, has a negative or `NaN` value,
        or does not end at exactly 1.

    Notes
    -----
    - The default inner kernel is HMC with 4 integration steps. After every iteration its inverse
      mass matrix is the diagonal of the variances of the particles, so the step size of 0.25 is
      in units of their standard deviation.
    - The update function does not see the previous parameters, so it cannot adapt a step size
      from the acceptance rate.
    - Wrappers cannot be nested: `smc_returns_state_with_parameter_override` is not an argument.

    Examples
    --------
    The default kernel with more inner steps:

    ```python
    smc = blackro.inner_kernel_tuning(
        model,
        smc_algorithm=blackjax.adaptive_tempered_smc,
        num_particles=2_000,
        max_iterations=200,
        target_ess=0.5,
        num_mcmc_steps=20,
    )
    result = smc.run(random.key(0), x, y)
    result.parameters["inverse_mass_matrix"]
    ```
    """
    kernel = dict(
        mcmc_step_fn=mcmc_step_fn,
        mcmc_init_fn=mcmc_init_fn,
        mcmc_parameter_update_fn=mcmc_parameter_update_fn,
        initial_parameter_value=initial_parameter_value,
    )
    return _wrapped(
        inner_kernel_tuning.__name__,
        model,
        blackjax.inner_kernel_tuning,
        smc_algorithm,
        num_particles=num_particles,
        schedule=schedule,
        max_iterations=max_iterations,
        kernel=kernel if _together(inner_kernel_tuning.__name__, kernel) else None,
        resampling_fn=resampling_fn,
        parameters=parameters,
        wrapper_sets=(Tempering.MCMC_PARAMETERS, Tempering.NESTED),
    )


def pretuning(
    model: Model,
    *,
    smc_algorithm: GenerateSamplingAPI,
    num_particles: int,
    schedule: ArrayLike | None = None,
    max_iterations: int | None = None,
    resampling_fn: ResamplingFn = resampling.systematic,
    **parameters: Any,
) -> SMC:
    """Run `blackjax.pretuning` on a NumPyro model.

    The wrapper keeps one value per particle of the tuned parameters of the inner kernel.
    Before every iteration each particle takes one trial step, and the values are resampled by
    how far that step moved.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    smc_algorithm
        The BlackJAX algorithm to wrap, as in BlackJAX: `blackjax.tempered_smc` or
        `blackjax.adaptive_tempered_smc`.
    num_particles
        Number of particles.
    schedule
        The tempering parameters of the iterations, ending at exactly 1; for
        `blackjax.tempered_smc`, and only then.
    max_iterations
        Largest number of iterations; for `blackjax.adaptive_tempered_smc`, and only then. It
        has no default here.
    resampling_fn
        A resampling function of `blackjax.smc.resampling`. The entry also resamples the final
        particles with it.
    **parameters
        The arguments of `blackjax.pretuning`, all required as in BlackJAX: `mcmc_step_fn`,
        `mcmc_init_fn`, `num_mcmc_steps`, `initial_parameter_value` and `pretune_fn`; and the
        arguments of `smc_algorithm`, for example `target_ess`.

    Returns
    -------
    SMC
        An object whose `run(rng_key, *model_args, **model_kwargs)` returns an
        `~~blackro.smc.SMCResult`. Its `parameters` are the parameters after the last
        iteration, the tuned ones with one value per particle.

    Raises
    ------
    TypeError
        For a keyword that neither `blackjax.pretuning` nor `smc_algorithm` takes, a required
        argument that is missing, a `schedule` or `max_iterations` that `smc_algorithm` does not
        use, and a size that is not an integer.
    ValueError
        If `smc_algorithm` is not one of the two tempered algorithms, for fewer than 2
        particles, for `max_iterations` below 1, and if the schedule decreases, has a negative
        or `NaN` value, or does not end at exactly 1.

    Notes
    -----
    - `pretune_fn` comes from `blackjax.smc.pretuning.build_pretune`. Its `alpha` and
      `sigma_parameters` depend on the scale of the posterior, so they have no default.
    - In `initial_parameter_value` a tuned parameter has a leading axis of `num_particles`.
      BlackJAX's default measure needs a shared dense inverse mass matrix of shape `(1, d, d)`
      for a model with `d` unconstrained parameters.
    - The persistent samplers cannot be wrapped.

    Examples
    --------
    One HMC step size per particle on a model with two parameters:

    ```python
    step, init = blackjax.hmc.build_kernel(), blackjax.hmc.init
    pretune_fn = blackjax.smc.pretuning.build_pretune(
        init,
        step,
        alpha=1e-4,
        sigma_parameters={"step_size": 0.05},
        n_particles=1_000,
        positive_parameters=["step_size"],
    )
    smc = blackro.pretuning(
        model,
        smc_algorithm=blackjax.adaptive_tempered_smc,
        num_particles=1_000,
        max_iterations=200,
        target_ess=0.5,
        mcmc_step_fn=step,
        mcmc_init_fn=init,
        num_mcmc_steps=10,
        initial_parameter_value={
            "step_size": jnp.geomspace(0.01, 1.0, 1_000),
            "inverse_mass_matrix": 0.1 * jnp.eye(2)[None],
            "num_integration_steps": jnp.array([10]),
        },
        pretune_fn=pretune_fn,
    )
    result = smc.run(random.key(0), obs)
    ```
    """
    entry = pretuning.__name__
    if _row(entry, smc_algorithm).persistent:
        msg = f"{entry}() wraps blackjax.tempered_smc and blackjax.adaptive_tempered_smc only"
        raise ValueError(msg)
    return _wrapped(
        entry,
        model,
        blackjax.pretuning,
        smc_algorithm,
        num_particles=num_particles,
        schedule=schedule,
        max_iterations=max_iterations,
        kernel={},
        resampling_fn=resampling_fn,
        parameters=parameters,
        wrapper_sets=(Tempering.MCMC_PARAMETERS, Tempering.UPDATE_PARTICLES_FN),
    )


def _tempering(
    entry: str,
    model: Model,
    algorithm: GenerateSamplingAPI,
    *,
    num_particles: int,
    schedule: ArrayLike | None = None,
    max_iterations: int | None = None,
    mcmc_step_fn: StepFn | None,
    mcmc_init_fn: InitFn | None,
    mcmc_parameters: dict[str, Any] | None,
    resampling_fn: ResamplingFn,
    parameters: dict[str, Any],
) -> SMC:
    """Build one of the four tempering algorithms, with the caller's inner kernel or without."""
    row = _row(entry, algorithm)
    num_iterations, schedule = _iterations(entry, row, schedule, max_iterations, num_particles)
    sizes = row.sizes(num_iterations)
    kernel = dict(
        mcmc_step_fn=mcmc_step_fn, mcmc_init_fn=mcmc_init_fn, mcmc_parameters=mcmc_parameters
    )
    fixed = dict(kernel, resampling_fn=resampling_fn)
    declared = _declared(row)
    taken = {*fixed, *sizes}
    check_keywords(
        entry,
        parameters,
        set(declared) - taken,
        [name for name, required in declared.items() if required and name not in taken],
    )
    if not _together(entry, kernel):
        return _wrapped(
            entry,
            model,
            blackjax.inner_kernel_tuning,
            algorithm,
            num_particles=num_particles,
            schedule=schedule,
            max_iterations=max_iterations,
            kernel=None,
            resampling_fn=resampling_fn,
            parameters=parameters,
            wrapper_sets=(Tempering.MCMC_PARAMETERS, Tempering.NESTED),
        )

    def build(
        particles: Position, logprior_fn: LogDensityFn, loglikelihood_fn: LogDensityFn
    ) -> Any:
        return algorithm(logprior_fn, loglikelihood_fn, **fixed, **parameters, **sizes)

    return SMC(
        model,
        num_particles,
        row,
        build,
        schedule=schedule,
        num_iterations=num_iterations,
        resampling_fn=resampling_fn,
        mcmc_parameters=mcmc_parameters,
    )


def _wrapped(
    entry: str,
    model: Model,
    wrapper: GenerateSamplingAPI,
    algorithm: GenerateSamplingAPI,
    *,
    num_particles: int,
    schedule: ArrayLike | None,
    max_iterations: int | None,
    kernel: dict[str, Any] | None,
    resampling_fn: ResamplingFn,
    parameters: dict[str, Any],
    wrapper_sets: tuple[str, ...],
) -> SMC:
    """Build a tempering algorithm inside a BlackJAX wrapper; `kernel=None` is the default."""
    row = _row(entry, algorithm)
    num_iterations, schedule = _iterations(entry, row, schedule, max_iterations, num_particles)
    sizes = row.sizes(num_iterations)
    default = kernel is None
    if kernel is None:
        kernel = dict(
            mcmc_step_fn=blackjax.hmc.build_kernel(),
            mcmc_init_fn=blackjax.hmc.init,
            mcmc_parameter_update_fn=lambda rng_key, state, info: _hmc_parameters(state.particles),
            initial_parameter_value=None,
        )
    fixed = dict(kernel, resampling_fn=resampling_fn)
    # The wrapper hands its own arguments and its `**extra_parameters` to the algorithm.
    declared = {**_declared(row), **keywords(wrapper.differentiable, skip=3)}
    taken = {*fixed, *sizes, *wrapper_sets}
    check_keywords(
        entry,
        parameters,
        set(declared) - taken,
        [name for name, required in declared.items() if required and name not in taken],
    )

    def build(
        particles: Position, logprior_fn: LogDensityFn, loglikelihood_fn: LogDensityFn
    ) -> Any:
        initial = dict(initial_parameter_value=_hmc_parameters(particles)) if default else {}
        arguments = {**fixed, **initial, **parameters, **sizes}
        return wrapper(algorithm, logprior_fn, loglikelihood_fn, **arguments)

    return SMC(
        model,
        num_particles,
        row,
        build,
        schedule=schedule,
        num_iterations=num_iterations,
        resampling_fn=resampling_fn,
        mcmc_parameters=None,
    )


def _row(entry: str, algorithm: GenerateSamplingAPI) -> _Row:
    """Find the row of an algorithm, or raise `ValueError`."""
    for row in _TABLE:
        if row.algorithm is algorithm:
            return row
    msg = (
        f"{entry}() wraps blackjax.tempered_smc, blackjax.adaptive_tempered_smc, "
        "blackjax.persistent_sampling_smc or blackjax.adaptive_persistent_sampling_smc, "
        f"got {algorithm!r}"
    )
    raise ValueError(msg)


def _declared(row: _Row) -> dict[str, bool]:
    """Read the keywords of a tempering algorithm, with those of its `**extra_parameters`."""
    declared = keywords(row.algorithm.differentiable, skip=2)
    return declared if row.extra is None else {**keywords(row.extra, skip=2), **declared}


def _iterations(
    entry: str,
    row: _Row,
    schedule: ArrayLike | None,
    max_iterations: int | None,
    num_particles: int,
) -> tuple[int, np.ndarray | None]:
    """Size the loop: the length of a fixed schedule, or the cap of an adaptive one."""
    # One particle has no weights to compare, and returns a wrong evidence.
    if operator.index(num_particles) < SMC_MIN_PARTICLES:
        msg = f"{entry}() needs at least {SMC_MIN_PARTICLES} particles, got {num_particles}"
        raise ValueError(msg)
    if row.adaptive:
        if schedule is not None or max_iterations is None:
            msg = (
                f"{entry}() needs max_iterations and takes no schedule: the algorithm sets its own"
            )
            raise TypeError(msg)
        if operator.index(max_iterations) < 1:
            msg = f"{entry}() needs max_iterations of at least 1, got {max_iterations}"
            raise ValueError(msg)
        return operator.index(max_iterations), None
    if schedule is None or max_iterations is not None:
        msg = f"{entry}() needs schedule and takes no max_iterations: the schedule is the caller's"
        raise TypeError(msg)
    # NumPy, so that an entry can also be built inside a traced function.
    schedule = np.asarray(schedule, float)
    # A negative, `NaN` or decreasing value returns a wrong evidence with `converged=True`.
    increasing = schedule.ndim == 1 and bool((np.diff(schedule, prepend=0.0) >= 0).all())
    if not increasing or schedule.size == 0 or schedule[-1] != 1:
        msg = (
            f"{entry}() needs a schedule with one axis that does not decrease, from 0 or above "
            f"to exactly 1, got {schedule} with the last value {np.ravel(schedule)[-1:].tolist()}"
        )
        raise ValueError(msg)
    return schedule.size, schedule


def _together(entry: str, kernel: dict[str, Any]) -> bool:
    """Tell whether the caller gave an inner kernel, and fail for a part of one."""
    given = [name for name, value in kernel.items() if value is not None]
    if given:
        check_keywords(entry, given, kernel, kernel)
    return bool(given)


def _hmc_parameters(particles: Position) -> dict[str, Any]:
    """Tune the default inner kernel to the variances of the particles."""
    parameters = dict(
        step_size=Tempering.STEP_SIZE,
        inverse_mass_matrix=inverse_mass_matrix_from_particles(particles),
        num_integration_steps=Tempering.NUM_INTEGRATION_STEPS,
    )
    # BlackJAX types the dictionary of parameters as one array.
    return extend_params(parameters)  # ty: ignore[invalid-argument-type, invalid-explicit-return]
