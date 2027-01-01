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
"""Nested sampling with BlackJAX on NumPyro models.

`blackro.<name>(model, ...)` returns a `~~blackro.ns.NS`. Its `run` draws the live points from the
prior and returns posterior draws and the log evidence.
"""

import operator
from typing import Any, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
from blackjax import GenerateSamplingAPI
from blackjax.ns import utils
from jax import Array, lax, random
from jax.scipy.special import logsumexp

from blackro.names import (
    NS_INNER_STEPS_PER_DIMENSION,
    NS_LIVE_PER_DELETE,
    NS_MIN_INNER_STEPS,
    NS_VOLUME_PATHS,
)
from blackro.typing import Model, PyTree, Sites
from blackro.util import check_keywords, keywords, mark_unconverged, prior_and_likelihood

# State of the algorithm, buffer of dead points, iteration.
_Carry = tuple[PyTree, PyTree, Array]


class _Points(NamedTuple):
    """The points of a run and their weights; `info` of `NSResult`."""

    particles: PyTree
    log_weights: Array


class NSResult(NamedTuple):
    """Result of `~~blackro.ns.NS.run`; every leaf is an array.

    Attributes
    ----------
    samples
        The sites of the model with one leading axis of `num_draws` equally weighted posterior
        draws: the constrained latent sites and the deterministic sites. Marked when the run
        did not converge: a floating-point site is `NaN`, and a site of another type holds the
        smallest value of its type (`False` for a boolean site).
    log_evidence
        Estimate of the log evidence of the model: the mean over 100 simulated sequences of
        prior volumes. Also returned when the run did not converge.
    log_evidence_sd
        Standard deviation of the log evidence over the simulated sequences of prior volumes.
        It does not contain the error of the inner sampler.
    ess
        Effective sample size of the weighted points, as `blackjax.ns.utils.ess` computes it.
    converged
        Whether the live points hold less than `exp(tolerance)` times the evidence of the dead
        points. `False` when `max_iterations` stopped the run.
    num_iterations
        Number of iterations of the algorithm.
    state
        The state of the algorithm as BlackJAX left it, unconstrained: the live points in
        `particles` and BlackJAX's own running evidence in `integrator`.
    info
        The points of the run, with a leading axis of `max_iterations * num_delete + num_live`
        rows. `info.particles` is BlackJAX's `StateWithLogLikelihood` (`position`,
        `logdensity`, `loglikelihood`, `loglikelihood_birth`), unconstrained: the dead points
        of iteration `i` from row `i * num_delete` on, and the final live points in the last
        `num_live` rows. `info.log_weights` is the log weight of every row, the mean over the
        simulated sequences. A row that the run did not use is `NaN` and has the log weight
        `-inf`.
    """

    samples: Sites
    log_evidence: Array
    log_evidence_sd: Array
    ess: Array
    converged: Array
    num_iterations: Array
    state: PyTree
    info: _Points


class NS:
    """A nested sampler of BlackJAX on a NumPyro model, ready to run.

    Build it with `~~blackro.ns.nss()` or `~~blackro.ns.nsswig()`. The constructor can change. For
    a sampler without an entry, use `~~blackro.util.prior_and_likelihood()`.

    Parameters
    ----------
    model
        NumPyro model.
    algorithm
        `blackjax.nss` or `blackjax.nsswig`.
    num_live
        Number of live points.
    num_draws
        Number of posterior draws in the result.
    tolerance
        Log of the evidence ratio of live to dead points at which the run stops.
    max_iterations
        Cap on the iterations.
    num_inner_steps
        Number of inner steps for a new point, or `None` to set it from the dimension.
    num_delete
        Number of points that an iteration replaces.
    parameters
        Other arguments of `algorithm`.

    Attributes
    ----------
    model
        The NumPyro model.
    num_live
        Number of live points.
    """

    def __init__(
        self,
        model: Model,
        algorithm: GenerateSamplingAPI,
        *,
        num_live: int,
        num_draws: int,
        tolerance: float,
        max_iterations: int,
        num_inner_steps: int | None,
        num_delete: int,
        parameters: dict[str, Any],
    ) -> None:
        self.model = model
        self.num_live = num_live
        self._algorithm = algorithm
        self._num_draws = num_draws
        self._tolerance = tolerance
        self._max_iterations = max_iterations
        self._num_inner_steps = num_inner_steps
        self._num_delete = num_delete
        self._parameters = parameters

    def run(self, rng_key: Array, *model_args: Any, **model_kwargs: Any) -> NSResult:
        """Draw the live points from the prior and compress them to the posterior.

        Parameters
        ----------
        rng_key
            PRNG key for the live points, the iterations, the simulated volumes and the
            posterior draws.
        *model_args
            Positional arguments of the model.
        **model_kwargs
            Keyword arguments of the model.

        Returns
        -------
        NSResult
            The posterior draws on the sites of the model, the log evidence with its standard
            deviation, whether the run converged, and the points of the run.

        Raises
        ------
        ValueError
            If `~~blackro.util.prior_and_likelihood()` rejects the model.

        Notes
        -----
        `run` can be wrapped in `jax.jit`, and in `jax.vmap` over keys. A compiled function cannot
        raise, so check `converged`.
        """
        key_prior, key_init, key_loop, key_weights, key_draws = random.split(rng_key, 5)
        particles, logprior_fn, loglikelihood_fn, postprocess_fn = prior_and_likelihood(
            key_prior, self.model, self.num_live, model_args, model_kwargs
        )
        num_inner_steps = self._num_inner_steps
        if num_inner_steps is None:
            dimension = sum(leaf[0].size for leaf in jax.tree.leaves(particles))
            num_inner_steps = max(NS_MIN_INNER_STEPS, NS_INNER_STEPS_PER_DIMENSION * dimension)
        # BlackJAX types the state and the info as plain tuples.
        algorithm: Any = self._algorithm(
            logprior_fn,
            loglikelihood_fn,
            num_inner_steps=num_inner_steps,
            num_delete=self._num_delete,
            **self._parameters,
        )
        state = algorithm.init(particles, rng_key=key_init)
        shape = (self._max_iterations, self._num_delete)
        # A row that the loop does not reach stays NaN.
        dead = jax.tree.map(
            lambda leaf: jnp.full(shape + leaf.shape[1:], jnp.nan, leaf.dtype), state.particles
        )

        def remaining(state: PyTree) -> Array:
            return state.integrator.logZ_live - state.integrator.logZ

        def unfinished(carry: _Carry) -> Array:
            state, _, i = carry
            return (i < self._max_iterations) & (remaining(state) > self._tolerance)

        def body(carry: _Carry) -> _Carry:
            state, dead, i = carry
            state, info = algorithm.step(random.fold_in(key_loop, i), state)
            dead = jax.tree.map(lambda buffer, row: buffer.at[i].set(row), dead, info.particles)
            return state, dead, i + 1

        start = (state, dead, jnp.zeros((), int))
        state, dead, num_iterations = lax.while_loop(unfinished, body, start)
        # Not `num_iterations < max_iterations`: the last allowed iteration can converge.
        converged = remaining(state) <= self._tolerance
        points = jax.tree.map(
            lambda buffer, live: jnp.concatenate([buffer.reshape(-1, *live.shape[1:]), live]),
            dead,
            state.particles,
        )
        used = jnp.repeat(jnp.arange(self._max_iterations) < num_iterations, self._num_delete)
        used = jnp.concatenate([used, jnp.ones(self.num_live, bool)])
        log_weights = _log_weights(key_weights, points, used)
        log_evidence = logsumexp(log_weights, axis=0)
        # As `blackjax.ns.utils.ess` and `blackjax.ns.utils.sample`, which cannot be traced.
        log_weight = log_weights.mean(axis=1)
        scaled = log_weight - log_weight.max()
        index = random.choice(key_draws, len(scaled), (self._num_draws,), p=jnp.exp(scaled))
        draws = jax.tree.map(lambda leaf: leaf[index], points.position)
        samples = jax.vmap(postprocess_fn)(draws)
        return NSResult(
            samples={k: mark_unconverged(converged, v) for k, v in samples.items()},
            log_evidence=log_evidence.mean(),
            log_evidence_sd=log_evidence.std(),
            ess=jnp.exp(2 * logsumexp(scaled) - logsumexp(2 * scaled)),
            converged=converged,
            num_iterations=num_iterations,
            state=state,
            info=_Points(points, log_weight),
        )


def nss(
    model: Model,
    *,
    num_live: int = 1_000,
    num_draws: int = 4_000,
    tolerance: float = -3.0,
    max_iterations: int = 2_000,
    num_inner_steps: int | None = None,
    num_delete: int | None = None,
    **parameters: Any,
) -> NS:
    """Nested slice sampling, `blackjax.nss`, on a NumPyro model.

    The inner sampler moves a point along a random direction that the covariance of the live
    points shapes (hit-and-run slice sampling).

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    num_live
        Number of live points. The standard deviation of the log evidence falls with its
        square root. It must be well above the number of parameters, because the inner sampler
        takes its widths from the live points.
    num_draws
        Number of posterior draws in `samples`, resampled from the weighted points.
    tolerance
        The run stops when the log of the evidence that the live points hold, minus the log
        of the evidence of the dead points, is at most this value.
    max_iterations
        Cap on the iterations; it sizes the buffer of dead points. The run needs about
        `num_live / num_delete` iterations per nat of information that the data add to the
        prior, and 4 to 8 nats more to meet the default `tolerance`, so the defaults cover
        about 90 nats.
    num_inner_steps
        BlackJAX's number of slice steps for a new point. The default is `max(5, 2 * d)` for
        `d` unconstrained dimensions, which is the advice of BlackJAX's docstring.
    num_delete
        BlackJAX's number of points that an iteration replaces. The default is
        `num_live // 20`. It must be less than `num_live`.
    **parameters
        Other arguments of `blackjax.nss`, for example `max_steps` and `max_shrinkage`, the
        caps on the expansions and the shrinkages of one slice.

    Returns
    -------
    NS
        Call its `run(rng_key, *model_args, **model_kwargs)` for a `~~blackro.ns.NSResult`.

    Raises
    ------
    TypeError
        If `blackjax.nss` does not take a keyword, and for a size that is not an integer.
    ValueError
        If `num_delete` is not between 1 and `num_live - 1`, and for a size below 1.

    Notes
    -----
    - Every latent site must be continuous and have a proper prior, because the live points
      start as draws from the prior. See `~~blackro.util.prior_and_likelihood()`.
    - Check `converged`. When `max_iterations` stops the run, `samples` are marked, and
      `log_evidence` and `ess` show how far it got. Run again with a larger `max_iterations`.
    - `log_evidence_sd` covers the uncertainty of the prior volumes and not the error of the
      inner sampler. With 30 parameters or more, increase `num_inner_steps` and compare.
    - The run holds `max_iterations * num_delete + num_live` points in memory, and 100
      simulated volumes for each, also when it stops early.

    Examples
    --------
    ```python
    ns = blackro.nss(model, num_live=1_000)
    result = jax.jit(ns.run)(random.key(0), x, y)
    result.log_evidence, result.log_evidence_sd, result.converged
    ```

    BlackJAX's utilities take the points of the run without the unused rows:

    ```python
    keep = ~jnp.isnan(result.info.particles.loglikelihood)
    points = jax.tree.map(lambda leaf: leaf[keep], result.info.particles)
    run = blackjax.ns.base.NSInfo(points, None)
    blackjax.ns.utils.log_weights(random.key(1), run)
    ```
    """
    return _entry(
        "nss",
        blackjax.nss,
        model,
        num_delete,
        parameters,
        num_live=num_live,
        num_draws=num_draws,
        tolerance=tolerance,
        max_iterations=max_iterations,
        num_inner_steps=num_inner_steps,
    )


def nsswig(
    model: Model,
    *,
    num_live: int = 1_000,
    num_draws: int = 4_000,
    tolerance: float = -3.0,
    max_iterations: int = 2_000,
    num_inner_steps: int | None = None,
    num_delete: int | None = None,
    **parameters: Any,
) -> NS:
    """Nested slice-within-Gibbs sampling, `blackjax.nsswig`, on a NumPyro model.

    The inner sampler moves a point along one coordinate after the other, with a width from
    the spread of the live points. One inner step is a sweep over all coordinates, so a run is
    slower than `~~blackro.ns.nss()` with the same `num_inner_steps`. It suits a posterior whose
    unconstrained sites are close to independent.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    num_live
        Number of live points.
    num_draws
        Number of posterior draws in `samples`, resampled from the weighted points.
    tolerance
        The run stops when the log of the evidence that the live points hold, minus the log
        of the evidence of the dead points, is at most this value.
    max_iterations
        Cap on the iterations; it sizes the buffer of dead points.
    num_inner_steps
        BlackJAX's number of sweeps for a new point. The default is `max(5, 2 * d)` for `d`
        unconstrained dimensions, as for `~~blackro.ns.nss()`.
    num_delete
        BlackJAX's number of points that an iteration replaces. The default is
        `num_live // 20`. It must be less than `num_live`.
    **parameters
        Other arguments of `blackjax.nsswig`, for example `max_steps` and `coordinate_order`.

    Returns
    -------
    NS
        Call its `run(rng_key, *model_args, **model_kwargs)` for a `~~blackro.ns.NSResult`.

    Raises
    ------
    TypeError
        If `blackjax.nsswig` does not take a keyword, and for a size that is not an integer.
    ValueError
        If `num_delete` is not between 1 and `num_live - 1`, and for a size below 1.

    Notes
    -----
    The notes of `~~blackro.ns.nss()` apply.

    Examples
    --------
    ```python
    ns = blackro.nsswig(model, num_live=1_000, num_inner_steps=2)
    result = jax.jit(ns.run)(random.key(0), x, y)
    ```
    """
    return _entry(
        "nsswig",
        blackjax.nsswig,
        model,
        num_delete,
        parameters,
        num_live=num_live,
        num_draws=num_draws,
        tolerance=tolerance,
        max_iterations=max_iterations,
        num_inner_steps=num_inner_steps,
    )


def _entry(
    entry: str,
    algorithm: GenerateSamplingAPI,
    model: Model,
    num_delete: int | None,
    parameters: dict[str, Any],
    *,
    num_live: int,
    **settings: Any,
) -> NS:
    """Check the call of an entry and build its sampler."""
    check_keywords(entry, parameters, keywords(algorithm.differentiable, skip=2))
    sizes = dict(num_live=num_live, num_draws=settings["num_draws"])
    sizes["max_iterations"] = settings["max_iterations"]
    for name, value in sizes.items():
        if operator.index(value) < 1:
            msg = f"{entry}() needs {name} of at least 1, got {value}"
            raise ValueError(msg)
    if num_delete is None:
        num_delete = max(1, num_live // NS_LIVE_PER_DELETE)
    # With no survivor BlackJAX has no start for the new points and returns a wrong evidence.
    if not 0 < operator.index(num_delete) < num_live:
        msg = f"{entry}() needs 0 < num_delete < num_live, got {num_delete} and {num_live}"
        raise ValueError(msg)
    return NS(
        model,
        algorithm,
        num_live=num_live,
        num_delete=num_delete,
        parameters=parameters,
        **settings,
    )


def _log_weights(rng_key: Array, points: PyTree, used: Array) -> Array:
    """Compute `blackjax.ns.utils.log_weights` on a padded run inside a trace.

    BlackJAX's function selects with a boolean mask, which cannot be traced.
    """
    # An unused row is born and dies at infinity, so it sorts last and is never alive.
    death = jnp.where(used, points.loglikelihood, jnp.inf)
    birth = jnp.where(used, points.loglikelihood_birth, jnp.inf)
    order = jnp.argsort(death)
    death, birth, used = death[order], birth[order], used[order, None]
    # Live points at a death: the births before it minus the deaths before it.
    level = jnp.concatenate([birth, death])
    change = jnp.repeat(jnp.array([1, -1]), len(order))
    events = jnp.lexsort((change, level, ~jnp.isnan(level)))
    alive = jnp.maximum(jnp.cumsum(change[events]), 0)
    num_live = alive[jnp.argsort(events)[len(order) :]] + 1
    # Each column is one simulated sequence of log prior volumes.
    uniform = random.uniform(rng_key, (len(order), NS_VOLUME_PATHS))
    log_volume = jnp.cumsum(jnp.log1p(-uniform) / num_live[:, None], axis=0)
    log_volume = jnp.where(used, log_volume, -jnp.inf)
    edge = jnp.zeros_like(log_volume[:1])
    before = jnp.concatenate([edge, log_volume[:-1]])
    after = jnp.concatenate([log_volume[1:], edge - jnp.inf])
    # Trapezoid rule: half the volume between the neighbors, times the likelihood.
    log_weights = utils.log1mexp(after - before) + before - jnp.log(2) + death[:, None]
    return jnp.zeros_like(log_weights).at[order].set(jnp.where(used, log_weights, -jnp.inf))
