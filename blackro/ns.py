"""Nested sampling: BlackJAX's nested samplers on a NumPyro model.

Every entry is called as `blackro.<name>(model, ...)` where BlackJAX is called as
`blackjax.<name>(logprior_fn, loglikelihood_fn, ...)`, and returns a `~~blackro.ns.NS`. Its
`run` draws the live points from the prior, steps the algorithm until the live points hold a
negligible part of the evidence, weights the points, and maps posterior draws back to the
sites of the model:

```python
ns = blackro.nss(model, num_live=1_000)
result = ns.run(random.key(0), x, y)
result.samples, result.log_evidence, result.log_evidence_sd, result.converged
```

The contract of the entries:

- **BlackJAX's arguments keep their names** and go to BlackJAX unchanged. blackro adds
  `num_live`, `num_draws`, `tolerance` and `max_iterations`. Everything after the model is
  keyword-only.
- **`max_iterations` is the cap of blackro on the iterations. `max_steps` is BlackJAX's:** it
  caps the expansions of one slice, and the entry passes it on.
- **A wrong call fails when the entry is built:** a keyword that the BlackJAX algorithm does
  not take, and a `num_delete` that leaves no live point.
- **The run is one loop with a buffer of dead points** of `max_iterations * num_delete` rows.
  The rows that the run did not use are `NaN`, and their weight is zero.
- **The weights follow `blackjax.ns.utils`.** Its functions cannot be traced, so the run has
  the same computation in a form that can; on the same simulated volumes it gives the weights
  of `blackjax.ns.utils.log_weights`.
- **A run that `max_iterations` stopped is not a result:** `converged` is false and `samples`
  are marked. The evidence and the effective sample size are returned, so that the caller sees
  how far the run got.
- **`run` can be traced.** It compiles nothing itself: wrap it in `jax.jit` to reuse the
  compiled program, and in `jax.vmap` to batch over keys.
"""

import operator
from collections.abc import Callable
from typing import Any, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
from blackjax.ns import utils
from jax import Array, lax, random
from jax.scipy.special import logsumexp

from blackro.names import (
    NS_INNER_STEPS_PER_DIMENSION,
    NS_LIVE_PER_DELETE,
    NS_MIN_INNER_STEPS,
    NS_VOLUME_PATHS,
)
from blackro.util import check_keywords, keywords, mark_unconverged, prior_and_likelihood


class _Points(NamedTuple):
    """The points of a run and their weights; `info` of `NSResult`."""

    particles: Any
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
        prior volumes, as in BlackJAX's examples. Also returned when the run did not converge.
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

    samples: dict[str, Array]
    log_evidence: Array
    log_evidence_sd: Array
    ess: Array
    converged: Array
    num_iterations: Array
    state: Any
    info: _Points


class NS:
    """A nested sampler of BlackJAX on a NumPyro model, ready to run.

    The entries of this module return it: `~~blackro.ns.nss()` and `~~blackro.ns.nsswig()`. Its
    constructor is not public and can change: a nested sampler without an entry runs on the
    inputs that `~~blackro.util.prior_and_likelihood()` builds.

    Attributes
    ----------
    model
        The NumPyro model.
    num_live
        Number of live points.

    Notes
    -----
    - **The model needs a proper prior and continuous latent sites,** because the live points
      start as draws from the prior. See `~~blackro.util.prior_and_likelihood()`.
    - **No progress bar, and no continuation** of a run that did not converge: run again with
      a larger `max_iterations`.
    """

    def __init__(
        self,
        model: Callable[..., Any],
        algorithm: Callable[..., Any],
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
        """
        key_prior, key_init, key_loop, key_weights, key_draws = random.split(rng_key, 5)
        particles, logprior_fn, loglikelihood_fn, postprocess_fn = prior_and_likelihood(
            key_prior, self.model, self.num_live, model_args, model_kwargs
        )
        num_inner_steps = self._num_inner_steps
        if num_inner_steps is None:
            dimension = sum(leaf[0].size for leaf in jax.tree.leaves(particles))
            num_inner_steps = max(NS_MIN_INNER_STEPS, NS_INNER_STEPS_PER_DIMENSION * dimension)
        algorithm = self._algorithm(
            logprior_fn,
            loglikelihood_fn,
            num_inner_steps=num_inner_steps,
            num_delete=self._num_delete,
            **self._parameters,
        )
        state = algorithm.init(particles, rng_key=key_init)
        shape = (self._max_iterations, self._num_delete)
        # A row that the loop does not reach stays NaN: it is no point of the run.
        dead = jax.tree.map(
            lambda leaf: jnp.full(shape + leaf.shape[1:], jnp.nan, leaf.dtype), state.particles
        )

        def remaining(state: Any) -> Array:
            return state.integrator.logZ_live - state.integrator.logZ

        def unfinished(carry: tuple[Any, Any, Array]) -> Array:
            state, _, i = carry
            return (i < self._max_iterations) & (remaining(state) > self._tolerance)

        def body(carry: tuple[Any, Any, Array]) -> tuple[Any, Any, Array]:
            state, dead, i = carry
            state, info = algorithm.step(random.fold_in(key_loop, i), state)
            dead = jax.tree.map(lambda buffer, row: buffer.at[i].set(row), dead, info.particles)
            return state, dead, i + 1

        start = (state, dead, jnp.zeros((), int))
        state, dead, num_iterations = lax.while_loop(unfinished, body, start)
        # The stopping test itself: a run can meet it in its last allowed iteration.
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
        # From here on as `blackjax.ns.utils.ess` and `blackjax.ns.utils.sample`.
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
    model: Callable[..., Any],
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
        Number of live points. It sets the accuracy: the standard deviation of the log
        evidence falls with its square root. It must be well above the number of parameters,
        because the inner sampler takes its widths from the live points: with 2 or 3 live
        points on 2 parameters the log evidence was far too low with `converged=True`.
    num_draws
        Number of posterior draws in `samples`, resampled from the weighted points.
    tolerance
        The run stops when the log of the evidence that the live points hold, minus the log
        of the evidence of the dead points, is at most this value. The live points are added
        to the run at its end, so a value closer to zero costs effective sample size and not
        accuracy of the evidence.
    max_iterations
        Cap on the iterations; it sizes the buffer of dead points. An iteration replaces
        `num_delete` points. The run needs about `num_live / num_delete` iterations per nat
        of information that the data add to the prior, and 4 to 8 nats more to meet the
        default `tolerance` (at 2 to 30 parameters), so the defaults cover about 90 nats.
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
    - **The model needs a proper prior and continuous latent sites,** because the live points
      start as draws from the prior. See `~~blackro.util.prior_and_likelihood()`.
    - **Check `converged`.** A run that `max_iterations` stopped has marked `samples`. Its
      `log_evidence` and `ess` show how far it got.
    - **`log_evidence_sd` is the uncertainty of the prior volumes only;** the error of the
      inner sampler is not in it. On normal models with a known evidence, the errors over 16
      or more keys spread 0.6 to 1.3 times as wide as it, at 2, 10 and 30 parameters and in
      both precisions. At 30 parameters the default `num_inner_steps` gave a mean error of
      about +0.1, half of `log_evidence_sd`, and twice as many inner steps gave none.
    - **Memory:** the run holds `max_iterations * num_delete + num_live` points and 100
      simulated volumes for each, also when it stops early. Under `jax.vmap` that is per run.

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
    model: Callable[..., Any],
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
    the spread of the live points. One inner step is a sweep over all coordinates: with the
    same `num_inner_steps`, a run took 5 to 7 times as long as `~~blackro.ns.nss()` on a
    normal model with 10 parameters and 13 to 22 times as long with 30. The coordinates suit a
    posterior whose unconstrained sites are close to independent.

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
        If `blackjax.nsswig` does not take a keyword.
    ValueError
        If `num_delete` is not between 1 and `num_live - 1`.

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
    algorithm: Any,
    model: Callable[..., Any],
    num_delete: int | None,
    parameters: dict[str, Any],
    *,
    num_live: int,
    **settings: Any,
) -> NS:
    check_keywords(entry, parameters, keywords(algorithm.differentiable, skip=2))
    # A size that is no integer, or below 1, fails in the run with a message from JAX.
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


def _log_weights(rng_key: Array, points: Any, used: Array) -> Array:
    """Compute what `blackjax.ns.utils.log_weights` computes, on a padded run inside a trace.

    BlackJAX's function selects with a boolean mask, which cannot be traced, and it counts
    every row as a point of the run.
    """
    # An unused row is born and dies above every likelihood: it sorts last, and no point of
    # the run sees it among the live points.
    death = jnp.where(used, points.loglikelihood, jnp.inf)
    birth = jnp.where(used, points.loglikelihood_birth, jnp.inf)
    order = jnp.argsort(death)
    death, birth, used = death[order], birth[order], used[order, None]
    # As `compute_num_live`: the births before a death minus the deaths before it.
    level = jnp.concatenate([birth, death])
    change = jnp.repeat(jnp.array([1, -1]), len(order))
    events = jnp.lexsort((change, level, ~jnp.isnan(level)))
    alive = jnp.maximum(jnp.cumsum(change[events]), 0)
    num_live = alive[jnp.argsort(events)[len(order) :]] + 1
    # As `logX`: a column is one simulated sequence of volumes. It ends at the last point.
    uniform = random.uniform(rng_key, (len(order), NS_VOLUME_PATHS))
    log_volume = jnp.cumsum(jnp.log1p(-uniform) / num_live[:, None], axis=0)
    log_volume = jnp.where(used, log_volume, -jnp.inf)
    edge = jnp.zeros_like(log_volume[:1])
    before = jnp.concatenate([edge, log_volume[:-1]])
    after = jnp.concatenate([log_volume[1:], edge - jnp.inf])
    log_weights = utils.log1mexp(after - before) + before - jnp.log(2) + death[:, None]
    return jnp.zeros_like(log_weights).at[order].set(jnp.where(used, log_weights, -jnp.inf))
