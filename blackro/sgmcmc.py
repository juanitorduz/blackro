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
"""Stochastic gradient samplers on NumPyro models that pick their own minibatch.

The minibatch that BlackJAX passes on is a PRNG key here, and the model's subsampled plate or
`numpyro.prng_key()` picks the rows with it.
"""

from functools import partial
from types import FunctionType
from typing import Any, NamedTuple

import blackjax
import jax
from blackjax.base import SamplingAlgorithm
from jax import Array, random
from numpyro.infer import init_to_uniform

from blackro.mcmc import BlackJAXKernel
from blackro.names import Parameter, State
from blackro.typing import (
    Adaptation,
    Algorithm,
    InitStrategy,
    LogDensityFn,
    Model,
    Position,
    PyTree,
)
from blackro.util import check_keywords, keywords

# Keywords that BlackJAX takes in `step` or `init`, and whether they are required.
_STEP = {Parameter.STEP_SIZE: True, Parameter.TEMPERATURE: False}
_CSGLD_STEP = {
    Parameter.STEP_SIZE_DIFF: True,
    Parameter.STEP_SIZE_STOCH: True,
    Parameter.TEMPERATURE: False,
}
_SGNHT_INIT = {Parameter.INIT_XI: False}


class _Position(NamedTuple):
    """State of `sgld` and `sghmc`, whose BlackJAX state is the bare position."""

    position: Position


def keyed_minibatch(algorithm: SamplingAlgorithm, **step_parameters: Any) -> SamplingAlgorithm:
    """Turn a BlackJAX stochastic gradient sampler into a plain `SamplingAlgorithm`.

    Parameters
    ----------
    algorithm
        For example `blackjax.sgld(jax.grad(logdensity_fn))`.
    **step_parameters
        Constant arguments of its `step`, such as `step_size`.

    Returns
    -------
    SamplingAlgorithm
        `step` returns `None` as info.

    Notes
    -----
    - With a constant step size the draws are wider than the posterior, by an amount that shrinks
      with the step size. Start near the mode (`init_params`).
    - `numpyro.plate(..., subsample_size=B)` builds an index over all rows at every step. With
      millions of rows, pick the rows in the model instead, as in the second example.

    Examples
    --------
    The model picks the minibatch with a subsampled plate:

    ```python
    def model(x, y):
        a = numpyro.sample("a", dist.Normal(0.0, 2.0))
        with numpyro.plate("n", len(x), subsample_size=100):
            mean = a * numpyro.subsample(x, event_dim=0)
            numpyro.sample("obs", dist.Normal(mean, 1.0), obs=numpyro.subsample(y, event_dim=0))


    mcmc = MCMC(blackro.sgld(model, step_size=1e-5), num_warmup=2_000, num_samples=20_000)
    mcmc.run(random.key(0), x, y, init_params=near_the_mode)
    ```

    The model draws the rows itself, at a cost that does not depend on the number of rows:

    ```python
    def model(x, y):
        a = numpyro.sample("a", dist.Normal(0.0, 2.0))
        rows = random.randint(numpyro.prng_key(), (100,), 0, len(x))
        with numpyro.handlers.scale(scale=len(x) / 100), numpyro.plate("batch", 100):
            numpyro.sample("obs", dist.Normal(a * x[rows], 1.0), obs=y[rows])
    ```
    """

    def wrap(state: PyTree) -> PyTree:
        return state if hasattr(state, State.POSITION) else _Position(state)

    def init(position: Position, rng_key: Array | None = None) -> PyTree:
        return wrap(algorithm.init(position, rng_key))

    def step(rng_key: Array, state: PyTree) -> tuple[PyTree, None]:
        key_minibatch, key_step = random.split(rng_key)
        state = state.position if isinstance(state, _Position) else state
        # BlackJAX types `step` without the minibatch.
        state = algorithm.step(key_step, state, key_minibatch, **step_parameters)  # ty: ignore[too-many-positional-arguments]
        return wrap(state), None

    return SamplingAlgorithm(init, step)  # ty: ignore[invalid-argument-type]


def sgld(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.sgld`, stochastic gradient Langevin dynamics, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model that picks its own minibatch, as in `~~blackro.sgmcmc.keyed_minibatch()`.
    adaptation
        `None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner
        for this sampler.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        `step_size` (required) and `temperature`, which BlackJAX takes in `step`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or `step_size` is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.

    Notes
    -----
    The notes of `~~blackro.sgmcmc.keyed_minibatch()` on the step size and the start apply.

    Examples
    --------
    ```python
    mcmc = MCMC(blackro.sgld(model, step_size=1e-5), num_warmup=2_000, num_samples=20_000)
    mcmc.run(random.key(0), x, y, init_params=near_the_mode)
    ```
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(sgld, 1, _STEP, {}, *options)


def sghmc(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.sghmc`, stochastic gradient Hamiltonian Monte Carlo, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model that picks its own minibatch, as in `~~blackro.sgmcmc.keyed_minibatch()`.
    adaptation
        `None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner
        for this sampler.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        `step_size` (required) and `temperature`, which BlackJAX takes in `step`, and
        `num_integration_steps`, `alpha` and `beta` of the constructor.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or `step_size` is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(sghmc, 1, _STEP, {}, *options)


def sgnht(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.sgnht`, the stochastic gradient Nosé-Hoover thermostat, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model that picks its own minibatch, as in `~~blackro.sgmcmc.keyed_minibatch()`.
    adaptation
        `None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner
        for this sampler.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        `step_size` (required) and `temperature`, which BlackJAX takes in `step`; `init_xi`,
        which it takes when it builds its first state; and `alpha` and `beta` of the
        constructor.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or `step_size` is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(sgnht, 1, _STEP, _SGNHT_INIT, *options)


def csgld(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.csgld`, contour stochastic gradient Langevin dynamics, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model that picks its own minibatch, as in `~~blackro.sgmcmc.keyed_minibatch()`.
    adaptation
        `None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner
        for this sampler.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        `step_size_diff` and `step_size_stoch` (both required) and `temperature`, which
        BlackJAX takes in `step`, and `zeta`, `num_partitions`, `energy_gap` and `min_energy`
        of the constructor.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a step size is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.

    Notes
    -----
    - With `zeta > 0`, BlackJAX's default, the sampler flattens the density, and `MCMC` has no
      place for the weights that correct it. Pass `zeta=0.0` for posterior draws.
    - `min_energy` and `energy_gap` are on the scale of minus the log density, which grows with
      the number of rows.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(csgld, 2, _CSGLD_STEP, {}, *options)


def _entry(
    entry: FunctionType,
    estimators: int,
    step: dict[str, bool],
    init: dict[str, bool],
    model: Model,
    adaptation: Adaptation | None,
    init_strategy: InitStrategy,
    cross_chain: bool,
    validate_grad: bool,
    parameters: dict[str, Any],
) -> BlackJAXKernel:
    """Check the call of a stochastic gradient entry and build its kernel.

    `estimators` is the number of leading arguments of BlackJAX's constructor: `csgld` takes an
    estimator of the log density before the one of its gradient.
    """
    name = entry.__name__
    if adaptation is not None and not callable(adaptation):
        msg = f"{name}() has no default adaptation: pass None or a function, got {adaptation!r}"
        raise ValueError(msg)
    constructor = getattr(blackjax, name).differentiable
    declared = {**keywords(constructor, skip=estimators), **init, **step}
    required = [k for k, needed in declared.items() if needed and adaptation is None]
    check_keywords(name, parameters, declared, required)
    algorithm = partial(_algorithm, constructor, estimators, tuple(step), tuple(init))
    options: dict[str, Any] = dict(cross_chain=cross_chain, init_strategy=init_strategy)
    return BlackJAXKernel(
        model, algorithm, adaptation, validate_grad=validate_grad, **options, **parameters
    )


def _algorithm(
    constructor: Algorithm,
    estimators: int,
    step: tuple[str, ...],
    init: tuple[str, ...],
    logdensity_fn: LogDensityFn,
    **parameters: Any,
) -> SamplingAlgorithm:
    """Build the BlackJAX sampler and give each keyword to the place where BlackJAX takes it."""
    in_step = {k: parameters.pop(k) for k in step if k in parameters}
    in_init = {k: parameters.pop(k) for k in init if k in parameters}
    # One estimator is the gradient alone, two are the log density and the gradient.
    algorithm = constructor(*(logdensity_fn, jax.grad(logdensity_fn))[-estimators:], **parameters)
    algorithm = algorithm._replace(init=partial(algorithm.init, **in_init))
    return keyed_minibatch(algorithm, **in_step)
