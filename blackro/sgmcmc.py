"""Stochastic gradient samplers whose minibatch is picked by the model.

BlackJAX passes an opaque `minibatch` on to the gradient estimator and never looks at it. Here
the minibatch is a PRNG key: `~~blackro.mcmc.BlackJAXKernel` seeds the model with it, and the
model's own `numpyro.plate(..., subsample_size=...)` or `numpyro.prng_key()` picks the rows.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

from blackjax.base import SamplingAlgorithm
from jax import Array, random
from numpyro.handlers import substitute

from blackro.names import SiteType, State


class _Position(NamedTuple):
    position: Any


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
    - **Constant step size.** The draws are more spread out than the posterior by an amount
      that shrinks with the step size. Start near the mode (`init_params`).
    - **Large data.** `numpyro.plate(..., subsample_size=B)` builds an index over all rows at
      every step, so a step costs time proportional to the number of rows. With millions of
      rows, pick the rows in the model instead, as in the second example.
    - **`blackjax.csgld` with `zeta > 0`** samples a flattened density on purpose. Its draws
      are not posterior draws, and `MCMC` has no place for the weights that correct them.

    Examples
    --------
    The model picks the minibatch with a subsampled plate:

    ```python
    def model(x, y):
        a = numpyro.sample("a", dist.Normal(0.0, 2.0))
        with numpyro.plate("n", len(x), subsample_size=100):
            mean = a * numpyro.subsample(x, event_dim=0)
            numpyro.sample("obs", dist.Normal(mean, 1.0), obs=numpyro.subsample(y, event_dim=0))


    def sgld(logdensity_fn, step_size):
        return keyed_minibatch(blackjax.sgld(jax.grad(logdensity_fn)), step_size=step_size)


    kernel = BlackJAXKernel(model, sgld, step_size=1e-5)
    mcmc = MCMC(kernel, num_warmup=2_000, num_samples=20_000)
    mcmc.run(random.key(0), x, y, init_params=near_the_mode)
    ```

    For large data, the model draws the rows itself, at a cost that does not depend on the
    number of rows:

    ```python
    def model(x, y):
        a = numpyro.sample("a", dist.Normal(0.0, 2.0))
        rows = random.randint(numpyro.prng_key(), (100,), 0, len(x))
        with numpyro.handlers.scale(scale=len(x) / 100), numpyro.plate("batch", 100):
            numpyro.sample("obs", dist.Normal(a * x[rows], 1.0), obs=y[rows])
    ```
    """

    def wrap(state: Any) -> Any:
        return state if hasattr(state, State.POSITION) else _Position(state)

    def init(position: Any, rng_key: Array | None = None) -> Any:
        return wrap(algorithm.init(position, rng_key))

    def step(rng_key: Array, state: Any) -> tuple[Any, None]:
        key_minibatch, key_step = random.split(rng_key)
        state = state.position if isinstance(state, _Position) else state
        # BlackJAX types `step` without the minibatch.
        state = algorithm.step(key_step, state, key_minibatch, **step_parameters)  # ty: ignore[too-many-positional-arguments]
        return wrap(state), None

    return SamplingAlgorithm(init, step)  # ty: ignore[invalid-argument-type]


def minibatch_model(model: Callable[..., Any], model_trace: dict[str, Any]) -> Callable[..., Any]:
    """Return the model to evaluate with a fresh key, or one that raises when that is unsafe.

    Two shapes of model give a wrong posterior with minibatches and no error. A discrete latent
    site would be drawn from its prior instead of summed out. A latent site inside a subsampled
    plate would meet other rows of the data at every step. For both, the returned model raises
    `ValueError` when it is called. It does not raise here, because exact samplers handle the
    same models correctly. `param` and `mutable` sites keep the value they have in the trace.

    Parameters
    ----------
    model
        NumPyro model.
    model_trace
        A trace of `model`, for example `numpyro.infer.util.initialize_model(...).model_trace`.

    Returns
    -------
    Callable
        The model with its `param` sites fixed, or a function that raises `ValueError`.
    """
    subsampled = {
        name
        for name, site in model_trace.items()
        if site["type"] == SiteType.PLATE and site["args"][1] not in (None, site["args"][0])
    }
    for name, site in model_trace.items():
        if site["type"] == SiteType.SAMPLE and not site["is_observed"]:
            plates = {frame.name for frame in site["cond_indep_stack"]}
            if site["fn"].support.is_discrete or plates & subsampled:
                return partial(_reject, name)
    fixed = (SiteType.PARAM, SiteType.MUTABLE)
    params = {name: site["value"] for name, site in model_trace.items() if site["type"] in fixed}
    return substitute(model, data=params)


def _reject(name: str, *args: Any, **kwargs: Any) -> None:
    msg = (
        "stochastic gradient samplers need continuous latent sites outside subsampled plates, "
        f"got {name!r}"
    )
    raise ValueError(msg)
