"""Variational inference: BlackJAX's approximations on a NumPyro model.

Every entry is called as `blackro.<name>(model, ...)` where BlackJAX is called as
`blackjax.<name>(logdensity_fn, ...)`, keeps BlackJAX's argument names, and returns a
`~~blackro.vi.VI`. Its `run` builds the log density and the start from the model, lets BlackJAX
fit and draw, and maps the draws back to the sites of the model:

```python
vi = blackro.meanfield_vi(model, optimizer=optax.adam(1e-2), num_steps=10_000)
result = vi.run(random.key(0), x, y)
```

- **`num_draws` is the number of posterior draws.** BlackJAX uses `num_samples` for two things:
  the number of draws that it returns, which is `num_draws` here, and the Monte Carlo sample
  of the fit, which keeps its name.
- **`run` can be traced.** It compiles nothing itself: wrap it in `jax.jit` to reuse the compiled
  program, and in `jax.vmap` to batch over keys or over data.
- **`VI` answers to the names of `numpyro.infer.SVI`,** `model` and `guide`, so
  `numpyro.infer.Predictive` and `arviz.from_numpyro_svi` take it.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from blackjax.vi import fullrank_vi as blackjax_fullrank_vi
from blackjax.vi import meanfield_vi as blackjax_meanfield_vi
from blackjax.vi import pathfinder as blackjax_pathfinder
from blackjax.vi import svgd as blackjax_svgd
from jax import Array, lax, random
from jax.flatten_util import ravel_pytree
from numpyro.distributions.transforms import biject_to
from numpyro.handlers import block, seed, substitute, trace
from numpyro.infer import init_to_uniform
from numpyro.infer.util import constrain_fn, initialize_model
from optax import GradientTransformation

from blackro.names import SiteType
from blackro.util import check_keywords, keywords, mark_unconverged


class VIResult(NamedTuple):
    """Result of `~~blackro.vi.VI.run`; every leaf is an array.

    Attributes
    ----------
    samples
        The sites of the model with one leading axis, the draws: the constrained latent sites
        and the deterministic sites, as `mcmc.get_samples()` returns them.
    state
        The state that BlackJAX fitted.
    info
        What BlackJAX reports about the fit: the objective of every step, or the path of
        Pathfinder. For `~~blackro.vi.svgd` it is the mean log density of the particles after
        every step.
    params
        `state` as a flat dictionary of arrays, one entry per leaf, named by the path of the
        leaf, and the values of the `param` sites of the model under their own names. It is
        the `params` argument that the guide takes.
    """

    samples: dict[str, Array]
    state: Any
    info: Any
    params: dict[str, Array]


class VI:
    """Run a variational approximation on a NumPyro model.

    Two functions declare the approximation. `VI` supplies their inputs from the model, maps
    the draws back to the sites, and builds the guide. The entries of this module are presets
    of it; write the two functions yourself for an approximation that has no entry.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites.
    fit
        `fit(rng_key, logdensity_fn, position) -> (state, info)`. `logdensity_fn` takes one
        unconstrained position. `position` is one unconstrained start, a dictionary of sites,
        or has a leading axis of `num_starts` when that is set. `state` and `info` are trees
        of arrays.
    draw
        `draw(rng_key, state, num_draws) -> positions`, the same dictionary of sites with a
        leading axis of `num_draws`. It gets no log density.
    num_draws
        Number of posterior draws of a run.
    num_starts
        Number of starts that `fit` takes, or `None` for one start without a leading axis.
    init_strategy
        NumPyro initialization strategy for the starts.
    has_guide
        `False` for an approximation whose state is not a distribution to draw from, as the
        particles of `~~blackro.vi.svgd`. The attribute `guide` then raises.

    Attributes
    ----------
    model
        The model, under the name that `numpyro.infer.SVI` gives it.

    Notes
    -----
    - **A model without a valid start gives `NaN` draws under `jax.jit` and `jax.vmap`.**
      NumPyro raises `RuntimeError` when no start has a finite log density and gradient, for
      example for an observation outside the support of its likelihood. A compiled function
      cannot raise, so there the draws and `params` are marked as
      `~~blackro.util.mark_unconverged` does.
    - **`run` writes one static record to the object:** the names of the leaves of the state,
      its tree definition and the names of the `param` sites of the model, as NumPyro's
      automatic guides record their prototype at the first call. It holds no shapes, no arrays
      and no log density.
    - **The guide belongs to the last trace of `run`,** and raises before the first one.
    - **A latent site that the fit did not have is drawn from the model,** as with NumPyro's
      guides: for example a site that the model samples only for predictions.
    - **A `param` site of the model keeps the value that it had in the fit,** in the draws
      and in the guide.
    - **The guide takes the `params` of one run.** With the batched `params` of a `jax.vmap`
      over keys it raises: `ValueError` when the draws do not have the shapes of the sites, and
      before that a shape error of JAX when BlackJAX cannot draw from the batched state. Select
      one fit first: `jax.tree.map(lambda leaf: leaf[0], result.params)`.
    - **`result.params` is the whole state of BlackJAX in flat form,** with the state of the
      optimizer or the history of L-BFGS in it.
    - **`Predictive(vi.guide, ...)` also returns the deterministic sites,** which NumPyro's
      `AutoNormal` does not.
    - **The draws in a tree from `arviz.from_numpyro_svi` are new draws from the guide,** not
      `result.samples`. For those use `~~blackro.util.inference_adapter`.
    - **No progress bar, and no continuation** of a fit that did not converge: run again with
      a larger budget.

    Examples
    --------
    A Gaussian at the mode with the inverse Hessian as its covariance, as an approximation of
    your own. Adam walks to the mode from the start, and Newton steps finish:

    ```python
    def fit(rng_key, logdensity_fn, position):
        flat, unravel = ravel_pytree(position)
        optimizer = optax.adam(0.05)

        def negative(z):
            return -logdensity_fn(unravel(z))

        def descend(carry, _):
            z, opt_state = carry
            updates, opt_state = optimizer.update(jax.grad(negative)(z), opt_state)
            return (z + updates, opt_state), None

        def newton(z, _):
            return z - jnp.linalg.solve(jax.hessian(negative)(z), jax.grad(negative)(z)), None

        (near, _), _ = jax.lax.scan(descend, (flat, optimizer.init(flat)), None, 3_000)
        mode, _ = jax.lax.scan(newton, near, None, 5)
        covariance = jnp.linalg.inv(jax.hessian(negative)(mode))
        return (unravel(mode), covariance), jnp.linalg.norm(jax.grad(negative)(mode))


    def draw(rng_key, state, num_draws):
        mode, covariance = state
        flat, unravel = ravel_pytree(mode)
        return jax.vmap(unravel)(
            random.multivariate_normal(rng_key, flat, covariance, (num_draws,))
        )


    vi = VI(model, fit, draw)
    result = jax.jit(vi.run)(random.key(0), x, y)
    predictive = Predictive(model, guide=vi.guide, params=result.params, num_samples=500)
    predictions = predictive(random.key(1), x_new)
    idata = arviz.from_numpyro_svi(vi, svi_result=result, model_args=(x, y))
    ```
    """

    def __init__(
        self,
        model: Callable[..., Any],
        fit: Callable[..., tuple[Any, Any]],
        draw: Callable[..., dict[str, Array]],
        *,
        num_draws: int = 1_000,
        num_starts: int | None = None,
        init_strategy: Callable[..., Any] = init_to_uniform,
        has_guide: bool = True,
    ) -> None:
        self.model = model
        self._num_draws = num_draws
        self._num_starts = num_starts
        self._fit = fit
        self._draw = draw
        self._init_strategy = init_strategy
        self._has_guide = has_guide
        self._record: tuple[list[str], Any, list[str]] | None = None

    def run(self, rng_key: Array, *model_args: Any, **model_kwargs: Any) -> VIResult:
        """Fit the approximation and draw from it.

        Parameters
        ----------
        rng_key
            PRNG key for the starts, the fit and the draws.
        *model_args
            Positional arguments of the model.
        **model_kwargs
            Keyword arguments of the model.

        Returns
        -------
        VIResult
            The draws on the sites of the model, the state and the report of BlackJAX, and the
            state in flat form for the guide.
        """
        key_init, key_fit, key_draw = random.split(rng_key, 3)
        if self._num_starts is not None:
            key_init = random.split(key_init, self._num_starts)
        model_info = initialize_model(
            key_init,
            self.model,
            init_strategy=self._init_strategy,
            model_args=model_args,
            model_kwargs=model_kwargs,
        )

        def logdensity_fn(z: dict[str, Array]) -> Array:
            return -model_info.potential_fn(z)

        start = model_info.param_info
        state, info = self._fit(key_fit, logdensity_fn, start.z)
        draws = self._draw(key_draw, state, self._num_draws)
        one = jax.tree.map(lambda leaf: leaf[0], start.z) if self._num_starts else start.z
        shapes = {name: jnp.shape(value) for name, value in draws.items()}
        expected = {name: (self._num_draws, *jnp.shape(value)) for name, value in one.items()}
        if shapes != expected:
            msg = f"draw must return every site with the shape {expected}, got {shapes}"
            raise ValueError(msg)
        # `postprocess_fn` holds the values that `param` sites have in the log density.
        samples = jax.vmap(model_info.postprocess_fn)(draws)
        # NumPyro raises for a model without a valid start, but not in a compiled function.
        valid = jnp.all(jnp.isfinite(ravel_pytree((start.potential_energy, start.z_grad))[0]))
        samples = {name: mark_unconverged(valid, value) for name, value in samples.items()}
        paths_and_leaves, treedef = jax.tree_util.tree_flatten_with_path(state)
        names = [jax.tree_util.keystr(path) for path, _ in paths_and_leaves]
        fixed_types = (SiteType.PARAM, SiteType.MUTABLE)
        fixed = {
            name: site["value"]
            for name, site in model_info.model_trace.items()
            if site["type"] in fixed_types
        }
        # Static values only, so the guide still works after `jax.jit` or `jax.vmap` of `run`.
        self._record = (names, treedef, list(fixed))
        params = {name: leaf for name, (_, leaf) in zip(names, paths_and_leaves, strict=True)}
        # Marked too, so that the guide of a fit without a valid start gives no clean draws.
        params = {k: mark_unconverged(valid, jnp.asarray(v)) for k, v in (params | fixed).items()}
        return VIResult(samples, state, info, params)

    @property
    def guide(self) -> Callable[..., None]:
        """NumPyro guide that draws from the fitted approximation, given `result.params`.

        Raises
        ------
        RuntimeError
            Before the first `run`, and for an approximation without a guide.
        """
        if not self._has_guide:
            msg = (
                "this approximation has no guide: its draws are result.samples. Use "
                "Predictive(model, posterior_samples=result.samples) for predictions and "
                "blackro.inference_adapter(model, result.samples, ...) for ArviZ"
            )
            raise RuntimeError(msg)
        if self._record is None:
            msg = "the guide is built from the state of a fit: call run first"
            raise RuntimeError(msg)
        return self._guide

    def _guide(self, *model_args: Any, **model_kwargs: Any) -> None:
        names, treedef, fixed = self._record  # ty: ignore[not-iterable]
        values = [numpyro.param(name) for name in names]
        missing = [name for name, value in zip(names, values, strict=True) if value is None]
        if missing:
            msg = f"the guide takes result.params of a run of this object; params has no {missing}"
            raise ValueError(msg)
        # The `param` sites of the model keep the values that they had in the fit.
        values_of_fit: dict[str, Any] = {name: numpyro.param(name) for name in fixed}
        model = substitute(self.model, data=values_of_fit)
        rng_key = numpyro.prng_key()
        # The model runs inside the guide; its sites must not become sites of the guide.
        with block():
            draws = self._draw(rng_key, treedef.unflatten(values), 1)
            position = jax.tree.map(lambda leaf: leaf[0], draws)
            model_trace = trace(seed(model, rng_key)).get_trace(*model_args, **model_kwargs)
            latent = {
                name: site
                for name, site in model_trace.items()
                if site["type"] == SiteType.SAMPLE and not site["is_observed"]
            }
            # Batched `params` can broadcast against the data and return wrong draws.
            shapes = {name: jnp.shape(value) for name, value in position.items()}
            expected = {
                name: biject_to(latent[name]["fn"].support).inverse_shape(
                    jnp.shape(latent[name]["value"])
                )
                for name in shapes
                if name in latent
            }
            if shapes != expected:
                msg = (
                    "the guide takes the params of one run on the sites of this call, and the "
                    f"draws have the shapes {shapes} where the model has {expected}. Select "
                    "one fit of a batch first: jax.tree.map(lambda leaf: leaf[0], result.params)"
                )
                raise ValueError(msg)
            sites = constrain_fn(
                model, model_args, model_kwargs, position, return_deterministic=True
            )
        for name, value in sites.items():
            if name in position:
                numpyro.sample(name, dist.Delta(value, event_dim=jnp.ndim(value)))
            else:
                numpyro.deterministic(name, value)


def meanfield_vi(
    model: Callable[..., Any],
    *,
    optimizer: GradientTransformation,
    num_steps: int,
    num_samples: int = 100,
    num_draws: int = 1_000,
    init_strategy: Callable[..., Any] = init_to_uniform,
    **parameters: Any,
) -> VI:
    """Mean-field variational inference, `blackjax.meanfield_vi` on a model.

    The approximation is a Gaussian with a diagonal covariance on the unconstrained space.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites.
    optimizer
        Optax optimizer of the objective. It has no default: a learning rate that suits one
        model does not suit the next.
    num_steps
        Number of optimization steps.
    num_samples
        Number of draws that estimate the objective at every step, as in BlackJAX.
    num_draws
        Number of posterior draws of a run.
    init_strategy
        NumPyro initialization strategy for the start.
    **parameters
        Other arguments of `blackjax.meanfield_vi`: `objective`, `stl_estimator`.

    Returns
    -------
    VI
        `result.info.elbo` holds the objective of every step.

    Raises
    ------
    TypeError
        If `blackjax.meanfield_vi` does not take a keyword.

    Notes
    -----
    A diagonal covariance cannot hold the correlations of the posterior, and the objective makes
    the approximation narrower than the posterior where sites are correlated.

    Examples
    --------
    ```python
    vi = blackro.meanfield_vi(model, optimizer=optax.adam(1e-2), num_steps=5_000)
    result = vi.run(random.key(0), x, y)
    posterior = Predictive(vi.guide, params=result.params, num_samples=1_000)(random.key(1), x, y)
    ```
    """
    return _gaussian_vi(
        blackjax_meanfield_vi,
        model,
        optimizer,
        num_steps,
        num_draws,
        init_strategy,
        {"num_samples": num_samples, **parameters},
    )


def fullrank_vi(
    model: Callable[..., Any],
    *,
    optimizer: GradientTransformation,
    num_steps: int,
    num_samples: int = 100,
    num_draws: int = 1_000,
    init_strategy: Callable[..., Any] = init_to_uniform,
    **parameters: Any,
) -> VI:
    """Full-rank variational inference, `blackjax.fullrank_vi` on a model.

    The approximation is a Gaussian with a full covariance on the unconstrained space. BlackJAX
    starts it with a unit covariance, so it needs more steps than the mean-field form when the
    posterior is narrow: on a regression with three sites and 100 rows, with `optax.adam(1e-2)`,
    it matched the posterior at 10,000 steps and not at 5,000, where the mean-field form
    matched at 500.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites.
    optimizer
        Optax optimizer of the objective. It has no default: a learning rate that suits one
        model does not suit the next.
    num_steps
        Number of optimization steps.
    num_samples
        Number of draws that estimate the objective at every step, as in BlackJAX.
    num_draws
        Number of posterior draws of a run.
    init_strategy
        NumPyro initialization strategy for the start.
    **parameters
        Other arguments of `blackjax.fullrank_vi`: `objective`, `stl_estimator`.

    Returns
    -------
    VI
        `result.info.elbo` holds the objective of every step.

    Raises
    ------
    TypeError
        If `blackjax.fullrank_vi` does not take a keyword.

    Examples
    --------
    ```python
    vi = blackro.fullrank_vi(model, optimizer=optax.adam(1e-2), num_steps=5_000)
    result = vi.run(random.key(0), x, y)
    ```
    """
    return _gaussian_vi(
        blackjax_fullrank_vi,
        model,
        optimizer,
        num_steps,
        num_draws,
        init_strategy,
        {"num_samples": num_samples, **parameters},
    )


def pathfinder(
    model: Callable[..., Any],
    *,
    num_samples: int = 200,
    maxiter: int = 30,
    maxcor: int = 10,
    maxls: int = 1_000,
    gtol: float = 1e-8,
    ftol: float = 1e-5,
    num_draws: int = 1_000,
    init_strategy: Callable[..., Any] = init_to_uniform,
) -> VI:
    r"""Pathfinder, `blackjax.pathfinder` on a model.

    L-BFGS walks from the start toward the mode. Every point of the path gives a Gaussian from
    the curvature that L-BFGS has estimated so far, and the one with the best objective is the
    approximation. The defaults are BlackJAX's.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites.
    num_samples
        Number of draws that estimate the objective at every point of the path.
    maxiter
        Maximum number of L-BFGS iterations.
    maxcor
        Number of past iterations that L-BFGS keeps.
    maxls
        Maximum number of line search steps of one iteration.
    gtol
        L-BFGS stops when the norm of the gradient is below this value.
    ftol
        L-BFGS stops when the relative change of the objective is below this value.
    num_draws
        Number of posterior draws of a run.
    init_strategy
        NumPyro initialization strategy for the start.

    Returns
    -------
    VI
        `result.info.path` holds the Gaussian of every point of the path.

    Notes
    -----
    - **One path is a rough approximation, and it depends on the start.** On a regression with
      three sites and 100 rows, over 100 keys, the median error of a posterior mean was 0.2
      posterior standard deviations and the worst was 1.6. The median error of a posterior
      standard deviation was $7\%$ and the worst was $43\%$. Use `~~blackro.vi.multipathfinder`
      when the draws are the result, and this entry for a fast first look or a start for MCMC.
    - **BlackJAX's `lbfgs_kwargs` is not an argument here.** BlackJAX passes these keywords to
      an L-BFGS function that takes none, so every value fails.

    Examples
    --------
    ```python
    result = blackro.pathfinder(model).run(random.key(0), x, y)
    ```
    """
    options = {"maxiter": maxiter, "maxcor": maxcor, "maxls": maxls, "gtol": gtol, "ftol": ftol}

    def fit(rng_key: Array, logdensity_fn: Callable[..., Array], position: Any) -> tuple[Any, Any]:
        return blackjax_pathfinder.approximate(
            rng_key, logdensity_fn, position, num_samples, **options
        )

    def draw(rng_key: Array, state: Any, num_draws: int) -> Any:
        # BlackJAX returns the draws and their log density under the approximation.
        positions, _ = blackjax_pathfinder.sample(rng_key, state, num_draws)
        return positions

    return VI(model, fit, draw, num_draws=num_draws, init_strategy=init_strategy)


def multipathfinder(
    model: Callable[..., Any],
    *,
    num_paths: int,
    num_samples: int = 200,
    maxiter: int = 30,
    maxcor: int = 10,
    maxls: int = 1_000,
    gtol: float = 1e-8,
    ftol: float = 1e-5,
    num_draws: int = 1_000,
    init_strategy: Callable[..., Any] = init_to_uniform,
) -> VI:
    """Multi-path Pathfinder, `blackjax.multipathfinder` on a model.

    Pathfinder runs from `num_paths` starts. Every path contributes `num_samples` draws to a
    pool, and the posterior draws are resampled from the pool with Pareto-smoothed importance
    weights, which corrects the Gaussian of each path toward the posterior.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites.
    num_paths
        Number of starts, each with its own path.
    num_samples
        Number of draws of every path: they estimate the objective along the path, and they are
        the share of the path in the pool.
    maxiter
        Maximum number of L-BFGS iterations of a path.
    maxcor
        Number of past iterations that L-BFGS keeps.
    maxls
        Maximum number of line search steps of one iteration.
    gtol
        L-BFGS stops when the norm of the gradient is below this value.
    ftol
        L-BFGS stops when the relative change of the objective is below this value.
    num_draws
        Number of posterior draws of a run.
    init_strategy
        NumPyro initialization strategy for the starts.

    Returns
    -------
    VI
        `result.info.path` holds the best Gaussian of every path, the same as
        `result.state.path_states`, and `result.state` the pool with its log densities.

    Notes
    -----
    - **The draws repeat.** They are picked from the pool with replacement, so the number of
      distinct draws is below `num_draws`, and it falls when few draws of the pool carry most
      of the weight. With the default of 200 draws per path and 4 paths, about half of 1,000
      draws were distinct on a regression with three sites, and with 2,500 per path more than
      four fifths were.
    - **A larger pool costs memory and time in proportion.** BlackJAX evaluates the log
      density once per draw of every path at every L-BFGS iteration, all at once: 4 paths of
      2,500 draws on 10,000 rows took 12 GB, against 1.5 GB at the default.
    - **The guide resamples from the same pool,** which is stored in `result.params`.

    Examples
    --------
    ```python
    result = blackro.multipathfinder(model, num_paths=4).run(random.key(0), x, y)
    ```
    """
    options = {"maxiter": maxiter, "maxcor": maxcor, "maxls": maxls, "gtol": gtol, "ftol": ftol}

    def fit(rng_key: Array, logdensity_fn: Callable[..., Array], position: Any) -> tuple[Any, Any]:
        algorithm = blackjax.multipathfinder(logdensity_fn)
        return algorithm.init(rng_key, position, num_samples, **options)

    def draw(rng_key: Array, state: Any, num_draws: int) -> Any:
        # `sample` reads the pool in the state only, so the algorithm needs no log density here.
        return blackjax.multipathfinder(_no_logdensity).sample(rng_key, state, num_draws)

    return VI(
        model, fit, draw, num_draws=num_draws, num_starts=num_paths, init_strategy=init_strategy
    )


def svgd(
    model: Callable[..., Any],
    *,
    optimizer: GradientTransformation,
    num_steps: int,
    num_particles: int = 200,
    kernel_parameters: dict[str, Any] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    **parameters: Any,
) -> VI:
    r"""Stein variational gradient descent, `blackjax.svgd` on a model.

    A set of particles moves toward the posterior while a kernel keeps them apart. The
    particles after the last step are the posterior draws.

    Parameters
    ----------
    model
        NumPyro model with continuous latent sites.
    optimizer
        Optax optimizer that applies the update of the particles. It has no default. A choice
        that worked on a small regression is
        `optax.adam(optax.cosine_decay_schedule(0.1, num_steps), b2=0.9)`.
    num_steps
        Number of updates of the particles.
    num_particles
        Number of particles, which is the number of posterior draws.
    kernel_parameters
        Starting parameters of the kernel, which BlackJAX takes when it builds its first state.
        `None` is BlackJAX's default.
    init_strategy
        NumPyro initialization strategy for the starting particles.
    **parameters
        Other arguments of `blackjax.svgd`: `kernel`, `update_kernel_parameters`.

    Returns
    -------
    VI
        `result.info` is the mean log density of the particles after every step. BlackJAX
        reports nothing itself. The run is done when this curve is flat.

    Raises
    ------
    TypeError
        If `blackjax.svgd` does not take a keyword.

    Notes
    -----
    - **No guide.** The particles are the draws, so there is no distribution to draw from again,
      and `vi.guide` raises. Use `Predictive(model, posterior_samples=result.samples)` for
      predictions and `~~blackro.util.inference_adapter` for ArviZ.
    - **The standard deviations are too small with few particles:** by about $10\%$ with 50
      particles and $5\%$ with 200 on a regression with three sites. More steps do not change
      that.
    - **A step costs time proportional to the square of `num_particles`.**

    Examples
    --------
    ```python
    optimizer = optax.adam(optax.cosine_decay_schedule(0.1, 1_000), b2=0.9)
    result = blackro.svgd(model, optimizer=optimizer, num_steps=1_000).run(random.key(0), x, y)
    predictive = Predictive(model, posterior_samples=result.samples)
    ```
    """
    # The two parameters before these are the gradient of the log density and the optimizer.
    check_keywords(svgd.__name__, parameters, keywords(blackjax_svgd.as_top_level_api, skip=2))

    def fit(rng_key: Array, logdensity_fn: Callable[..., Array], position: Any) -> tuple[Any, Any]:
        algorithm = blackjax.svgd(jax.grad(logdensity_fn), optimizer, **parameters)
        start = () if kernel_parameters is None else (kernel_parameters,)

        def step(state: Any, _: None) -> tuple[Any, Array]:
            state = algorithm.step(state)
            return state, jax.vmap(logdensity_fn)(state.particles).mean()

        return lax.scan(step, algorithm.init(position, *start), None, num_steps)

    def draw(rng_key: Array, state: Any, num_draws: int) -> Any:
        return state.particles

    return VI(
        model,
        fit,
        draw,
        num_draws=num_particles,
        num_starts=num_particles,
        init_strategy=init_strategy,
        has_guide=False,
    )


def _gaussian_vi(
    module: Any,
    model: Callable[..., Any],
    optimizer: GradientTransformation,
    num_steps: int,
    num_draws: int,
    init_strategy: Callable[..., Any],
    parameters: dict[str, Any],
) -> VI:
    # The two parameters before these are the log density and the optimizer.
    entry = module.__name__.rpartition(".")[2]
    check_keywords(entry, parameters, keywords(module.as_top_level_api, skip=2))

    def fit(rng_key: Array, logdensity_fn: Callable[..., Array], position: Any) -> tuple[Any, Any]:
        vi = module.as_top_level_api(logdensity_fn, optimizer, **parameters)
        keys = random.split(rng_key, num_steps)
        return lax.scan(lambda state, key: vi.step(key, state), vi.init(position), keys)

    return VI(model, fit, module.sample, num_draws=num_draws, init_strategy=init_strategy)


def _no_logdensity(position: Any) -> Array:  # pragma: no cover
    msg = "this BlackJAX algorithm was built to check its arguments or to draw, not to fit"
    raise AssertionError(msg)
