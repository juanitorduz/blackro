# vi.VI

Run a variational approximation on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L72-L324)

``` python
vi.VI(
    model,
    fit,
    draw,
    *,
    num_draws=1000,
    num_starts=None,
    init_strategy=init_to_uniform,
    has_guide=True,
)
```

Two functions declare the approximation. [VI](../reference/vi.VI.md#blackro.vi.VI) supplies their inputs from the model, maps the draws back to the sites, and builds the guide. The entries of this module are presets of it; write the two functions yourself for an approximation that has no entry.

## Parameters

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites.

`fit: Callable[…, tuple[Any, Any]]`  
`fit(rng_key, logdensity_fn, position) -> (state, info)`. `logdensity_fn` takes one unconstrained position. `position` is one unconstrained start, a dictionary of sites, or has a leading axis of `num_starts` when that is set. `state` and `info` are trees of arrays.

`draw: Callable[…, dict[str, Array]]`  
`draw(rng_key, state, num_draws) -> positions`, the same dictionary of sites with a leading axis of `num_draws`. It gets no log density.

`num_draws: int = 1000`  
Number of posterior draws of a run.

`num_starts: int | None = None`  
Number of starts that `fit` takes, or `None` for one start without a leading axis.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy for the starts.

`has_guide: bool = True`  
`False` for an approximation whose state is not a distribution to draw from, as the particles of [svgd](../reference/vi.svgd.md#blackro.vi.svgd). The attribute [guide](../reference/vi.VI.md#blackro.vi.VI.guide) then raises.

## Attributes

`model`  
The model, under the name that `numpyro.infer.SVI` gives it.

## Notes

- **A model without a valid start gives `NaN` draws under `jax.jit` and `jax.vmap`.** NumPyro raises `RuntimeError` when no start has a finite log density and gradient, for example for an observation outside the support of its likelihood. A compiled function cannot raise, so there the draws and `params` are marked as [mark_unconverged](../reference/util.mark_unconverged.md#blackro.util.mark_unconverged) does.
- **`run` writes one static record to the object:** the names of the leaves of the state, its tree definition and the names of the `param` sites of the model, as NumPyro's automatic guides record their prototype at the first call. It holds no shapes, no arrays and no log density.
- **The guide belongs to the last trace of `run`,** and raises before the first one.
- **A latent site that the fit did not have is drawn from the model,** as with NumPyro's guides: for example a site that the model samples only for predictions.
- **A `param` site of the model keeps the value that it had in the fit,** in the draws and in the guide.
- **The guide takes the `params` of one run.** With the batched `params` of a `jax.vmap` over keys it raises: `ValueError` when the draws do not have the shapes of the sites, and before that a shape error of JAX when BlackJAX cannot draw from the batched state. Select one fit first: `jax.tree.map(lambda leaf: leaf[0], result.params)`.
- **`result.params` is the whole state of BlackJAX in flat form,** with the state of the optimizer or the history of L-BFGS in it.
- **`Predictive(vi.guide, ...)` also returns the deterministic sites,** which NumPyro's `AutoNormal` does not.
- **The draws in a tree from `arviz.from_numpyro_svi` are new draws from the guide,** not `result.samples`. For those use [inference_adapter](../reference/util.inference_adapter.md#blackro.util.inference_adapter).
- **No progress bar, and no continuation** of a fit that did not converge: run again with a larger budget.

## Examples

A Gaussian at the mode with the inverse Hessian as its covariance, as an approximation of your own. Adam walks to the mode from the start, and Newton steps finish:

``` python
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

## Attributes

| Name | Description |
|----|----|
| [guide](#blackro.vi.VI.guide) | NumPyro guide that draws from the fitted approximation, given `result.params`. |

### guide

NumPyro guide that draws from the fitted approximation, given `result.params`.

`guide: Callable[…, None]`

#### Raises

`RuntimeError`  
Before the first `run`, and for an approximation without a guide.

## Methods

| Name                        | Description                             |
|-----------------------------|-----------------------------------------|
| [run()](#blackro.vi.VI.run) | Fit the approximation and draw from it. |

### run()

Fit the approximation and draw from it.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L198-L257)

``` python
run(
    rng_key,
    *model_args,
    **model_kwargs,
)
```

#### Parameters

`rng_key: Array`  
PRNG key for the starts, the fit and the draws.

`*model_args: Any`  
Positional arguments of the model.

`**model_kwargs: Any`  
Keyword arguments of the model.

#### Returns

`VIResult`  
The draws on the sites of the model, the state and the report of BlackJAX, and the state in flat form for the guide.
