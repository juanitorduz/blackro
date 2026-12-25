# vi.VI

Run a variational approximation on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/vi.py#L59-L307)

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

`fit` and `draw` define the approximation. [VI](../reference/vi.VI.md#blackro.vi.VI) supplies their inputs from the model, maps the draws back to the sites, and builds the guide. The entries of this module are presets of it.

## Parameters

`model: Model`  
NumPyro model with continuous latent sites.

`fit: Callable[[Array, LogDensityFn, Position], tuple[PyTree, PyTree]]`  
`fit(rng_key, logdensity_fn, position) -> (state, info)`. `logdensity_fn` takes one unconstrained position. `position` is one unconstrained start, a dictionary of sites, or has a leading axis of `num_starts` when that is set. `state` and `info` are trees of arrays.

`draw: Callable[[Array, PyTree, int], Position]`  
`draw(rng_key, state, num_draws) -> positions`, the same dictionary of sites with a leading axis of `num_draws`. It gets no log density.

`num_draws: int = 1000`  
Number of posterior draws of a run.

`num_starts: int | None = None`  
Number of starts that `fit` takes, or `None` for one start without a leading axis.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy for the starts.

`has_guide: bool = True`  
`False` for an approximation whose state is not a distribution to draw from, as the particles of [svgd](../reference/vi.svgd.md#blackro.vi.svgd). The attribute [guide](../reference/vi.VI.md#blackro.vi.VI.guide) then raises.

## Attributes

`model`  
The model, under the name that `numpyro.infer.SVI` gives it.

## Notes

- `run` can be wrapped in `jax.jit` and `jax.vmap`. NumPyro raises `RuntimeError` for a model without a valid start, and a compiled `run` returns `NaN` draws and `params` instead.
- The guide belongs to the last trace of `run`, and takes the `params` of one run. Select one from a batch with `jax.tree.map(lambda leaf: leaf[0], result.params)`.
- The guide draws a latent site that the fit did not have from the model, for example a site that the model samples only for predictions. A `param` site keeps the value of the fit.
- `Predictive(vi.guide, ...)` also returns the deterministic sites.
- `arviz.from_numpyro_svi` stores new draws from the guide. To store `result.samples`, use [inference_adapter](../reference/util.inference_adapter.md#blackro.util.inference_adapter).

## Examples

An approximation of your own: a Gaussian at the mode, with the inverse Hessian as covariance. Adam walks to the mode, and Newton steps finish:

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

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/vi.py#L168-L235)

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

#### Raises

`RuntimeError`  
If no start has a finite log density and gradient, outside a compiled function.

`ValueError`  
If the draws of the approximation do not have the shapes of the latent sites.
