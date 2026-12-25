# ns.NS

A nested sampler of BlackJAX on a NumPyro model, ready to run.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/ns.py#L84-L235)

``` python
ns.NS(
    model,
    algorithm,
    *,
    num_live,
    num_draws,
    tolerance,
    max_iterations,
    num_inner_steps,
    num_delete,
    parameters,
)
```

Build it with [nss()](../reference/ns.nss.md#blackro.ns.nss) or [nsswig()](../reference/ns.nsswig.md#blackro.ns.nsswig). The constructor can change. For a sampler without an entry, use [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood).

## Parameters

`model: Model`  
NumPyro model.

`algorithm: GenerateSamplingAPI`  
`blackjax.nss` or `blackjax.nsswig`.

`num_live: int`  
Number of live points.

`num_draws: int`  
Number of posterior draws in the result.

`tolerance: float`  
Log of the evidence ratio of live to dead points at which the run stops.

`max_iterations: int`  
Cap on the iterations.

`num_inner_steps: int | None`  
Number of inner steps for a new point, or `None` to set it from the dimension.

`num_delete: int`  
Number of points that an iteration replaces.

`parameters: dict[str, Any]`  
Other arguments of `algorithm`.

## Attributes

`model`  
The NumPyro model.

`num_live`  
Number of live points.

## Methods

| Name | Description |
|----|----|
| [run()](#blackro.ns.NS.run) | Draw the live points from the prior and compress them to the posterior. |

### run()

Draw the live points from the prior and compress them to the posterior.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/ns.py#L142-L235)

``` python
run(
    rng_key,
    *model_args,
    **model_kwargs,
)
```

#### Parameters

`rng_key: Array`  
PRNG key for the live points, the iterations, the simulated volumes and the posterior draws.

`*model_args: Any`  
Positional arguments of the model.

`**model_kwargs: Any`  
Keyword arguments of the model.

#### Returns

`NSResult`  
The posterior draws on the sites of the model, the log evidence with its standard deviation, whether the run converged, and the points of the run.

#### Raises

`ValueError`  
If [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood) rejects the model.

#### Notes

`run` can be wrapped in `jax.jit`, and in `jax.vmap` over keys. A compiled function cannot raise, so check `converged`.
