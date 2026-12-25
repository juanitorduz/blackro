# ns.NS

A nested sampler of BlackJAX on a NumPyro model, ready to run.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/ns.py#L109-L236)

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

The entries of this module return it: [nss()](../reference/ns.nss.md#blackro.ns.nss) and [nsswig()](../reference/ns.nsswig.md#blackro.ns.nsswig). Its constructor is not public and can change: a nested sampler without an entry runs on the inputs that [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood) builds.

## Attributes

`model`  
The NumPyro model.

`num_live`  
Number of live points.

## Notes

- **The model needs a proper prior and continuous latent sites,** because the live points start as draws from the prior. See [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood).
- **No progress bar, and no continuation** of a run that did not converge: run again with a larger `max_iterations`.

## Methods

| Name | Description |
|----|----|
| [run()](#blackro.ns.NS.run) | Draw the live points from the prior and compress them to the posterior. |

### run()

Draw the live points from the prior and compress them to the posterior.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/ns.py#L154-L236)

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
