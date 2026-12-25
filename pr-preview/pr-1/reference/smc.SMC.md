# smc.SMC

A tempering algorithm of BlackJAX on a NumPyro model, ready to run.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/smc.py#L138-L274)

``` python
smc.SMC(
    model,
    num_particles,
    row,
    build,
    *,
    schedule,
    num_iterations,
    resampling_fn,
    mcmc_parameters,
)
```

The entries of this module return it, for example [adaptive_tempered_smc()](../reference/smc.adaptive_tempered_smc.md#blackro.smc.adaptive_tempered_smc). Its constructor is not public and can change: an SMC algorithm without an entry runs on the inputs that [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood) builds.

## Attributes

`model`  
The NumPyro model.

`num_particles`  
Number of particles.

## Notes

- **The model needs a proper prior and continuous latent sites,** because the particles start as draws from the prior. See [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood).
- **No progress bar, and no continuation** of a run that did not converge: run again with a larger `max_iterations`.

## Methods

| Name | Description |
|----|----|
| [run()](#blackro.smc.SMC.run) | Draw the particles from the prior and temper them to the posterior. |

### run()

Draw the particles from the prior and temper them to the posterior.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/smc.py#L183-L274)

``` python
run(
    rng_key,
    *model_args,
    **model_kwargs,
)
```

#### Parameters

`rng_key: Array`  
PRNG key for the particles, the iterations and the final resampling.

`*model_args: Any`  
Positional arguments of the model.

`**model_kwargs: Any`  
Keyword arguments of the model.

#### Returns

`SMCResult`  
The posterior draws on the sites of the model, the log evidence, whether the run converged, and what BlackJAX ended with.

#### Notes

The loop is one `jax.lax.while_loop`, so a compiled function cannot stop with an error: read `converged`. Under `jax.vmap` over keys, every run continues until the slowest one ends, and a run that ended keeps its state.
