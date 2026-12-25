# smc.SMC

A tempering algorithm of BlackJAX on a NumPyro model, ready to run.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/smc.py#L130-L279)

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

Build it with an entry of this module, for example [adaptive_tempered_smc()](../reference/smc.adaptive_tempered_smc.md#blackro.smc.adaptive_tempered_smc). The constructor can change. For an algorithm without an entry, use [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood).

## Parameters

`model: Model`  
NumPyro model.

`num_particles: int`  
Number of particles.

`row: _Row`  
How the BlackJAX algorithm takes its schedule and its sizes.

`build: _Build`  
Called as `build(particles, logprior_fn, loglikelihood_fn)`, returns the algorithm.

`schedule: np.ndarray | None`  
Tempering parameters of the iterations, or `None` for an adaptive algorithm.

`num_iterations: int`  
Length of the schedule, or the cap on the iterations.

`resampling_fn: ResamplingFn`  
Resamples the final particles by their weights.

`mcmc_parameters: dict[str, Any] | None`  
Parameters of the inner kernel, or `None` under a wrapper, whose state holds them.

## Attributes

`model`  
The NumPyro model.

`num_particles`  
Number of particles.

## Methods

| Name | Description |
|----|----|
| [run()](#blackro.smc.SMC.run) | Draw the particles from the prior and temper them to the posterior. |

### run()

Draw the particles from the prior and temper them to the posterior.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/smc.py#L185-L279)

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

#### Raises

`ValueError`  
If [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood) rejects the model.

#### Notes

`run` can be wrapped in `jax.jit`, and in `jax.vmap` over keys, where every run continues until the slowest one ends. A compiled function cannot raise, so check `converged`.
