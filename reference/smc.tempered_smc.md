# smc.tempered_smc()

Run `blackjax.tempered_smc` on a NumPyro model: tempered SMC with a fixed schedule.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/smc.py#L282-L364)

``` python
smc.tempered_smc(
    model,
    *,
    schedule,
    num_particles,
    mcmc_step_fn=None,
    mcmc_init_fn=None,
    mcmc_parameters=None,
    resampling_fn=resampling.systematic,
    **parameters,
)
```

## Parameters

`model: Model`  
NumPyro model with continuous latent sites and a proper prior for each.

`schedule: ArrayLike`  
The tempering parameters of the iterations, increasing, one per iteration. The start at 0 is not part of it, and the last value is exactly 1.

`num_particles: int`  
Number of particles.

`mcmc_step_fn: StepFn | None = None`  
The inner kernel, called as `mcmc_step_fn(rng_key, state, logdensity_fn, **parameters)`, for example `blackjax.hmc.build_kernel()`. Without the three arguments of the inner kernel the entry uses the default kernel of [inner_kernel_tuning()](../reference/smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning).

`mcmc_init_fn: InitFn | None = None`  
Builds the state of the inner kernel, called as `mcmc_init_fn(position, logdensity_fn)`, for example `blackjax.hmc.init`.

`mcmc_parameters: dict[str, Any] | None = None`  
The parameters of the inner kernel, each an array with a leading axis: of length 1 for a value that all particles share, or of length `num_particles`.

`resampling_fn: ResamplingFn = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`. The entry also resamples the final particles with it.

`**parameters: Any`  
The other arguments of `blackjax.tempered_smc`, for example `num_mcmc_steps`, with BlackJAX's defaults.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult).

## Raises

`TypeError`  
For a keyword that `blackjax.tempered_smc` does not take, for an inner kernel that is given in part, and for a size that is not an integer.

`ValueError`  
If the schedule decreases, has a negative or `NaN` value, or does not end at exactly 1, and for fewer than 2 particles.

## Notes

- A poor schedule shows in the log evidence before it shows in the posterior. Geometric steps from a small value usually work better than linear ones, and [adaptive_tempered_smc()](../reference/smc.adaptive_tempered_smc.md#blackro.smc.adaptive_tempered_smc) finds the schedule itself.
- A large last step leaves few distinct draws, because the draws are the particles resampled by their last weights, `result.state.weights`.
- `jnp.linspace(0, 1, n + 1)[1:]` and `jnp.geomspace(1e-3, 1, n)` end at exactly 1. A cumulative sum of equal steps often does not.

## Examples

``` python
smc = blackro.tempered_smc(model, schedule=jnp.geomspace(1e-3, 1.0, 20), num_particles=1_000)
result = smc.run(random.key(0), x, y)
```
