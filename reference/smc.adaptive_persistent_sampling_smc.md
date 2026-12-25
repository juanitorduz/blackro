# smc.adaptive_persistent_sampling_smc()

Run `blackjax.adaptive_persistent_sampling_smc` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/smc.py#L535-L617)

``` python
smc.adaptive_persistent_sampling_smc(
    model,
    *,
    num_particles,
    max_iterations,
    mcmc_step_fn=None,
    mcmc_init_fn=None,
    mcmc_parameters=None,
    resampling_fn=resampling.systematic,
    **parameters,
)
```

Persistent sampling whose schedule follows the effective sample size of the particles of all iterations.

## Parameters

`model: Model`  
NumPyro model with continuous latent sites and a proper prior for each.

`num_particles: int`  
Number of particles of one iteration.

`max_iterations: int`  
Largest number of iterations, required as in BlackJAX because it sizes the memory. BlackJAX does not enforce it and this entry does: a run that reaches it below tempering parameter 1 has `converged=False`.

`mcmc_step_fn: StepFn | None = None`  
The inner kernel, as in [tempered_smc()](../reference/smc.tempered_smc.md#blackro.smc.tempered_smc). Without the three arguments of the inner kernel the entry uses the default kernel of [inner_kernel_tuning()](../reference/smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning).

`mcmc_init_fn: InitFn | None = None`  
Builds the state of the inner kernel.

`mcmc_parameters: dict[str, Any] | None = None`  
The parameters of the inner kernel, each an array with a leading axis of length 1 or `num_particles`.

`resampling_fn: ResamplingFn = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`.

`**parameters: Any`  
The other arguments of `blackjax.adaptive_persistent_sampling_smc`, for example `target_ess` and `num_mcmc_steps`, with BlackJAX's defaults.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult).

## Raises

`TypeError`  
For a keyword that `blackjax.adaptive_persistent_sampling_smc` does not take, for an inner kernel that is given in part, and for a size that is not an integer.

`ValueError`  
For fewer than 2 particles, and for `max_iterations` below 1.

## Notes

- The state holds `max_iterations + 1` copies of the particles, also when the run stops early.
- `target_ess` is in units of `num_particles` and may exceed 1, because the effective sample size counts the particles of all iterations. With BlackJAX's default of 3 the first three iterations stay at tempering parameter 0, so set `max_iterations` well above `target_ess`.
- `samples` are the particles of the last iteration, as for [persistent_sampling_smc()](../reference/smc.persistent_sampling_smc.md#blackro.smc.persistent_sampling_smc).

## Examples

``` python
smc = blackro.adaptive_persistent_sampling_smc(model, num_particles=1_000, max_iterations=60)
result = smc.run(random.key(0), x, y)
```
