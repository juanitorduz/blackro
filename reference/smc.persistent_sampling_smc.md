# smc.persistent_sampling_smc()

Run `blackjax.persistent_sampling_smc` on a NumPyro model, with a fixed schedule.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/smc.py#L448-L532)

``` python
smc.persistent_sampling_smc(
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

Persistent sampling keeps the particles of all iterations and weights them together, so an iteration resamples from all of them.

## Parameters

`model: Model`  
NumPyro model with continuous latent sites and a proper prior for each.

`schedule: ArrayLike`  
The tempering parameters of the iterations, increasing, one per iteration. The start at 0 is not part of it, and the last value is exactly 1. BlackJAX's `n_schedule` is its length.

`num_particles: int`  
Number of particles of one iteration.

`mcmc_step_fn: StepFn | None = None`  
The inner kernel, as in [tempered_smc()](../reference/smc.tempered_smc.md#blackro.smc.tempered_smc). Without the three arguments of the inner kernel the entry uses the default kernel of [inner_kernel_tuning()](../reference/smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning).

`mcmc_init_fn: InitFn | None = None`  
Builds the state of the inner kernel.

`mcmc_parameters: dict[str, Any] | None = None`  
The parameters of the inner kernel, each an array with a leading axis of length 1 or `num_particles`.

`resampling_fn: ResamplingFn = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`.

`**parameters: Any`  
The other arguments of `blackjax.persistent_sampling_smc`, for example `num_mcmc_steps`, with BlackJAX's defaults.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult).

## Raises

`TypeError`  
For a keyword that `blackjax.persistent_sampling_smc` does not take, `n_schedule` included, for an inner kernel that is given in part, and for a size that is not an integer.

`ValueError`  
If the schedule decreases, has a negative or `NaN` value, or does not end at exactly 1, and for fewer than 2 particles.

## Notes

- The state holds `len(schedule) + 1` copies of the particles.
- `samples` are the particles of the last iteration, which BlackJAX resampled and moved at tempering parameter 1. `result.state.persistent_particles` and `result.state.persistent_weights` hold the larger weighted sample of all iterations.
- A poor schedule shows in the log evidence first, as for [tempered_smc()](../reference/smc.tempered_smc.md#blackro.smc.tempered_smc).

## Examples

``` python
schedule = jnp.geomspace(1e-3, 1.0, 20)
smc = blackro.persistent_sampling_smc(model, schedule=schedule, num_particles=1_000)
result = smc.run(random.key(0), x, y)
```
