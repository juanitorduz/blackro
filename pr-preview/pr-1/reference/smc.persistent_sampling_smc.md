# smc.persistent_sampling_smc()

Run `blackjax.persistent_sampling_smc` on a NumPyro model, with a fixed schedule.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/smc.py#L444-L529)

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

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites and a proper prior for each.

`schedule: Any`  
The tempering parameters of the iterations, increasing, one per iteration. The start at 0 is not part of it, and the last value is exactly 1. BlackJAX's `n_schedule` is its length.

`num_particles: int`  
Number of particles of one iteration.

`mcmc_step_fn: Callable[…, Any] | None = None`  
The inner kernel, as in [tempered_smc()](../reference/smc.tempered_smc.md#blackro.smc.tempered_smc). Without the three arguments of the inner kernel the entry uses the default kernel of [inner_kernel_tuning()](../reference/smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning).

`mcmc_init_fn: Callable[…, Any] | None = None`  
Builds the state of the inner kernel.

`mcmc_parameters: dict[str, Any] | None = None`  
The parameters of the inner kernel, each an array with a leading axis of length 1 or `num_particles`.

`resampling_fn: Callable[…, Array] = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`.

`**parameters: Any`  
The other arguments of `blackjax.persistent_sampling_smc`, for example `num_mcmc_steps`, with BlackJAX's defaults.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult).

## Raises

`TypeError`  
For a keyword that `blackjax.persistent_sampling_smc` does not take, `n_schedule` included, and for an inner kernel that is given in part.

`ValueError`  
If the schedule does not end at exactly 1.

## Notes

- **The memory grows with the schedule.** The state holds `len(schedule) + 1` copies of the particles.
- **`samples` are the particles of the last iteration,** which BlackJAX resampled and moved at tempering parameter 1. `result.state.persistent_particles` and `result.state.persistent_weights` hold the larger weighted sample of all iterations.
- **There is no safe default schedule,** as for [tempered_smc()](../reference/smc.tempered_smc.md#blackro.smc.tempered_smc). With 10 linear steps on the regression of that note, the log evidence was 0.7 to 0.9 too low on average over 16 keys, with a standard deviation of about 1.

## Examples

``` python
schedule = jnp.geomspace(1e-3, 1.0, 20)
smc = blackro.persistent_sampling_smc(model, schedule=schedule, num_particles=1_000)
result = smc.run(random.key(0), x, y)
```
