# smc.tempered_smc()

Run `blackjax.tempered_smc` on a NumPyro model: tempered SMC with a fixed schedule.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/smc.py#L277-L364)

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

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites and a proper prior for each.

`schedule: Any`  
The tempering parameters of the iterations, increasing, one per iteration. The start at 0 is not part of it, and the last value is exactly 1.

`num_particles: int`  
Number of particles.

`mcmc_step_fn: Callable[…, Any] | None = None`  
The inner kernel, called as `mcmc_step_fn(rng_key, state, logdensity_fn, **parameters)`, for example `blackjax.hmc.build_kernel()`. Without the three arguments of the inner kernel the entry uses the default kernel of [inner_kernel_tuning()](../reference/smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning).

`mcmc_init_fn: Callable[…, Any] | None = None`  
Builds the state of the inner kernel, called as `mcmc_init_fn(position, logdensity_fn)`, for example `blackjax.hmc.init`.

`mcmc_parameters: dict[str, Any] | None = None`  
The parameters of the inner kernel, each an array with a leading axis: of length 1 for a value that all particles share, or of length `num_particles`.

`resampling_fn: Callable[…, Array] = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`. The entry also resamples the final particles with it.

`**parameters: Any`  
The other arguments of `blackjax.tempered_smc`, for example `num_mcmc_steps`, with BlackJAX's defaults.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult).

## Raises

`TypeError`  
For a keyword that `blackjax.tempered_smc` does not take, and for an inner kernel that is given in part.

`ValueError`  
If the schedule decreases, has a negative or `NaN` value, or does not end at exactly 1, and for fewer than 2 particles.

## Notes

- **There is no safe default schedule.** A poor schedule shows in the log evidence before it shows in the posterior moments. On a regression with wide priors and 1,000 particles, the standard deviation of the log evidence over 16 keys was 0.6 to 0.9 for 10 linear steps, and below 0.1 for 50 linear steps and for 12 geometric steps from 0.001. The posterior moments were right in all of these runs. [adaptive_tempered_smc()](../reference/smc.adaptive_tempered_smc.md#blackro.smc.adaptive_tempered_smc) finds the schedule itself: below 0.1 in 10 or 11 iterations.
- **A large last step leaves few distinct draws,** because the draws are the particles resampled by their last weights: a schedule that jumped from 0.1 to 1 left an effective sample size of 4 of 1,000. `result.state.weights` shows it.
- **The last value is compared with 1 as it is given.** `jnp.linspace(0, 1, n + 1)[1:]` and `jnp.geomspace(1e-3, 1, n)` end at 1; a cumulative sum of equal steps often does not.

## Examples

``` python
smc = blackro.tempered_smc(model, schedule=jnp.geomspace(1e-3, 1.0, 20), num_particles=1_000)
result = smc.run(random.key(0), x, y)
```
