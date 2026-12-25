# smc.inner_kernel_tuning()

Run `blackjax.inner_kernel_tuning` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/smc.py#L617-L738)

``` python
smc.inner_kernel_tuning(
    model,
    *,
    smc_algorithm,
    num_particles,
    schedule=None,
    max_iterations=None,
    mcmc_step_fn=None,
    mcmc_init_fn=None,
    mcmc_parameter_update_fn=None,
    initial_parameter_value=None,
    resampling_fn=resampling.systematic,
    **parameters,
)
```

The wrapper computes the parameters of the inner kernel again from the particles after every iteration of the algorithm that it wraps.

## Parameters

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites and a proper prior for each.

`smc_algorithm: Any`  
The BlackJAX algorithm to wrap, as in BlackJAX: `blackjax.tempered_smc`, `blackjax.adaptive_tempered_smc`, `blackjax.persistent_sampling_smc` or `blackjax.adaptive_persistent_sampling_smc`.

`num_particles: int`  
Number of particles.

`schedule: Any = None`  
The tempering parameters of the iterations, ending at exactly 1; for a wrapped algorithm with a fixed schedule, and only then.

`max_iterations: int | None = None`  
Largest number of iterations; for a wrapped algorithm that sets its own schedule, and only then. It has no default here.

`mcmc_step_fn: Callable[…, Any] | None = None`  
The inner kernel, called as `mcmc_step_fn(rng_key, state, logdensity_fn, **parameters)`. Without the four arguments of the inner kernel the entry uses the default kernel, see *Notes*.

`mcmc_init_fn: Callable[…, Any] | None = None`  
Builds the state of the inner kernel, called as `mcmc_init_fn(position, logdensity_fn)`.

`mcmc_parameter_update_fn: Callable[…, dict[str, Any]] | None = None`  
Called as `mcmc_parameter_update_fn(rng_key, state, info)` with the state and the info of the wrapped algorithm after an iteration; returns the parameters of the inner kernel for the next one, in the format of `mcmc_parameters`.

`initial_parameter_value: dict[str, Any] | None = None`  
The parameters of the inner kernel for the first iteration.

`resampling_fn: Callable[…, Array] = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`.

`**parameters: Any`  
`num_mcmc_steps` of `blackjax.inner_kernel_tuning`, and the arguments of `smc_algorithm`, for example `target_ess`, which `blackjax.adaptive_tempered_smc` requires.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult). Its `parameters` are the tuned parameters after the last iteration.

## Raises

`TypeError`  
For a keyword that neither `blackjax.inner_kernel_tuning` nor `smc_algorithm` takes, a required argument of `smc_algorithm` that is missing, an inner kernel that is given in part, and a `schedule` or `max_iterations` that `smc_algorithm` does not use.

`ValueError`  
If `smc_algorithm` is not one of the four algorithms, or the schedule does not end at exactly 1.

## Notes

- **The default inner kernel is HMC with the mass matrix of the particles.** After every iteration the inverse mass matrix is `blackjax.smc.tuning.from_particles.inverse_mass_matrix_from_particles(particles)`, the diagonal of their variances. The step size of 0.25 is then in units of the standard deviation of the particles, and a transition has 4 integration steps. On posteriors with 10, 30 and 60 parameters whose scales were 33 times apart, the acceptance rate stayed at 0.95 or more, and the mean error of the log evidence over 32 keys was at most 0.05 with 2,000 particles.
- **The update function does not see the previous parameters,** so it can compute them from the particles and cannot adapt a step size from the acceptance rate.
- **Wrappers are not nested.** `smc_returns_state_with_parameter_override` is not an argument of this entry.

## Examples

The default kernel with more inner steps:

``` python
smc = blackro.inner_kernel_tuning(
    model,
    smc_algorithm=blackjax.adaptive_tempered_smc,
    num_particles=2_000,
    max_iterations=200,
    target_ess=0.5,
    num_mcmc_steps=20,
)
result = smc.run(random.key(0), x, y)
result.parameters["inverse_mass_matrix"]
```
