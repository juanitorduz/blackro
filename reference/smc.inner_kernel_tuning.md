# smc.inner_kernel_tuning()

Run `blackjax.inner_kernel_tuning` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/smc.py#L620-L737)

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

`model: Model`  
NumPyro model with continuous latent sites and a proper prior for each.

`smc_algorithm: GenerateSamplingAPI`  
The BlackJAX algorithm to wrap, as in BlackJAX: `blackjax.tempered_smc`, `blackjax.adaptive_tempered_smc`, `blackjax.persistent_sampling_smc` or `blackjax.adaptive_persistent_sampling_smc`.

`num_particles: int`  
Number of particles.

`schedule: ArrayLike | None = None`  
The tempering parameters of the iterations, ending at exactly 1; for a wrapped algorithm with a fixed schedule, and only then.

`max_iterations: int | None = None`  
Largest number of iterations; for a wrapped algorithm that sets its own schedule, and only then. It has no default here.

`mcmc_step_fn: StepFn | None = None`  
The inner kernel, called as `mcmc_step_fn(rng_key, state, logdensity_fn, **parameters)`. Without the four arguments of the inner kernel the entry uses the default kernel, see *Notes*.

`mcmc_init_fn: InitFn | None = None`  
Builds the state of the inner kernel, called as `mcmc_init_fn(position, logdensity_fn)`.

`mcmc_parameter_update_fn: Callable[…, dict[str, Any]] | None = None`  
Called as `mcmc_parameter_update_fn(rng_key, state, info)` with the state and the info of the wrapped algorithm after an iteration; returns the parameters of the inner kernel for the next one, in the format of `mcmc_parameters`.

`initial_parameter_value: dict[str, Any] | None = None`  
The parameters of the inner kernel for the first iteration.

`resampling_fn: ResamplingFn = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`.

`**parameters: Any`  
`num_mcmc_steps` of `blackjax.inner_kernel_tuning`, and the arguments of `smc_algorithm`, for example `target_ess`, which `blackjax.adaptive_tempered_smc` requires.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult). Its `parameters` are the tuned parameters after the last iteration.

## Raises

`TypeError`  
For a keyword that neither `blackjax.inner_kernel_tuning` nor `smc_algorithm` takes, a required argument of `smc_algorithm` that is missing, an inner kernel that is given in part, a `schedule` or `max_iterations` that `smc_algorithm` does not use, and a size that is not an integer.

`ValueError`  
If `smc_algorithm` is not one of the four algorithms, for fewer than 2 particles, for `max_iterations` below 1, and if the schedule decreases, has a negative or `NaN` value, or does not end at exactly 1.

## Notes

- The default inner kernel is HMC with 4 integration steps. After every iteration its inverse mass matrix is the diagonal of the variances of the particles, so the step size of 0.25 is in units of their standard deviation.
- The update function does not see the previous parameters, so it cannot adapt a step size from the acceptance rate.
- Wrappers cannot be nested: `smc_returns_state_with_parameter_override` is not an argument.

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
