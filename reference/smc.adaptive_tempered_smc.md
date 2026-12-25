# smc.adaptive_tempered_smc()

Run `blackjax.adaptive_tempered_smc` on a NumPyro model: the schedule follows the ESS.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/smc.py#L367-L445)

``` python
smc.adaptive_tempered_smc(
    model,
    *,
    num_particles,
    max_iterations=200,
    target_ess=0.5,
    mcmc_step_fn=None,
    mcmc_init_fn=None,
    mcmc_parameters=None,
    resampling_fn=resampling.systematic,
    **parameters,
)
```

Every iteration raises the tempering parameter until the effective sample size of the particles is `target_ess * num_particles`, and the run ends when the parameter is 1.

## Parameters

`model: Model`  
NumPyro model with continuous latent sites and a proper prior for each.

`num_particles: int`  
Number of particles.

`max_iterations: int = 200`  
Largest number of iterations. BlackJAX has no such bound; a run that reaches it below tempering parameter 1 has `converged=False`.

`target_ess: float = 0.5`  
Effective sample size that an iteration keeps, as a fraction of `num_particles`. BlackJAX has no default for it.

`mcmc_step_fn: StepFn | None = None`  
The inner kernel, as in [tempered_smc()](../reference/smc.tempered_smc.md#blackro.smc.tempered_smc). Without the three arguments of the inner kernel the entry uses the default kernel of [inner_kernel_tuning()](../reference/smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning).

`mcmc_init_fn: InitFn | None = None`  
Builds the state of the inner kernel.

`mcmc_parameters: dict[str, Any] | None = None`  
The parameters of the inner kernel, each an array with a leading axis of length 1 or `num_particles`.

`resampling_fn: ResamplingFn = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`. The entry also resamples the final particles with it.

`**parameters: Any`  
The other arguments of `blackjax.adaptive_tempered_smc`, for example `num_mcmc_steps` and `root_solver`, with BlackJAX's defaults, and those of its `**extra_parameters`.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult).

## Raises

`TypeError`  
For a keyword that `blackjax.adaptive_tempered_smc` does not take, for an inner kernel that is given in part, and for a size that is not an integer.

`ValueError`  
For fewer than 2 particles, and for `max_iterations` below 1.

## Examples

``` python
smc = blackro.adaptive_tempered_smc(model, num_particles=2_000)
result = jax.jit(smc.run)(random.key(0), x, y)
result.log_evidence, result.converged, result.num_iterations
```
