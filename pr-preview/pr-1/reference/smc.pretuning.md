# smc.pretuning()

Run `blackjax.pretuning` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/smc.py#L741-L860)

``` python
smc.pretuning(
    model,
    *,
    smc_algorithm,
    num_particles,
    schedule=None,
    max_iterations=None,
    resampling_fn=resampling.systematic,
    **parameters,
)
```

The wrapper keeps one value per particle of the tuned parameters of the inner kernel. Before every iteration each particle takes one trial step, and the values are resampled by how far that step moved.

## Parameters

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites and a proper prior for each.

`smc_algorithm: Any`  
The BlackJAX algorithm to wrap, as in BlackJAX: `blackjax.tempered_smc` or `blackjax.adaptive_tempered_smc`.

`num_particles: int`  
Number of particles.

`schedule: Any = None`  
The tempering parameters of the iterations, ending at exactly 1; for `blackjax.tempered_smc`, and only then.

`max_iterations: int | None = None`  
Largest number of iterations; for `blackjax.adaptive_tempered_smc`, and only then. It has no default here.

`resampling_fn: Callable[…, Array] = resampling.systematic`  
A resampling function of `blackjax.smc.resampling`. The entry also resamples the final particles with it.

`**parameters: Any`  
The arguments of `blackjax.pretuning`, all required as in BlackJAX: `mcmc_step_fn`, `mcmc_init_fn`, `num_mcmc_steps`, `initial_parameter_value` and `pretune_fn`; and the arguments of `smc_algorithm`, for example `target_ess`.

## Returns

`SMC`  
An object whose `run(rng_key, *model_args, **model_kwargs)` returns an [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult). Its `parameters` are the parameters after the last iteration, the tuned ones with one value per particle.

## Raises

`TypeError`  
For a keyword that neither `blackjax.pretuning` nor `smc_algorithm` takes, a required argument that is missing, and a `schedule` or `max_iterations` that `smc_algorithm` does not use.

`ValueError`  
If `smc_algorithm` is not one of the two tempered algorithms, or the schedule does not end at exactly 1.

## Notes

- **There is no default inner kernel and no default setting.** `pretune_fn` comes from `blackjax.smc.pretuning.build_pretune`. Its `alpha` is added to a squared jumping distance and its `sigma_parameters` to the tuned values, so both depend on the scale of the posterior.
- **`initial_parameter_value` needs the size of the model.** A tuned parameter has one value per particle, with a leading axis of `num_particles`. BlackJAX's default measure needs a shared dense inverse mass matrix of shape `(1, d, d)`, where `d` is the number of unconstrained parameters of the model.
- **The persistent samplers cannot be wrapped:** `blackjax.pretuning` builds the state and replaces the update of the particles in a way that only the two tempered algorithms take.

## Examples

One HMC step size per particle on a model with two parameters:

``` python
step, init = blackjax.hmc.build_kernel(), blackjax.hmc.init
pretune_fn = blackjax.smc.pretuning.build_pretune(
    init,
    step,
    alpha=1e-4,
    sigma_parameters={"step_size": 0.05},
    n_particles=1_000,
    positive_parameters=["step_size"],
)
smc = blackro.pretuning(
    model,
    smc_algorithm=blackjax.adaptive_tempered_smc,
    num_particles=1_000,
    max_iterations=200,
    target_ess=0.5,
    mcmc_step_fn=step,
    mcmc_init_fn=init,
    num_mcmc_steps=10,
    initial_parameter_value={
        "step_size": jnp.geomspace(0.01, 1.0, 1_000),
        "inverse_mass_matrix": 0.1 * jnp.eye(2)[None],
        "num_integration_steps": jnp.array([10]),
    },
    pretune_fn=pretune_fn,
)
result = smc.run(random.key(0), obs)
```
