# mcmc.laplace_hmc()

Run `blackjax.laplace_hmc` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1437-L1518)

``` python
mcmc.laplace_hmc(
    model,
    *,
    latent,
    theta_init=None,
    optimizer_kwargs=None,
    adaptation=None,
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

HMC runs on some latent sites, and a Laplace approximation marginalizes the others.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`latent: str | Sequence[str]`  
Names of the latent sites that the Laplace approximation marginalizes. The sampler runs on the other latent sites.

`theta_init: dict[str, Array] | None = None`  
Start of the inner optimizer, one unconstrained value per site in `latent`. Zeros when `None`.

`optimizer_kwargs: dict[str, Any] | None = None`  
Options of the inner L-BFGS optimizer, for example `{"maxiter": 50}`. BlackJAX takes them as loose keywords.

`adaptation: Callable[…, AdaptationAlgorithm] | None = None`  
`None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"`.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Parameters of `blackjax.laplace_hmc` under BlackJAX's names: `step_size`, `inverse_mass_matrix` and `num_integration_steps` (required), `divergence_threshold`, `integrator` and `build_proposal`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

- **The chain holds the other sites only.** `inverse_mass_matrix` has one entry per unconstrained value of the sites that are not in `latent`.
- **The draws of the sites in `latent` come from a Gaussian approximation,** one draw per step from BlackJAX's `sample_theta`. Each site matches the posterior where its conditional is close to Gaussian. A quantity computed from many of them can still be off: on a model with 30 Poisson counts their mean was 0.5 posterior standard deviations off. With a Gaussian likelihood the approximation is exact.
- **Do not use `Predictive` to get the sites in `latent`.** It would draw them from the prior. They are in `mcmc.get_samples()`.
- **`info.lbfgs_converged` reads 0 on ordinary models.** BlackJAX sets it when the gradient norm is at most `gtol`, 1e-8 by default, which the inner optimizer rarely reaches. `info.lbfgs_hit_maxiter` shows whether it ran out of iterations.
- **A misspelled key inside `optimizer_kwargs` gives no error:** BlackJAX takes any key there.
- [potential_energy](../reference/blackro.mcmc.KernelState.potential_energy.md) is not available: the state has no log density of all sites.

## Examples

``` python
kernel = blackro.laplace_hmc(
    model,
    latent=["t"],
    step_size=0.25,
    inverse_mass_matrix=jnp.ones(2) * 0.05,
    num_integration_steps=8,
)
mcmc = MCMC(kernel, num_warmup=500, num_samples=2_000)
mcmc.run(random.key(0), y)
```
