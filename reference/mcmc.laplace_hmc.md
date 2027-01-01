# mcmc.laplace_hmc()

Run `blackjax.laplace_hmc` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.3.0/blackro/mcmc.py#L1585-L1669)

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

`model: Model`  
NumPyro model.

`latent: str | Sequence[str]`  
Names of the latent sites that the Laplace approximation marginalizes. The sampler runs on the other latent sites.

`theta_init: Position | None = None`  
Start of the inner optimizer, one unconstrained value per site in `latent`. Zeros when `None`.

`optimizer_kwargs: dict[str, Any] | None = None`  
Options of the inner L-BFGS optimizer, for example `{"maxiter": 50}`. BlackJAX takes them as loose keywords.

`adaptation: Adaptation | None = None`  
`None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: InitStrategy = init_to_uniform`  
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

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or a required one is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function, `latent` is empty, or `theta_init` does not have one start per site in `latent`.

## Notes

- `inverse_mass_matrix` has one entry per unconstrained value of the sites that are not in `latent`.
- The draws of the sites in `latent` come from the Laplace approximation, one per step, and are in `mcmc.get_samples()`. Each site matches the posterior where its conditional is close to Gaussian. A quantity computed from many of them, such as their mean, can still be biased. With a Gaussian likelihood the approximation is exact.
- `info.lbfgs_hit_maxiter` shows whether the inner optimizer ran out of iterations. `info.lbfgs_converged` is usually 0, because the optimizer rarely reaches BlackJAX's default gradient tolerance of 1e-8.
- BlackJAX ignores an unknown key in `optimizer_kwargs`.
- [potential_energy](../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.potential_energy) is not available, because the state has no log density of all sites.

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
