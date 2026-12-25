# mcmc.laplace_dmhmc()

Run `blackjax.laplace_dmhmc` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1590-L1644)

``` python
mcmc.laplace_dmhmc(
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

Dynamic multinomial HMC runs on some latent sites, and a Laplace approximation marginalizes the others.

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
Parameters of `blackjax.laplace_dmhmc` under BlackJAX's names: `step_size` and `inverse_mass_matrix` (required), `divergence_threshold`, `integrator`, `next_random_arg_fn`, `integration_steps_fn`, `integration_steps_params` and `build_proposal`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

The limits are those of [laplace_hmc()](../reference/mcmc.laplace_hmc.md#blackro.mcmc.laplace_hmc).
