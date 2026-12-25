# mcmc.hmc()

Run `blackjax.hmc`, Hamiltonian Monte Carlo with a fixed trajectory, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L662-L717)

``` python
mcmc.hmc(
    model,
    *,
    adaptation="default",
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

## Parameters

`model: Model`  
NumPyro model.

`adaptation: Literal["default"] | Adaptation | None = "default"`  
`"default"` for BlackJAX's Stan-style window adaptation, `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation of your own.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Under BlackJAX's names. `num_integration_steps` is required. With the default adaptation: the options of `blackjax.window_adaptation` (see [nuts()](../reference/mcmc.nuts.md#blackro.mcmc.nuts)), and `divergence_threshold`, `integrator` and `build_proposal` of `blackjax.hmc`. Otherwise the parameters of `blackjax.hmc`, of which `step_size` and `inverse_mass_matrix` are also required with `adaptation=None`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, a required one is missing, or the default adaptation sets it.

`ValueError`  
If `adaptation` is something else, or `cross_chain=True` with the default adaptation.

## Notes

- The chain can stand still with an acceptance rate near 1 when `num_integration_steps` times the tuned step size is close to a full period of the posterior (2 pi in the tuned metric), because the trajectory then ends where it started. Check the effective sample size, and change `num_integration_steps` or use [nuts()](../reference/mcmc.nuts.md#blackro.mcmc.nuts).
- With the default adaptation, `integrator` goes to the adaptation and to the sampler, and `divergence_threshold` and `build_proposal` go to the sampler only.
