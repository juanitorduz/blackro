# mcmc.hmc()

Run `blackjax.hmc`, Hamiltonian Monte Carlo with a fixed trajectory, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L646-L698)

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

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Literal["default"] | Callable[…, AdaptationAlgorithm] | None = "default"`  
`"default"` for BlackJAX's Stan-style window adaptation, `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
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

## Notes

- **With the default adaptation the chain can stand still, with no divergence and an acceptance rate near 1.** The adaptation sets the step size and the caller the number of steps. Where their product is near a full period of the posterior (2 pi in the tuned metric), the trajectory returns to its start. On the regression model of the tests, 8 steps gave an effective sample size as low as 6, and 2, 3 and 6 steps none below 300. Check the effective sample size, change `num_integration_steps`, or use [nuts()](../reference/mcmc.nuts.md#blackro.mcmc.nuts).
- **Where a keyword goes with the default adaptation.** `integrator` goes to the adaptation and to the sampler. `num_integration_steps` goes to the adaptation, which returns it. `divergence_threshold` and `build_proposal` reach the sampler only.
- [energy](../reference/blackro.mcmc.KernelState.energy.md) is the energy of the proposal, also when the step is rejected.
