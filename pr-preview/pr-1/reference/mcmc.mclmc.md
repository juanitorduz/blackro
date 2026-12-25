# mcmc.mclmc()

Run `blackjax.mclmc`, microcanonical Langevin Monte Carlo, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L701-L760)

``` python
mcmc.mclmc(
    model,
    *,
    adaptation="default",
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

MCLMC has no accept/reject step, so its draws carry a small bias that `desired_energy_var` controls. It needs at least two latent dimensions.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Literal["default"] | Callable[…, AdaptationAlgorithm] | None = "default"`  
`"default"` for [mclmc_adaptation()](../reference/adaptation.mclmc_adaptation.md#blackro.adaptation.mclmc_adaptation), `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation of your own.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Under BlackJAX's names. With the default adaptation: the options of [mclmc_adaptation()](../reference/adaptation.mclmc_adaptation.md#blackro.adaptation.mclmc_adaptation), such as `desired_energy_var`, and `integrator` and `desired_energy_var_max_ratio` of `blackjax.mclmc`. Otherwise the parameters of `blackjax.mclmc`, of which `L` and `step_size` are required with `adaptation=None`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

- **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the parameters.
- **The adaptation is also the burn-in.** Standardize the data or start near the mode (`init_strategy=init_to_value(...)`). On unstandardized data the adaptation can collapse. A step size of exactly zero or NaN is reported as a divergence at every draw. A tiny positive step size is not: in double precision a chain stood still at a step size of 1e-15 with no divergence.
- **Zero divergences do not mean that the chain moved or converged.** With a short `num_warmup`, or with posterior scales that differ by orders of magnitude, the draws can be wrong while no step fails. Check `r_hat` and the effective sample size over several chains.
- **Where a keyword goes with the default adaptation.** `integrator` goes to the adaptation and to the sampler. `desired_energy_var_max_ratio` reaches the sampler only, and BlackJAX measures it against its own energy variance of 5e-4, not against the `desired_energy_var` of the same call: with a ratio of 4 the sampler rejected 4% of the steps at a `desired_energy_var` of 5e-4 and 48% at 5e-2, and reported no divergence.
