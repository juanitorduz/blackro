# mcmc.mclmc()

Run `blackjax.mclmc`, microcanonical Langevin Monte Carlo, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L720-L782)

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

`model: Model`  
NumPyro model.

`adaptation: Literal["default"] | Adaptation | None = "default"`  
`"default"` for [mclmc_adaptation()](../reference/adaptation.mclmc_adaptation.md#blackro.adaptation.mclmc_adaptation), `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: InitStrategy = init_to_uniform`  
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

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, a required one is missing, or the default adaptation sets it.

`ValueError`  
If `adaptation` is something else, or `cross_chain=True` with the default adaptation, or if the default adaptation rejects the value of an option.

## Notes

- `MCMC` must run with `num_warmup > 0` when an adaptation sets the parameters.
- The adaptation is also the burn-in, so standardize the data or start near the mode (`init_strategy=init_to_value(...)`). On unstandardized data the adaptation can collapse. A step size of zero or NaN is reported as a divergence at every draw, and a tiny one is not reported. Check `r_hat` and the effective sample size over several chains.
- With the default adaptation, `integrator` goes to the adaptation and to the sampler. `desired_energy_var_max_ratio` goes to the sampler only, where BlackJAX multiplies it by its own energy variance of 5e-4 and not by the `desired_energy_var` of the call. A step that it rejects repeats the last draw and is not reported as a divergence.
