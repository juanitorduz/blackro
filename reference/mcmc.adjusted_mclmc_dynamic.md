# mcmc.adjusted_mclmc_dynamic()

Run `blackjax.adjusted_mclmc_dynamic` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L865-L925)

``` python
mcmc.adjusted_mclmc_dynamic(
    model,
    *,
    adaptation="default",
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

The sampler is MCLMC with a Metropolis step and a number of integration steps that is drawn at every transition.

## Parameters

`model: Model`  
NumPyro model.

`adaptation: Literal["default"] | Adaptation | None = "default"`  
`"default"` for [adjusted_mclmc_dynamic_adaptation()](../reference/adaptation.adjusted_mclmc_dynamic_adaptation.md#blackro.adaptation.adjusted_mclmc_dynamic_adaptation), `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation of your own.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Under BlackJAX's names. With the default adaptation: `target`, the acceptance rate to tune for, which is required (BlackJAX's own callers use 0.9); the other options of [adjusted_mclmc_dynamic_adaptation()](../reference/adaptation.adjusted_mclmc_dynamic_adaptation.md#blackro.adaptation.adjusted_mclmc_dynamic_adaptation); and `integrator`, `divergence_threshold`, `L_proposal_factor` and `next_random_arg_fn` of `blackjax.adjusted_mclmc_dynamic`. Otherwise the parameters of `blackjax.adjusted_mclmc_dynamic`, of which `step_size` is required with `adaptation=None`.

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
- Standardize the data and check the effective sample size, as for [adjusted_mclmc()](../reference/mcmc.adjusted_mclmc.md#blackro.mcmc.adjusted_mclmc).
- With the default adaptation, `integrator` and `L_proposal_factor` go to the adaptation and to the sampler. `divergence_threshold` and `next_random_arg_fn` go to the sampler only.
