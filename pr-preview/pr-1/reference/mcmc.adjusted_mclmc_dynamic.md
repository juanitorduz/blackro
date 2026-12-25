# mcmc.adjusted_mclmc_dynamic()

Run `blackjax.adjusted_mclmc_dynamic` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L838-L892)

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

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Literal["default"] | Callable[…, AdaptationAlgorithm] | None = "default"`  
`"default"` for [adjusted_mclmc_dynamic_adaptation()](../reference/adaptation.adjusted_mclmc_dynamic_adaptation.md#blackro.adaptation.adjusted_mclmc_dynamic_adaptation), `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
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

## Notes

- **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the parameters.
- **Standardize the data, and check that the chain moved,** as for [adjusted_mclmc()](../reference/mcmc.adjusted_mclmc.md#blackro.mcmc.adjusted_mclmc).
- **Where a keyword goes with the default adaptation.** `integrator` and `L_proposal_factor` go to the adaptation and to the sampler. The adaptation sets how the number of integration steps is drawn, so `integration_steps_fn` and `integration_steps_params` cannot be given. `divergence_threshold` and `next_random_arg_fn` reach the sampler only.
