# mcmc.adjusted_mclmc()

Run `blackjax.adjusted_mclmc`, MCLMC with a Metropolis step, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L785-L862)

``` python
mcmc.adjusted_mclmc(
    model,
    *,
    adaptation="default",
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

The sampler takes a fixed number of integration steps per transition, and the accept/reject step removes the bias of [mclmc()](../reference/mcmc.mclmc.md#blackro.mcmc.mclmc).

## Parameters

`model: Model`  
NumPyro model.

`adaptation: Literal["default"] | Adaptation | None = "default"`  
`"default"` for [adjusted_mclmc_adaptation()](../reference/adaptation.adjusted_mclmc_adaptation.md#blackro.adaptation.adjusted_mclmc_adaptation), `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation of your own.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Under BlackJAX's names. With the default adaptation: `target`, the acceptance rate to tune for, which is required (BlackJAX's own callers use 0.9); the other options of [adjusted_mclmc_adaptation()](../reference/adaptation.adjusted_mclmc_adaptation.md#blackro.adaptation.adjusted_mclmc_adaptation), such as `target_num_integration_steps`; and `integrator`, `divergence_threshold` and `L_proposal_factor` of `blackjax.adjusted_mclmc`. Otherwise the parameters of `blackjax.adjusted_mclmc`, of which `step_size` and `integration_steps_params`, for example `(3,)`, are required with `adaptation=None`.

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
- Standardize the data. Without it, the adaptation can take tens of thousands of integration steps per transition, and a compiled loop cannot be interrupted.
- A failed adaptation is reported as a divergence at every draw when its step size is zero or NaN. A tiny step size is not reported, so check `r_hat` and the effective sample size over several chains.
- With the default adaptation, `integrator` and `L_proposal_factor` go to the adaptation and to the sampler, and `divergence_threshold` goes to the sampler only.
- `target_num_integration_steps` must be a whole number for this sampler. For another value use [adjusted_mclmc_dynamic()](../reference/mcmc.adjusted_mclmc_dynamic.md#blackro.mcmc.adjusted_mclmc_dynamic).

## Examples

``` python
kernel = blackro.adjusted_mclmc(model, target=0.9, target_num_integration_steps=3)
mcmc = MCMC(kernel, num_warmup=1_000, num_samples=1_000)
mcmc.run(random.key(0), x, y)
```
