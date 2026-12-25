# mcmc.adjusted_mclmc()

Run `blackjax.adjusted_mclmc`, MCLMC with a Metropolis step, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L763-L835)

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

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Literal["default"] | Callable[…, AdaptationAlgorithm] | None = "default"`  
`"default"` for [adjusted_mclmc_adaptation()](../reference/adaptation.adjusted_mclmc_adaptation.md#blackro.adaptation.adjusted_mclmc_adaptation), `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation of your own.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Under BlackJAX's names. With the default adaptation: `target`, the acceptance rate to tune for, which is required (BlackJAX's own callers use 0.9); the other options of [adjusted_mclmc_adaptation()](../reference/adaptation.adjusted_mclmc_adaptation.md#blackro.adaptation.adjusted_mclmc_adaptation), such as `target_num_integration_steps`; and `integrator`, `divergence_threshold` and `L_proposal_factor` of `blackjax.adjusted_mclmc`. Otherwise the parameters of `blackjax.adjusted_mclmc`, of which `step_size` is required with `adaptation=None`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

- **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the parameters.
- **Standardize the data.** On a regression whose covariate had mean 50, the adaptation spent 45,323 integration steps per transition where the target was 2, and a compiled loop cannot be interrupted.
- **Zero divergences do not mean that the chain moved.** A failed adaptation is reported as a divergence at every draw only when its step size is zero or NaN. With 10 warmup steps some chains kept one value for the whole run with no divergence. Check `r_hat` and the effective sample size over several chains.
- **Where a keyword goes with the default adaptation.** `integrator` and `L_proposal_factor` go to the adaptation and to the sampler, so both run the same kernel. `divergence_threshold` reaches the sampler only: BlackJAX's tuner does not read the flag. The adaptation sets the number of integration steps, so `integration_steps_params` and `num_integration_steps` cannot be given.
- **`target_num_integration_steps` must be a whole number** for this sampler. For another value use [adjusted_mclmc_dynamic()](../reference/mcmc.adjusted_mclmc_dynamic.md#blackro.mcmc.adjusted_mclmc_dynamic).

## Examples

``` python
kernel = blackro.adjusted_mclmc(model, target=0.9, target_num_integration_steps=3)
mcmc = MCMC(kernel, num_warmup=1_000, num_samples=1_000)
mcmc.run(random.key(0), x, y)
```
