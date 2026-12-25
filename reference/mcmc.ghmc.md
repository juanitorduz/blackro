# mcmc.ghmc()

Run `blackjax.ghmc`, generalized HMC, with persistent momentum, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L1109-L1155)

``` python
mcmc.ghmc(
    model,
    *,
    adaptation=None,
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

## Parameters

`model: Model`  
NumPyro model.

`adaptation: Adaptation | None = None`  
`None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"`.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Parameters of `blackjax.ghmc` under BlackJAX's names: `step_size`, `momentum_inverse_scale`, `alpha` and `delta` (required), `divergence_threshold` and `noise_fn`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or a required one is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function.

## Notes

`blackjax.meads_adaptation` tunes this sampler over many chains. Pass it as `adaptation` with `cross_chain=True`, as in the examples of [BlackJAXKernel](../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel).
