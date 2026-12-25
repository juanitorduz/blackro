# mcmc.coordinate_slice()

Run `blackjax.coordinate_slice` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1318-L1358)

``` python
mcmc.coordinate_slice(
    model,
    *,
    adaptation=None,
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

The sampler is slice sampling of one coordinate at a time.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Callable[…, AdaptationAlgorithm] | None = None`  
`None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"`.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Parameters of `blackjax.coordinate_slice` under BlackJAX's names: `max_expansions`, `initial_widths`, `interval`, `coordinate_order`, `axis_proposal` and `max_shrinkage`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

A chain can be lost in single precision, as for [slice_sampling()](../reference/mcmc.slice_sampling.md#blackro.mcmc.slice_sampling). A draw whose state has no finite log density is reported as [diverging](../reference/blackro.mcmc.KernelState.diverging.md).
