# mcmc.slice_sampling()

Run `blackjax.slice_sampling`, hit-and-run slice sampling, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.3.0/blackro/mcmc.py#L1394-L1443)

``` python
mcmc.slice_sampling(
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
Parameters of `blackjax.slice_sampling` under BlackJAX's names: `proposal_generator`, `width`, `interval`, `max_expansions` and `max_shrinkage`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or a required one is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function.

## Notes

- The sampler needs no gradient. On a model that JAX cannot differentiate in reverse mode, pass `validate_grad=False`.
- In single precision a chain can get stuck at a point without a finite log density. Some of its later draws are then reported as [diverging](../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.diverging).
- `width` must be positive. BlackJAX does not check it, and a negative value can loop without end.
