# mcmc.slice_sampling()

Run `blackjax.slice_sampling`, hit-and-run slice sampling, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1271-L1315)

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
Parameters of `blackjax.slice_sampling` under BlackJAX's names: `proposal_generator`, `width`, `interval`, `max_expansions` and `max_shrinkage`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

- The sampler needs no gradient. On a model that JAX cannot differentiate in reverse mode, pass `validate_grad=False`.
- **A chain can be lost in single precision.** In one run of 20,000 draws the log density of the state became minus infinity at draw 18,862 and the chain never came back; the same key in double precision was fine. A draw whose state has no finite log density is reported as [diverging](../reference/blackro.mcmc.KernelState.diverging.md): 15 of the 1,138 draws after the loss were.
- **A negative `width` did not return in 90 seconds:** BlackJAX does not check it, and a compiled loop cannot be interrupted.
