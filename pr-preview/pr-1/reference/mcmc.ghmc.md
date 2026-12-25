# mcmc.ghmc()

Run `blackjax.ghmc`, generalized HMC, with persistent momentum, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1015-L1054)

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
Parameters of `blackjax.ghmc` under BlackJAX's names: `step_size`, `momentum_inverse_scale`, `alpha` and `delta` (required), `divergence_threshold` and `noise_fn`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

`blackjax.meads_adaptation` tunes this sampler over many chains: pass it as `adaptation` with `cross_chain=True`, as the examples of [BlackJAXKernel](../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel) show.
