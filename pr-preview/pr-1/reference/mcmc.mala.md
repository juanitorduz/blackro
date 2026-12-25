# mcmc.mala()

Run `blackjax.mala`, the Metropolis-adjusted Langevin algorithm, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1057-L1089)

``` python
mcmc.mala(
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
Parameters of `blackjax.mala` under BlackJAX's names: `step_size` (required).

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.
