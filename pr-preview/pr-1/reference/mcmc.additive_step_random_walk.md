# mcmc.additive_step_random_walk()

Run `blackjax.additive_step_random_walk` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1200-L1235)

``` python
mcmc.additive_step_random_walk(
    model,
    *,
    adaptation=None,
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

The sampler is random walk Metropolis with an additive step.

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
Parameters of `blackjax.additive_step_random_walk` under BlackJAX's names: `random_step` (required), for example `blackjax.mcmc.random_walk.normal(sigma)`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.
