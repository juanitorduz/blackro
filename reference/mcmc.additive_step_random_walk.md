# mcmc.additive_step_random_walk()

Run `blackjax.additive_step_random_walk` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L1329-L1371)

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
Parameters of `blackjax.additive_step_random_walk` under BlackJAX's names: `random_step` (required), for example `blackjax.mcmc.random_walk.normal(sigma)`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or a required one is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function.
