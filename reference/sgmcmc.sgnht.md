# sgmcmc.sgnht()

Run `blackjax.sgnht`, the stochastic gradient Nosé-Hoover thermostat, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/sgmcmc.py#L209-L251)

``` python
sgmcmc.sgnht(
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
NumPyro model that picks its own minibatch, as in [keyed_minibatch()](../reference/sgmcmc.keyed_minibatch.md#blackro.sgmcmc.keyed_minibatch).

`adaptation: Adaptation | None = None`  
`None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner for this sampler.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
`step_size` (required) and `temperature`, which BlackJAX takes in `step`; `init_xi`, which it takes when it builds its first state; and `alpha` and `beta` of the constructor.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or `step_size` is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function.
