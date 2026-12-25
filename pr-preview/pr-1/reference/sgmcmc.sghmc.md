# sgmcmc.sghmc()

Run `blackjax.sghmc`, stochastic gradient Hamiltonian Monte Carlo, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/sgmcmc.py#L166-L207)

``` python
sgmcmc.sghmc(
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
NumPyro model that picks its own minibatch, as in [keyed_minibatch()](../reference/sgmcmc.keyed_minibatch.md#blackro.sgmcmc.keyed_minibatch).

`adaptation: Callable[…, AdaptationAlgorithm] | None = None`  
`None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner for this sampler.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
`step_size` (required) and `temperature`, which BlackJAX takes in `step`, and `num_integration_steps`, `alpha` and `beta` of the constructor.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or `step_size` is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function.
