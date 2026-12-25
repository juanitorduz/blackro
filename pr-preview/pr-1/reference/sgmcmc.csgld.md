# sgmcmc.csgld()

Run `blackjax.csgld`, contour stochastic gradient Langevin dynamics, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/sgmcmc.py#L255-L305)

``` python
sgmcmc.csgld(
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
`step_size_diff` and `step_size_stoch` (both required) and `temperature`, which BlackJAX takes in `step`, and `zeta`, `num_partitions`, `energy_gap` and `min_energy` of the constructor.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or a step size is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function.

## Notes

- **With `zeta > 0`, BlackJAX's default, the draws are not posterior draws.** The sampler flattens the density on purpose, and `MCMC` has no place for the weights that correct it. Pass `zeta=0.0` for posterior draws.
- **The partition of the energy must fit the model.** `min_energy` and `energy_gap` are on the scale of minus the log density, which grows with the number of rows.
