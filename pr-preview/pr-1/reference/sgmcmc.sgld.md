# sgmcmc.sgld()

Run `blackjax.sgld`, stochastic gradient Langevin dynamics, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/sgmcmc.py#L111-L163)

``` python
sgmcmc.sgld(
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
`step_size` (required) and `temperature`, which BlackJAX takes in `step`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or `step_size` is missing.

`ValueError`  
If `adaptation` is neither `None` nor a function.

## Notes

The limits are those of [keyed_minibatch()](../reference/sgmcmc.keyed_minibatch.md#blackro.sgmcmc.keyed_minibatch): a constant step size widens the draws, and the chain needs a start near the mode.

## Examples

``` python
mcmc = MCMC(blackro.sgld(model, step_size=1e-5), num_warmup=2_000, num_samples=20_000)
mcmc.run(random.key(0), x, y, init_params=near_the_mode)
```
