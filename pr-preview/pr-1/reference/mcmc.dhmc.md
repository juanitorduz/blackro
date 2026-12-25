# mcmc.dhmc()

Run `blackjax.dhmc`, dynamic HMC, with random trajectory lengths, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L932-L971)

``` python
mcmc.dhmc(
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
Parameters of `blackjax.dhmc` under BlackJAX's names: `step_size` and `inverse_mass_matrix` (required), `divergence_threshold`, `integrator`, `next_random_arg_fn`, `integration_steps_fn`, `integration_steps_params` and `build_proposal`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Notes

[chees_adaptation()](../reference/adaptation.chees_adaptation.md#blackro.adaptation.chees_adaptation) tunes this sampler over many chains: pass it as `adaptation` with `cross_chain=True`.
