# mcmc.nuts()

Run `blackjax.nuts`, the No-U-Turn sampler, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L542-L626)

``` python
mcmc.nuts(
    model,
    *,
    adaptation="default",
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Literal["default"] | Callable[…, AdaptationAlgorithm] | None = "default"`  
`"default"` for BlackJAX's Stan-style window adaptation, `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation of your own.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Under BlackJAX's names. With the default adaptation: the options of `blackjax.window_adaptation` (`target_acceptance_rate`, `is_mass_matrix_diagonal`, `initial_step_size`, `initial_inverse_mass_matrix`, `imm_shrinkage_to_previous`, `adaptation_info_fn`), and `max_num_doublings`, `divergence_threshold` and `integrator` of `blackjax.nuts`. Otherwise the parameters of `blackjax.nuts`, of which `step_size` and `inverse_mass_matrix` are required with `adaptation=None`.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, for example NumPyro's `target_accept_prob`; if the default adaptation sets it, as `step_size`; or if a required one is missing.

`ValueError`  
If `adaptation` is something else, or `cross_chain=True` with the default adaptation.

## Notes

- **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the step size.
- **Where a keyword goes with the default adaptation.** `integrator` goes to the adaptation and to the sampler, so both use the same one. `max_num_doublings` goes to the adaptation, which returns it. `divergence_threshold` reaches the sampler only: the window adaptation has no place for it and tunes with BlackJAX's default.

## Examples

``` python
mcmc = MCMC(blackro.nuts(model), num_warmup=1_000, num_samples=1_000, num_chains=4)
mcmc.run(random.key(0), x, y, extra_fields=("num_steps", "energy"))
mcmc.print_summary()
idata = arviz.from_numpyro(mcmc)
```

Options of the adaptation and of the sampler in one call:

``` python
kernel = blackro.nuts(
    model, target_acceptance_rate=0.9, is_mass_matrix_diagonal=False, max_num_doublings=8
)
```

Fixed parameters:

``` python
kernel = blackro.nuts(model, adaptation=None, step_size=0.5, inverse_mass_matrix=jnp.ones(3))
```
