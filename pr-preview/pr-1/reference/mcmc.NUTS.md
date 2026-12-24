# mcmc.NUTS

BlackJAX NUTS with Stan-style window adaptation.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L436-L485)

``` python
mcmc.NUTS(
    model,
    *,
    target_acceptance_rate=0.8,
    is_mass_matrix_diagonal=True,
    max_num_doublings=10,
    init_strategy=init_to_uniform,
)
```

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`target_acceptance_rate: float = 0.8`  
NumPyro calls this `target_accept_prob`.

`is_mass_matrix_diagonal: bool = True`  
`False` adapts a full mass matrix. NumPyro calls the opposite `dense_mass`.

`max_num_doublings: int = 10`  
NumPyro calls this `max_tree_depth`.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

## Notes

`MCMC` must run with `num_warmup > 0`. For fixed parameters use `BlackJAXKernel(model, blackjax.nuts, step_size=..., inverse_mass_matrix=...)`.

## Examples

``` python
mcmc = MCMC(NUTS(model), num_warmup=1_000, num_samples=1_000, num_chains=4)
mcmc.run(random.key(0), x, y, extra_fields=("num_steps", "energy"))
mcmc.print_summary()
idata = arviz.from_numpyro(mcmc)
```
