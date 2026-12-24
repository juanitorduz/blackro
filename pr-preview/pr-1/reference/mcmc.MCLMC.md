# mcmc.MCLMC

BlackJAX microcanonical Langevin Monte Carlo with its own adaptation.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L477-L511)

``` python
mcmc.MCLMC(
    model,
    *,
    desired_energy_var=0.0005,
    init_strategy=init_to_uniform,
)
```

MCLMC has no accept/reject step, so its draws carry a small bias that `desired_energy_var` controls. It needs at least two latent dimensions.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`desired_energy_var: float = 0.0005`  
Energy variance per dimension that the adaptation aims for.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

## Notes

- `MCMC` must run with `num_warmup > 0`.
- **The adaptation is also the burn-in.** Standardize the data or start near the mode (`init_strategy=init_to_value(...)`). On unstandardized data the adaptation can collapse: every draw is then reported as divergent.
- **Zero divergences do not mean that the chain converged.** With a short `num_warmup`, or with posterior scales that differ by orders of magnitude, the draws can be wrong while no step fails. Check `r_hat` and the effective sample size over several chains.
