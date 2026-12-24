# adaptation.mclmc_adaptation()

Tune `L`, the step size and the diagonal preconditioner of `blackjax.mclmc`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/adaptation.py#L22-L72)

``` python
adaptation.mclmc_adaptation(
    logdensity_fn,
    *,
    desired_energy_var=0.0005,
    integrator=isokinetic_mclachlan,
)
```

## Parameters

`logdensity_fn: Callable[…, Array]`  
Log density over the unconstrained position.

`desired_energy_var: float = 0.0005`  
Energy variance per dimension that the tuner aims for. Lower means less bias and smaller steps.

`integrator: Callable[…, Any] = isokinetic_mclachlan`  
Integrator used while tuning. Give the same one to `blackjax.mclmc`.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, position, num_steps)` spends [num_steps](../reference/blackro.mcmc.KernelState.num_steps.md) sampler steps, to within two steps.

## Notes

BlackJAX's tuner can collapse to a step size of zero, for example from a start far in the tails in single precision, and it leaves that check to the caller. A collapsed step size is returned as NaN here, so that every later step reports a failure instead of a chain that silently never moves.
