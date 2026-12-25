# adaptation.adjusted_mclmc_adaptation()

Tune the step size, the preconditioner and the number of steps of `blackjax.adjusted_mclmc`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/adaptation.py#L137-L268)

``` python
adaptation.adjusted_mclmc_adaptation(
    logdensity_fn,
    *,
    target,
    frac_tune1=0.1,
    frac_tune2=0.1,
    frac_tune3=0.0,
    diagonal_preconditioning=True,
    max="avg",
    num_windows=1,
    tuning_factor=1.3,
    target_num_integration_steps=2.0,
    integrator=isokinetic_mclachlan,
    divergence_threshold=1000,
    L_proposal_factor=jnp.inf,
)
```

The options are those of `blackjax.adjusted_mclmc_find_L_and_step_size`. This wrapper is for the sampler with a fixed number of integration steps per transition. For `blackjax.adjusted_mclmc_dynamic`, which draws that number at every transition, use [adjusted_mclmc_dynamic_adaptation()](../reference/adaptation.adjusted_mclmc_dynamic_adaptation.md#blackro.adaptation.adjusted_mclmc_dynamic_adaptation).

## Parameters

`logdensity_fn: Callable[…, Array]`  
Log density over the unconstrained position.

`target: float`  
Acceptance rate that the step size aims for. BlackJAX has no default; its own callers use 0.9.

`frac_tune1: float = 0.1`  
Share of the stage that tunes the step size. It runs twice when the second stage is not empty.

`frac_tune2: float = 0.1`  
Share of the stage that estimates the variances for the preconditioner.

`frac_tune3: float = 0.0`  
Share of the stage that sets the trajectory length from the autocorrelation of the chain. When it is not zero, the first stage runs once more after it.

`diagonal_preconditioning: bool = True`  
Tune a diagonal preconditioner. With `False` the tuner returns ones.

`max: str = "avg"`  
`"avg"` or `"max"`: scale the trajectory length with the average or with the largest variance. BlackJAX advises the average.

`num_windows: int = 1`  
Number of times the first two stages are repeated. The fractions are divided by it.

`tuning_factor: float = 1.3`  
Factor on the trajectory length that the second stage estimates.

`target_num_integration_steps: float = 2.0`  
Number of integration steps per transition that the step size is tuned for. It must be a whole number, and at least 2.

`integrator: Callable[…, Any] = isokinetic_mclachlan`  
Integrator used while tuning. Give the same one to `blackjax.adjusted_mclmc`.

`divergence_threshold: float = 1000`  
Energy difference above which a transition counts as divergent while tuning. Give the same one to `blackjax.adjusted_mclmc`.

`L_proposal_factor: float = jnp.inf`  
Momentum refreshment inside a trajectory while tuning; infinity means none. Give the same one to `blackjax.adjusted_mclmc`.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, position, num_steps)` spends at most [num_steps](../reference/blackro.mcmc.KernelState.num_steps.md) sampler steps, and with one window at least [num_steps](../reference/blackro.mcmc.KernelState.num_steps.md) minus three. It returns `step_size`, `inverse_mass_matrix` and `integration_steps_params`, the 1-tuple with the number of integration steps. The second value of `run` is BlackJAX's count of the integration steps that the tuner took.

## Raises

`ValueError`  
If `target_num_integration_steps` is not a whole number or is below 2, or if the three fractions are all zero.

## Notes

- **The fractions are shares of the budget.** BlackJAX reads its step count as the length of the later sampling run. The wrapper passes the fractions on unchanged and chooses the step count so that the stages together spend the budget. BlackJAX cuts the length of every stage down to a whole number, so some steps of the budget stay unspent: at most three per window, and two more per window when `frac_tune3` is not zero.
- **The number of integration steps is the tuned quotient.** BlackJAX's tuner returns a trajectory length `L` and a step size, and `L / step_size` is `target_num_integration_steps` up to rounding error. The sampler gets that quotient rounded to the nearest integer. A target that is not a whole number would be rounded up or down depending on the rounding error, so it raises.
- **Do not give `num_integration_steps` to the sampler.** The tuner sets the number of steps through `integration_steps_params`, and BlackJAX deprecates the other name.
- **A failed tuning is NaN.** BlackJAX's tuner can return a step size that is not a number, for example from a start far in the tails in single precision. The sampler then takes no integration step and reports nothing. The wrapper sets the log density of the returned state to NaN in that case, so that every later step reports a divergence instead of a chain that silently never moves.
