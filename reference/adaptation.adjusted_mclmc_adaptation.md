# adaptation.adjusted_mclmc_adaptation()

Tune the step size, the preconditioner and the number of steps of `blackjax.adjusted_mclmc`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/adaptation.py#L132-L255)

``` python
adaptation.adjusted_mclmc_adaptation(
    logdensity_fn,
    *,
    target,
    frac_tune1=0.1,
    frac_tune2=0.1,
    frac_tune3=0.0,
    diagonal_preconditioning=True,
    params=None,
    max="avg",
    num_windows=1,
    tuning_factor=1.3,
    target_num_integration_steps=2.0,
    integrator=isokinetic_mclachlan,
    L_proposal_factor=jnp.inf,
)
```

The options are those of `blackjax.adjusted_mclmc_find_L_and_step_size`. The sampler takes a fixed number of integration steps per transition. For `blackjax.adjusted_mclmc_dynamic` use [adjusted_mclmc_dynamic_adaptation()](../reference/adaptation.adjusted_mclmc_dynamic_adaptation.md#blackro.adaptation.adjusted_mclmc_dynamic_adaptation).

## Parameters

`logdensity_fn: LogDensityFn`  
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

`params: MCLMCAdaptationState | None = None`  
Step size and preconditioner that the tuner starts from. BlackJAX replaces its `L` with `target_num_integration_steps` times its step size. `None` is BlackJAX's default start.

`max: Literal["avg", "max"] = "avg"`  
`"avg"` or `"max"`: scale the trajectory length with the average or with the largest variance. BlackJAX advises the average.

`num_windows: int = 1`  
Number of times the three stages are repeated. The fractions are divided by it.

`tuning_factor: float = 1.3`  
Factor on the trajectory length that the second stage estimates.

`target_num_integration_steps: float = 2.0`  
Number of integration steps per transition that the step size is tuned for. It must be a whole number, and at least 2.

`integrator: Callable[…, Any] = isokinetic_mclachlan`  
Integrator used while tuning. Give the same one to `blackjax.adjusted_mclmc`.

`L_proposal_factor: float = jnp.inf`  
Momentum refreshment inside a trajectory while tuning; infinity means none. Give the same one to `blackjax.adjusted_mclmc`.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, position, num_steps)` takes a budget of sampler steps, see *Notes*, and returns `step_size`, `inverse_mass_matrix` and `integration_steps_params`, the 1-tuple with the number of integration steps. The second value of `run` is the number of integration steps that the tuner took.

## Raises

`ValueError`  
If `target_num_integration_steps` is not a whole number or is below 2, or if the three fractions are all zero.

## Notes

- The fractions are relative shares of the budget. BlackJAX rounds the length of every stage down, so a few steps stay unspent: at most three per window, and two more per window when `frac_tune3` is not zero. This holds for fractions that sum to at most 1 and a second stage that is off (`frac_tune2=0`) or at least one step long.
- Standardize the data. One sampler step can cost tens of thousands of integration steps on unstandardized data, and a compiled loop cannot be interrupted.
- The sampler gets the tuned `L / step_size`, rounded to the nearest integer, as the number of integration steps. It equals `target_num_integration_steps`.
- When the tuned step size is zero or NaN, the wrapper sets the log density of the returned state to NaN, so that every later step reports a divergence. A tiny positive step size is not marked, so check the effective sample size.
