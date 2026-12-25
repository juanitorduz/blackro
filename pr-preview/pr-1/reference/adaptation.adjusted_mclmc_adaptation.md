# adaptation.adjusted_mclmc_adaptation()

Tune the step size, the preconditioner and the number of steps of `blackjax.adjusted_mclmc`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/adaptation.py#L142-L285)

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

`params: MCLMCAdaptationState | None = None`  
Step size and preconditioner that the tuner starts from. BlackJAX replaces its `L` with `target_num_integration_steps` times its step size. `None` is BlackJAX's default start.

`max: str = "avg"`  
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
Its `run(rng_key, position, num_steps)` takes the budget of sampler steps as its third argument. In the range that the Notes give, it spends at most the budget, and with one window at least the budget minus three. It returns `step_size`, `inverse_mass_matrix` and `integration_steps_params`, the 1-tuple with the number of integration steps. The second value of `run` is BlackJAX's count of the integration steps that the tuner took.

## Raises

`ValueError`  
If `target_num_integration_steps` is not a whole number or is below 2, or if the three fractions are all zero.

## Notes

- **The fractions are shares of the budget.** BlackJAX reads its step count as the length of the later sampling run. The wrapper passes the fractions on unchanged and chooses the step count so that the stages together spend the budget. BlackJAX cuts the length of every stage down to a whole number, so some steps of the budget stay unspent: at most three per window, and two more per window when `frac_tune3` is not zero. These bounds hold for fractions that sum to at most 1 and a second stage that is switched off (`frac_tune2=0`) or at least one step long. Outside that range the tuner can spend more than the budget or much less.
- **One sampler step of the tuner can cost many integration steps.** The budget counts transitions. On data that is not standardized the tuner can spend tens of thousands of integration steps per transition: 45,323 against a target of 2 were measured on a regression with a covariate of mean 50. A compiled loop cannot be interrupted, so standardize the data. The second value of `run` is the count of integration steps.
- **The number of integration steps is the tuned quotient.** BlackJAX's tuner returns a trajectory length `L` and a step size, and `L / step_size` is `target_num_integration_steps` up to rounding error. The sampler gets that quotient rounded to the nearest integer. A target that is not a whole number would be rounded up or down depending on the rounding error, so it raises.
- **Do not give `num_integration_steps` to the sampler.** The tuner sets the number of steps through `integration_steps_params`, and BlackJAX deprecates the other name.
- **A step size that is NaN or zero is marked.** BlackJAX's tuner can return a step size that is not a number, for example from a start far in the tails in single precision. The sampler then takes no integration step and reports nothing. The wrapper sets the log density of the returned state to NaN in that case, so that every later step reports a divergence.
- **Zero divergences do not prove that the chain moved.** A tiny positive step size or preconditioner is not marked. The chain then stays near its start and reports no divergence, so look at the spread of the draws.
