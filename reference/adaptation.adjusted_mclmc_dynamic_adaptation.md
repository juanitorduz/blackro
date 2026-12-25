# adaptation.adjusted_mclmc_dynamic_adaptation()

Tune the step size, the preconditioner and the steps of `blackjax.adjusted_mclmc_dynamic`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/adaptation.py#L258-L368)

``` python
adaptation.adjusted_mclmc_dynamic_adaptation(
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

The options are those of `blackjax.adjusted_mclmc_find_L_and_step_size`. The sampler draws the number of integration steps at every transition, with BlackJAX's `make_random_trajectory_length_fn(True)`: a uniform draw whose average is `target_num_integration_steps`.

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
Average number of integration steps per transition that the step size is tuned for, at least 1.1. BlackJAX advises 2.0, and 1.2 for the shortest trajectories.

`integrator: Callable[…, Any] = isokinetic_mclachlan`  
Integrator used while tuning. Give the same one to `blackjax.adjusted_mclmc_dynamic`.

`L_proposal_factor: float = jnp.inf`  
Momentum refreshment inside a trajectory while tuning; infinity means none. Give the same one to `blackjax.adjusted_mclmc_dynamic`.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, position, num_steps)` takes a budget of sampler steps, see *Notes*, and returns `step_size`, `inverse_mass_matrix`, `integration_steps_fn` and `integration_steps_params`, the 1-tuple with the average number of integration steps. The second value of `run` is the number of integration steps that the tuner took.

## Raises

`ValueError`  
If `target_num_integration_steps` is below 1.1, where the step size of BlackJAX's tuner goes to zero, or if the three fractions are all zero.

## Notes

The notes of [adjusted_mclmc_adaptation()](../reference/adaptation.adjusted_mclmc_adaptation.md#blackro.adaptation.adjusted_mclmc_adaptation) on the fractions, the data and a failed step size apply. The sampler gets the tuned `L / step_size` unrounded.
