# adaptation.adjusted_mclmc_dynamic_adaptation()

Tune the step size, the preconditioner and the steps of `blackjax.adjusted_mclmc_dynamic`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/adaptation.py#L288-L425)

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
Average number of integration steps per transition that the step size is tuned for, at least 1.1. Just above 1.1 the tuner cannot enlarge the step size much, and the sampler moves slowly: BlackJAX advises 1.2 for the shortest trajectories.

`integrator: Callable[…, Any] = isokinetic_mclachlan`  
Integrator used while tuning. Give the same one to `blackjax.adjusted_mclmc_dynamic`.

`L_proposal_factor: float = jnp.inf`  
Momentum refreshment inside a trajectory while tuning; infinity means none. Give the same one to `blackjax.adjusted_mclmc_dynamic`.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, position, num_steps)` takes the budget of sampler steps as its third argument. In the range that the Notes give, it spends at most the budget, and with one window at least the budget minus three. It returns `step_size`, `inverse_mass_matrix`, `integration_steps_fn` and `integration_steps_params`, the 1-tuple with the average number of integration steps. The second value of `run` is BlackJAX's count of the integration steps that the tuner took.

## Raises

`ValueError`  
If `target_num_integration_steps` is below 1.1, where the step size of BlackJAX's tuner goes to zero, or if the three fractions are all zero.

## Notes

- **The fractions are shares of the budget.** BlackJAX reads its step count as the length of the later sampling run. The wrapper passes the fractions on unchanged and chooses the step count so that the stages together spend the budget. BlackJAX cuts the length of every stage down to a whole number, so some steps of the budget stay unspent: at most three per window, and two more per window when `frac_tune3` is not zero. These bounds hold for fractions that sum to at most 1 and a second stage that is switched off (`frac_tune2=0`) or at least one step long. Outside that range the tuner can spend more than the budget or much less.
- **One sampler step of the tuner can cost many integration steps.** The budget counts transitions. On data that is not standardized the tuner can spend tens of thousands of integration steps per transition: 45,323 against a target of 2 were measured on a regression with a covariate of mean 50. A compiled loop cannot be interrupted, so standardize the data. The second value of `run` is the count of integration steps.
- **The average number of integration steps is the tuned quotient.** BlackJAX's tuner returns a trajectory length `L` and a step size, and the sampler gets `L / step_size`, as in BlackJAX's own example. It is `target_num_integration_steps` up to rounding error.
- **Do not give `integration_steps_fn` to the sampler.** The tuner returns the function it tuned with, so a second one raises `TypeError`.
- **A step size that is NaN or zero is marked.** BlackJAX's tuner can return a step size that is not a number, for example from a start far in the tails in single precision. The sampler then takes no integration step and reports nothing. The wrapper sets the log density of the returned state to NaN in that case, so that every later step reports a divergence.
- **Zero divergences do not prove that the chain moved.** A tiny positive step size or preconditioner is not marked. The chain then stays near its start and reports no divergence, so look at the spread of the draws.
