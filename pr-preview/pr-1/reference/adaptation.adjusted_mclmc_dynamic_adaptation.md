# adaptation.adjusted_mclmc_dynamic_adaptation()

Tune the step size, the preconditioner and the steps of `blackjax.adjusted_mclmc_dynamic`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/adaptation.py#L271-L396)

``` python
adaptation.adjusted_mclmc_dynamic_adaptation(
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

`max: str = "avg"`  
`"avg"` or `"max"`: scale the trajectory length with the average or with the largest variance. BlackJAX advises the average.

`num_windows: int = 1`  
Number of times the first two stages are repeated. The fractions are divided by it.

`tuning_factor: float = 1.3`  
Factor on the trajectory length that the second stage estimates.

`target_num_integration_steps: float = 2.0`  
Average number of integration steps per transition that the step size is tuned for, at least 1.1. Just above 1.1 the tuner cannot enlarge the step size much, and the sampler moves slowly: BlackJAX advises 1.2 for the shortest trajectories.

`integrator: Callable[…, Any] = isokinetic_mclachlan`  
Integrator used while tuning. Give the same one to `blackjax.adjusted_mclmc_dynamic`.

`divergence_threshold: float = 1000`  
Energy difference above which a transition counts as divergent while tuning. Give the same one to `blackjax.adjusted_mclmc_dynamic`.

`L_proposal_factor: float = jnp.inf`  
Momentum refreshment inside a trajectory while tuning; infinity means none. Give the same one to `blackjax.adjusted_mclmc_dynamic`.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, position, num_steps)` spends at most [num_steps](../reference/blackro.mcmc.KernelState.num_steps.md) sampler steps, and with one window at least [num_steps](../reference/blackro.mcmc.KernelState.num_steps.md) minus three. It returns `step_size`, `inverse_mass_matrix`, `integration_steps_fn` and `integration_steps_params`, the 1-tuple with the average number of integration steps. The second value of `run` is BlackJAX's count of the integration steps that the tuner took.

## Raises

`ValueError`  
If `target_num_integration_steps` is below 1.1, where the step size of BlackJAX's tuner goes to zero, or if the three fractions are all zero.

## Notes

- **The fractions are shares of the budget.** BlackJAX reads its step count as the length of the later sampling run. The wrapper passes the fractions on unchanged and chooses the step count so that the stages together spend the budget. BlackJAX cuts the length of every stage down to a whole number, so some steps of the budget stay unspent: at most three per window, and two more per window when `frac_tune3` is not zero.
- **The average number of integration steps is the tuned quotient.** BlackJAX's tuner returns a trajectory length `L` and a step size, and the sampler gets `L / step_size`, as in BlackJAX's own example. It is `target_num_integration_steps` up to rounding error.
- **Do not give `integration_steps_fn` to the sampler.** The tuner returns the function it tuned with, so a second one raises `TypeError`.
- **A failed tuning is NaN.** BlackJAX's tuner can return a step size that is not a number, for example from a start far in the tails in single precision. The sampler then takes no integration step and reports nothing. The wrapper sets the log density of the returned state to NaN in that case, so that every later step reports a divergence instead of a chain that silently never moves.
