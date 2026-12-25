# adaptation.mclmc_adaptation()

Tune `L`, the step size and the diagonal preconditioner of `blackjax.mclmc`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/adaptation.py#L33-L139)

``` python
adaptation.mclmc_adaptation(
    logdensity_fn,
    *,
    frac_tune1=0.1,
    frac_tune2=0.1,
    frac_tune3=0.1,
    desired_energy_var=0.0005,
    trust_in_estimate=1.5,
    num_effective_samples=150,
    diagonal_preconditioning=True,
    params=None,
    l_factor=0.4,
    integrator=isokinetic_mclachlan,
)
```

The options are those of `blackjax.mclmc_find_L_and_step_size`, which tunes in three stages: the step size, then the preconditioner, then `L`.

## Parameters

`logdensity_fn: Callable[…, Array]`  
Log density over the unconstrained position.

`frac_tune1: float = 0.1`  
Share of the first stage, which tunes the step size.

`frac_tune2: float = 0.1`  
Share of the second stage, which estimates the variances for `L` and for the preconditioner.

`frac_tune3: float = 0.1`  
Share of the third stage, which sets `L` from the autocorrelation of the chain.

`desired_energy_var: float = 0.0005`  
Energy variance per dimension that the tuner aims for. Lower means less bias and smaller steps.

`trust_in_estimate: float = 1.5`  
How much the step size update trusts one estimate of the energy error.

`num_effective_samples: float = 150`  
Number of recent steps that the running averages of the first two stages remember.

`diagonal_preconditioning: bool = True`  
Tune a diagonal preconditioner. With `False` the tuner returns ones.

`params: MCLMCAdaptationState | None = None`  
`L`, step size and preconditioner that the tuner starts from. `None` is BlackJAX's default start.

`l_factor: float = 0.4`  
Factor between the autocorrelation length of the third stage and `L`.

`integrator: Callable[…, Any] = isokinetic_mclachlan`  
Integrator used while tuning. Give the same one to `blackjax.mclmc`.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, position, num_steps)` takes the budget of sampler steps as its third argument. It spends the budget to within two steps when the fractions sum to at most 1, and returns `L`, `step_size` and `inverse_mass_matrix`.

## Raises

`ValueError`  
If the three fractions are all zero.

## Notes

- **The fractions are shares of the budget.** BlackJAX reads its step count as the length of the later sampling run and spends the three fractions of it, and a third of the second one again for the preconditioner. The wrapper passes the fractions on unchanged and chooses the step count so that the stages together spend the budget. For fractions that sum to at most 1, only the ratios between them matter. With a larger sum BlackJAX's rounding of the stage lengths can spend more than two steps above the budget.
- **A step size of exactly zero is returned as NaN.** BlackJAX's tuner can collapse to a step size of zero, for example from a start far in the tails in single precision, and it leaves that check to the caller. The wrapper returns a step size that is zero or NaN as NaN, so that every later step reports a failure.
- **Zero divergences do not prove that the chain moved.** A tiny positive step size is not marked. The chain then stays near its start and reports no failure, so look at the spread of the draws.
