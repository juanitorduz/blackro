# adaptation.chees_adaptation()

Tune the step size and the trajectory length of `blackjax.dhmc` with ChEES, on all chains.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/adaptation.py#L371-L472)

``` python
adaptation.chees_adaptation(
    logdensity_fn,
    *,
    num_chains,
    step_size,
    optim,
    jitter_amount=1.0,
    target_acceptance_rate=0.651,
    decay_rate=0.5,
    max_leapfrog_steps=1000,
    adaptation_info_fn=return_all_adapt_info,
    mass_matrix_estimation=None,
    mass_matrix_window_fraction=0.5,
    max_sampling_steps=1000,
)
```

The options are those of `blackjax.chees_adaptation` and of its `run`. ChEES tunes one step size and one trajectory length for all chains, so the kernel needs `cross_chain=True` and `MCMC` needs `chain_method="vectorized"`.

## Parameters

`logdensity_fn: LogDensityFn`  
Log density over the unconstrained position.

`num_chains: int`  
Number of chains. It must be `num_chains` of `MCMC`.

`step_size: float`  
Step size that the tuning starts from. BlackJAX has no default; its own test uses 0.1.

`optim: GradientTransformation`  
Optax optimizer of the trajectory length, for example `optax.adam(0.02)`. BlackJAX has no default.

`jitter_amount: float = 1.0`  
Share of the trajectory length that is jittered: 1.0 draws the length between zero and the tuned one, 0.0 keeps it fixed.

`target_acceptance_rate: float = 0.651`  
Harmonic mean of the acceptance rates of the chains that the step size aims for.

`decay_rate: float = 0.5`  
Weight of the old steps in the moving averages of the step size and the trajectory length: 0.0 keeps only the last step, and 1.0 weights all steps equally.

`max_leapfrog_steps: int = 1000`  
Largest number of integration steps of one transition while tuning.

`adaptation_info_fn: Callable[…, Any] = return_all_adapt_info`  
Selects what `run` keeps of every tuning step in its second return value.

`mass_matrix_estimation: Literal["diagonal"] | None = None`  
`None` tunes with a unit mass matrix. `"diagonal"` estimates a diagonal one from all chains.

`mass_matrix_window_fraction: float = 0.5`  
Last share of the tuning steps that the mass matrix is estimated on.

`max_sampling_steps: int = 1000`  
Number of sampling steps after which the jitter sequence repeats. Set it to `num_samples` of `MCMC` when that is larger.

## Returns

`AdaptationAlgorithm`  
Its `run(rng_key, positions, num_steps)` takes the positions of all chains, with `num_chains` as the leading axis of every array, and a budget of sampler steps per chain. It returns `step_size`, `inverse_mass_matrix`, `integration_steps_params` and the two functions that draw the trajectory length, `next_random_arg_fn` and `integration_steps_fn`.

## Raises

`ValueError`  
If BlackJAX rejects the value of an option, for example of `mass_matrix_estimation`.

## Notes

- Start the chains near the posterior, at points that differ (`init_params` of `MCMC.run`). All chains share one step size, and a chain that starts far out can stay at its start. Such a chain reports every draw as divergent.
- BlackJAX's `jitter_generator` is not available, because the function that the tuner returns for it cannot leave the compiled adaptation.
