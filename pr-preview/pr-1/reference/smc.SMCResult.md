# smc.SMCResult

Result of [run](../reference/smc.SMC.md#blackro.smc.SMC.run); every leaf is an array.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/smc.py#L50-L89)

``` python
smc.SMCResult()
```

## Attributes

`samples: dict[str, Array]`  
The sites of the model with one leading axis of `num_particles` equally weighted posterior draws: the constrained latent sites and the deterministic sites. Marked when the run did not converge: a floating-point site is `NaN`, and a site of another type holds the smallest value of its type (`False` for a boolean site).

`log_evidence: Array`  
Estimate of the log evidence of the model; `NaN` when the run did not converge.

`converged: Array`  
Whether the tempering parameter reached 1.

`tempering_param: Array`  
The tempering parameter at which the run stopped.

`num_iterations: Array`  
Number of iterations of the algorithm.

`state: Any`  
The state of the tempering algorithm as BlackJAX left it, unconstrained: a `TemperedSMCState` with `particles` and `weights`, or a `PersistentSMCState` with all iterations. The state of a wrapper is unwrapped.

`parameters: dict[str, Any]`  
The parameters of the inner kernel after the last iteration: `mcmc_parameters` as given, or the parameters that a wrapper tuned.

`info: dict[str, Array]`  
One record per iteration, in arrays of the length of the schedule or of `max_iterations`: `"acceptance_rate"`, the mean acceptance rate of the inner kernel (`NaN` for a kernel that reports none), and `"tempering_param"`. Both are `NaN` after the last iteration.
