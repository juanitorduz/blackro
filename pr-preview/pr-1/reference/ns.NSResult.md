# ns.NSResult

Result of [run](../reference/ns.NS.md#blackro.ns.NS.run); every leaf is an array.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/ns.py#L63-L106)

``` python
ns.NSResult()
```

## Attributes

`samples: dict[str, Array]`  
The sites of the model with one leading axis of `num_draws` equally weighted posterior draws: the constrained latent sites and the deterministic sites. Marked when the run did not converge: a floating-point site is `NaN`, and a site of another type holds the smallest value of its type (`False` for a boolean site).

`log_evidence: Array`  
Estimate of the log evidence of the model: the mean over 100 simulated sequences of prior volumes, as in BlackJAX's examples. Also returned when the run did not converge.

`log_evidence_sd: Array`  
Standard deviation of the log evidence over the simulated sequences of prior volumes. It does not contain the error of the inner sampler.

`ess: Array`  
Effective sample size of the weighted points, as `blackjax.ns.utils.ess` computes it.

`converged: Array`  
Whether the live points hold less than `exp(tolerance)` times the evidence of the dead points. `False` when `max_iterations` stopped the run.

`num_iterations: Array`  
Number of iterations of the algorithm.

`state: Any`  
The state of the algorithm as BlackJAX left it, unconstrained: the live points in `particles` and BlackJAX's own running evidence in `integrator`.

`info: _Points`  
The points of the run, with a leading axis of `max_iterations * num_delete + num_live` rows. `info.particles` is BlackJAX's `StateWithLogLikelihood` (`position`, `logdensity`, `loglikelihood`, `loglikelihood_birth`), unconstrained: the dead points of iteration `i` from row `i * num_delete` on, and the final live points in the last `num_live` rows. `info.log_weights` is the log weight of every row, the mean over the simulated sequences. A row that the run did not use is `NaN` and has the log weight `-inf`.
