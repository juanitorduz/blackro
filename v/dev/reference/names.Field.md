# names.Field

NumPyro names of [KernelState](../reference/mcmc.KernelState.md#blackro.mcmc.KernelState).

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.3.0/blackro/names.py#L22-L54)

``` python
names.Field()
```

`numpyro.infer.MCMC` collects a field by these names (`extra_fields`), and ArviZ's NumPyro converter renames some of them in `sample_stats`.

## Attributes

`Z: Final`  
`"z"`, the unconstrained position; the sample field of the kernel.

`DIVERGING: Final`  
`"diverging"`, whether the last step diverged; collected by default.

`POTENTIAL_ENERGY: Final`  
`"potential_energy"`, minus the log density. ArviZ stores its negative as `lp`.

`ENERGY: Final`  
`"energy"`, the Hamiltonian energy of the last transition.

`NUM_STEPS: Final`  
`"num_steps"`, the integration steps of the last transition. ArviZ stores it as `n_steps` and derives `tree_depth` from it.

`ACCEPT_PROB: Final`  
`"accept_prob"`, the acceptance rate. ArviZ stores it as `acceptance_rate`.

`ADAPT_STATE: Final`  
`"adapt_state"`, the tuned parameters. ArviZ stores `adapt_state.step_size` as `step_size`.
