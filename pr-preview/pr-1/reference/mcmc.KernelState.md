# mcmc.KernelState

What `numpyro.infer.MCMC` carries from step to step.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L47-L121)

``` python
mcmc.KernelState()
```

The fields hold BlackJAX objects unchanged, so `extra_fields=("info.acceptance_rate", "parameters.step_size")` works. The properties give the same values under the names that NumPyro's own kernels use. ArviZ's NumPyro converter reads those names, so `extra_fields=("num_steps", "energy")` and `arviz.from_numpyro(mcmc)` work as with `numpyro.infer.NUTS`. A property raises `ValueError` when the sampler has no such quantity, for example [energy](../reference/blackro.mcmc.KernelState.energy.md) for a slice sampler.

## Attributes

`state: Any`  
State of the BlackJAX sampler. Its `position` has one entry per latent site.

`info: Any`  
What BlackJAX returned with the last step (zeros before the first step).

`parameters: dict[str, Any]`  
Tuned parameters of this chain, all arrays. Empty without an adaptation.

`skip: Array`  
Loop iterations still to skip, because the adaptation already spent the warmup.

`rng_key: Array`  
Key of the next step.

## Attributes

| Name | Description |
|----|----|
| [accept_prob](blackro.mcmc.KernelState.accept_prob.md) | Acceptance rate of the last transition. |
| [adapt_state](blackro.mcmc.KernelState.adapt_state.md) | The tuned parameters, so that `extra_fields=("adapt_state.step_size",)` works. |
| [diverging](blackro.mcmc.KernelState.diverging.md) | Whether the last step diverged (`False` for samplers without the concept). |
| [energy](blackro.mcmc.KernelState.energy.md) | Hamiltonian energy that BlackJAX reports for the last transition (HMC family). |
| [num_steps](blackro.mcmc.KernelState.num_steps.md) | Integration steps of the last transition; ArviZ derives `tree_depth` from it. |
| [potential_energy](blackro.mcmc.KernelState.potential_energy.md) | Minus the log density in the sampler state; ArviZ stores its negative as `lp`. |
| [z](blackro.mcmc.KernelState.z.md) | Unconstrained position. |
