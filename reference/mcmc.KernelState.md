# mcmc.KernelState

State that `numpyro.infer.MCMC` carries from step to step.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L57-L194)

``` python
mcmc.KernelState()
```

The fields hold BlackJAX's objects, for example `extra_fields=("info.acceptance_rate", "parameters.step_size")`. The properties give the same values under NumPyro's names, which ArviZ's converter reads, for example `extra_fields=("num_steps", "energy")`.

## Attributes

`state: PyTree`  
State of the BlackJAX sampler. Its `position` has one entry per latent site.

`info: PyTree`  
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
| [adapt_state](blackro.mcmc.KernelState.adapt_state.md) | Tuned parameters under NumPyro's name, as in `extra_fields=("adapt_state.step_size",)`. |
| [diverging](blackro.mcmc.KernelState.diverging.md) | Whether the last step diverged. |
| [energy](blackro.mcmc.KernelState.energy.md) | Hamiltonian energy that BlackJAX reports for the last transition (HMC family). |
| [num_steps](blackro.mcmc.KernelState.num_steps.md) | Integration steps of the last transition; ArviZ derives `tree_depth` from it. |
| [potential_energy](blackro.mcmc.KernelState.potential_energy.md) | Minus the log density in the sampler state; ArviZ stores its negative as `lp`. |
| [z](blackro.mcmc.KernelState.z.md) | Unconstrained position. |
