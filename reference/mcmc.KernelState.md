# mcmc.KernelState

State that `numpyro.infer.MCMC` carries from step to step.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.3.0/blackro/mcmc.py#L70-L207)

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
| [accept_prob](#blackro.mcmc.KernelState.accept_prob) | Acceptance rate of the last transition. |
| [adapt_state](#blackro.mcmc.KernelState.adapt_state) | Tuned parameters under NumPyro's name, as in `extra_fields=("adapt_state.step_size",)`. |
| [diverging](#blackro.mcmc.KernelState.diverging) | Whether the last step diverged. |
| [energy](#blackro.mcmc.KernelState.energy) | Hamiltonian energy that BlackJAX reports for the last transition (HMC family). |
| [num_steps](#blackro.mcmc.KernelState.num_steps) | Integration steps of the last transition; ArviZ derives `tree_depth` from it. |
| [potential_energy](#blackro.mcmc.KernelState.potential_energy) | Minus the log density in the sampler state; ArviZ stores its negative as `lp`. |
| [z](#blackro.mcmc.KernelState.z) | Unconstrained position. |

### accept_prob

Acceptance rate of the last transition.

`accept_prob: Array`

#### Raises

`ValueError`  
If the sampler reports no acceptance rate.

### adapt_state

Tuned parameters under NumPyro's name, as in `extra_fields=("adapt_state.step_size",)`.

`adapt_state: dict[str, Any]`

### diverging

Whether the last step diverged.

`diverging: Array`

For a sampler without divergences, such as a slice sampler, the flag marks a state whose log density is not finite.

### energy

Hamiltonian energy that BlackJAX reports for the last transition (HMC family).

`energy: Array`

For `blackjax.hmc` this is the energy of the proposal, also when the step is rejected. `numpyro.infer.HMC` reports the energy of the state that the chain keeps.

#### Raises

`ValueError`  
If the sampler reports no energy, for example a slice sampler.

### num_steps

Integration steps of the last transition; ArviZ derives `tree_depth` from it.

`num_steps: Array`

#### Raises

`ValueError`  
If the sampler reports no integration steps.

### potential_energy

Minus the log density in the sampler state; ArviZ stores its negative as `lp`.

`potential_energy: Array`

For `blackjax.elliptical_slice` and `blackjax.mgrad_gaussian` this is not the full density, because their state leaves out the reference Gaussian.

#### Raises

`ValueError`  
If the state of the sampler has no log density.

### z

Unconstrained position.

`z: Position`
