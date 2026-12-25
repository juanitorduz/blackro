# mcmc.KernelState.energy

Hamiltonian energy that BlackJAX reports for the last transition (HMC family).

`mcmc.KernelState.energy: Array`

For `blackjax.hmc` this is the energy of the proposal, also when the step is rejected. `numpyro.infer.HMC` reports the energy of the state that the chain keeps.

## Raises

`ValueError`  
If the sampler reports no energy, for example a slice sampler.
