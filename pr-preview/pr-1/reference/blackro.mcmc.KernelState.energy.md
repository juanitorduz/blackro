# mcmc.KernelState.energy

Hamiltonian energy that BlackJAX reports for the last transition (HMC family).

`mcmc.KernelState.energy: Array`

For `blackjax.hmc` this is the energy of the proposal, also when the step is rejected. NumPyro reports the energy of the state the chain keeps, so the energy diagnostics of a badly tuned [hmc](../reference/mcmc.hmc.md#blackro.mcmc.hmc) run look worse here than with `numpyro.infer.HMC`.
