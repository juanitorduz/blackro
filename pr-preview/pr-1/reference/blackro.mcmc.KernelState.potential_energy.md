# mcmc.KernelState.potential_energy

Minus the log density in the sampler state; ArviZ stores its negative as `lp`.

`mcmc.KernelState.potential_energy: Array`

`blackjax.elliptical_slice` and `blackjax.mgrad_gaussian` keep only the non-Gaussian factor of the density in their state, so for them this is not the joint density.
