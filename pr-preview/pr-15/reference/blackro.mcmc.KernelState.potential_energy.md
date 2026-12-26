# mcmc.KernelState.potential_energy

Minus the log density in the sampler state; ArviZ stores its negative as `lp`.

`mcmc.KernelState.potential_energy: Array`

For `blackjax.elliptical_slice` and `blackjax.mgrad_gaussian` this is not the full density, because their state leaves out the reference Gaussian.

## Raises

`ValueError`  
If the state of the sampler has no log density.
