# mcmc.KernelState.diverging

Whether the last step diverged.

`mcmc.KernelState.diverging: Array`

A sampler without the concept reports a state whose log density is not finite, as can happen to BlackJAX's slice samplers in single precision. A lost chain shows the flag in some of its later draws, not in all.
