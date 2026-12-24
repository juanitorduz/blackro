# API Reference

## Kernels

NumPyro MCMC kernels that run a BlackJAX sampler, and the state they carry.

[mcmc.BlackJAXKernel](mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel)  
Run any BlackJAX MCMC sampler with `numpyro.infer.MCMC`.

[mcmc.NUTS](mcmc.NUTS.md#blackro.mcmc.NUTS)  
BlackJAX NUTS with Stan-style window adaptation.

[mcmc.MCLMC](mcmc.MCLMC.md#blackro.mcmc.MCLMC)  
BlackJAX microcanonical Langevin Monte Carlo with its own adaptation.

[mcmc.KernelState](mcmc.KernelState.md#blackro.mcmc.KernelState)  
What `numpyro.infer.MCMC` carries from step to step.

## Adaptation

Warmup routines beyond the ones BlackJAX ships.

[adaptation.mclmc_adaptation()](adaptation.mclmc_adaptation.md#blackro.adaptation.mclmc_adaptation)  
Tune `L`, the step size and the diagonal preconditioner of `blackjax.mclmc`.

## Stochastic gradient MCMC

Minibatch support for BlackJAX's stochastic gradient samplers.

[sgmcmc.keyed_minibatch()](sgmcmc.keyed_minibatch.md#blackro.sgmcmc.keyed_minibatch)  
Turn a BlackJAX stochastic gradient sampler into a plain `SamplingAlgorithm`.

[sgmcmc.minibatch_model()](sgmcmc.minibatch_model.md#blackro.sgmcmc.minibatch_model)  
Return the model to evaluate with a fresh key, or one that raises when that is unsafe.

## SMC and nested sampling

Inputs that BlackJAX's SMC and nested sampling algorithms take from a NumPyro model.

[util.prior_and_likelihood()](util.prior_and_likelihood.md#blackro.util.prior_and_likelihood)  
Split a model into what BlackJAX's SMC and nested samplers consume.

## Names

Names and constants shared with NumPyro and BlackJAX.

[names.Field](names.Field.md#blackro.names.Field)  
NumPyro names of [KernelState](../reference/mcmc.KernelState.md#blackro.mcmc.KernelState).

[names.Info](names.Info.md#blackro.names.Info)  
BlackJAX names of the diagnostics that the package reads from a sampler's `info`.

[names.State](names.State.md#blackro.names.State)  
BlackJAX names of the sampler state that the package reads by name.

[names.SiteType](names.SiteType.md#blackro.names.SiteType)  
NumPyro site types that the package matches in a model trace.

[names.MCLMC_BUDGET_FACTOR](names.MCLMC_BUDGET_FACTOR.md#blackro.names.MCLMC_BUDGET_FACTOR)  
Factor between the adaptation budget and the step count that BlackJAX's MCLMC tuner takes.

[names.POSTPROCESS_SEED](names.POSTPROCESS_SEED.md#blackro.names.POSTPROCESS_SEED)  
Seed of the subsampled plates when a position is mapped back to the sites of the model.
