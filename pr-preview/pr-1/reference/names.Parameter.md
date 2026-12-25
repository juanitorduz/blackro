# names.Parameter

BlackJAX parameter names that the MCMC entries route, set or read by name.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/names.py#L163-L223)

``` python
names.Parameter()
```

An entry passes most keywords on without naming them. These are the ones with a place of their own: a tuner returns them, BlackJAX takes them outside the constructor, or the entry needs their value.

## Attributes

`STEP_SIZE: Final`  
`"step_size"`, tuned by the default adaptations; an argument of `step` for the stochastic gradient samplers.

`INVERSE_MASS_MATRIX: Final`  
`"inverse_mass_matrix"`, tuned by the default adaptations.

`L: Final`  
`"L"`, the momentum decoherence length of MCLMC, tuned by its adaptation.

`MAX_NUM_DOUBLINGS: Final`  
`"max_num_doublings"` of NUTS. The window adaptation hands it to its kernel and returns it, and ArviZ needs it to flag saturated trees.

`NUM_INTEGRATION_STEPS: Final`  
`"num_integration_steps"` of HMC, which the window adaptation hands on the same way.

`INTEGRATION_STEPS_PARAMS: Final`  
`"integration_steps_params"`, the number of integration steps of the adjusted MCLMC samplers, set by their adaptations.

`INTEGRATION_STEPS_FN: Final`  
`"integration_steps_fn"`, the draw of that number in [adjusted_mclmc_dynamic](../reference/mcmc.adjusted_mclmc_dynamic.md#blackro.mcmc.adjusted_mclmc_dynamic), set by its adaptation.

`TEMPERATURE: Final`  
`"temperature"`, an argument of `step` for the stochastic gradient samplers.

`STEP_SIZE_DIFF: Final`  
`"step_size_diff"`, an argument of `step` for [csgld](../reference/sgmcmc.csgld.md#blackro.sgmcmc.csgld).

`STEP_SIZE_STOCH: Final`  
`"step_size_stoch"`, an argument of `step` for [csgld](../reference/sgmcmc.csgld.md#blackro.sgmcmc.csgld).

`INIT_XI: Final`  
`"init_xi"`, an argument of [init](../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel.init) for [sgnht](../reference/sgmcmc.sgnht.md#blackro.sgmcmc.sgnht).

`MEAN: Final`  
`"mean"`, the mean of the reference Gaussian of [elliptical_slice](../reference/mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice) and [mgrad_gaussian](../reference/mcmc.mgrad_gaussian.md#blackro.mcmc.mgrad_gaussian).

`COV: Final`  
`"cov"`, its covariance for [elliptical_slice](../reference/mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice).

`COVARIANCE: Final`  
`"covariance"`, its covariance for [mgrad_gaussian](../reference/mcmc.mgrad_gaussian.md#blackro.mcmc.mgrad_gaussian).

`COV_SVD: Final`  
`"cov_svd"`, the decomposed covariance that [mgrad_gaussian](../reference/mcmc.mgrad_gaussian.md#blackro.mcmc.mgrad_gaussian) also takes.
