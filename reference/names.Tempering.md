# names.Tempering

BlackJAX names and BlackRo defaults of the entries of `blackro.smc`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/names.py#L196-L225)

``` python
names.Tempering()
```

## Attributes

`TEMPERING_PARAM: Final`  
`"tempering_param"`, the tempering parameter; a key of `info` in [SMCResult](../reference/smc.SMCResult.md#blackro.smc.SMCResult), next to `Info.ACCEPTANCE_RATE`.

`MCMC_PARAMETERS: Final`  
`"mcmc_parameters"`, the argument that `blackjax.inner_kernel_tuning` and `blackjax.pretuning` set themselves for the algorithm they wrap.

`UPDATE_PARTICLES_FN: Final`  
`"update_particles_fn"`, the argument that `blackjax.pretuning` sets itself for the algorithm it wraps.

`NESTED: Final`  
`"smc_returns_state_with_parameter_override"`, the argument of `blackjax.inner_kernel_tuning` for a wrapped algorithm that is itself a wrapper.

`STEP_SIZE: Final`  
`0.25`, the step size of the default inner kernel, in units of the standard deviation of the particles.

`NUM_INTEGRATION_STEPS: Final`  
`4`, the integration steps of the default inner kernel.
