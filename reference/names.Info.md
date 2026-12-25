# names.Info

BlackJAX names of the diagnostics that the package reads from a sampler's `info`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/names.py#L44-L65)

``` python
names.Info()
```

## Attributes

`IS_DIVERGENT: Final`  
`"is_divergent"`, the flag of a failed step in the HMC family.

`NONANS: Final`  
`"nonans"`, the flag of MCLMC; `False` means that the step failed.

`ENERGY: Final`  
`"energy"`, the Hamiltonian energy; read as `Field.ENERGY`.

`NUM_INTEGRATION_STEPS: Final`  
`"num_integration_steps"`, the integration steps; read as `Field.NUM_STEPS`.

`ACCEPTANCE_RATE: Final`  
`"acceptance_rate"`, the acceptance rate; read as `Field.ACCEPT_PROB`.
