# names.State

BlackJAX names of the sampler state that the package reads by name.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/names.py#L89-L103)

``` python
names.State()
```

## Attributes

`POSITION: Final`  
`"position"`, the attribute that holds the position. SGLD and SGHMC use the bare position as their state, which [keyed_minibatch()](../reference/sgmcmc.keyed_minibatch.md#blackro.sgmcmc.keyed_minibatch) detects by this name.

`LOGDENSITY: Final`  
`"logdensity"`, the log density at the position; read as `Field.POTENTIAL_ENERGY`.
