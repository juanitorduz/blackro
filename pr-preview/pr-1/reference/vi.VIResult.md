# vi.VIResult

Result of [run](../reference/vi.VI.md#blackro.vi.VI.run); every leaf is an array.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L46-L69)

``` python
vi.VIResult()
```

## Attributes

`samples: dict[str, Array]`  
The sites of the model with one leading axis, the draws: the constrained latent sites and the deterministic sites, as `mcmc.get_samples()` returns them.

`state: Any`  
The state that BlackJAX fitted.

`info: Any`  
What BlackJAX reports about the fit: the objective of every step, or the path of Pathfinder. For [svgd](../reference/vi.svgd.md#blackro.vi.svgd) it is the mean log density of the particles after every step.

`params: dict[str, Array]`  
`state` as a flat dictionary of arrays, one entry per leaf, named by the path of the leaf, and the values of the `param` sites of the model under their own names. It is the `params` argument that the guide takes.
