# util.mark_unconverged()

Return `value`, or a mark of the same type when a run did not converge.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/util.py#L220-L247)

``` python
util.mark_unconverged(
    converged,
    value,
)
```

A compiled run cannot raise, so the draws of a run that did not converge are replaced by a mark. A site keeps the type that the model gives it: `jnp.where(converged, value, nan)` would turn an integer site into floating point. The mark of a boolean or an unsigned site is an ordinary value of the site, so `converged` is the test, not the draws.

## Parameters

`converged: Array`  
Whether the run reached its end, a scalar.

`value: Array`  
Draws of one site.

## Returns

`Array`  
`value` when `converged`. Otherwise `NaN` for a floating-point site, the smallest value of the type for an integer site, and `False` for a boolean site.
