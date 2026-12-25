# util.mark_unconverged()

Return `value`, or a mark of the same type when a run did not converge.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/util.py#L216-L242)

``` python
util.mark_unconverged(
    converged,
    value,
)
```

A compiled run cannot raise, so the draws of a run that did not converge are replaced by values that cannot pass for draws. A site keeps the type that the model gives it: `jnp.where(converged, value, nan)` would turn an integer site into floating point.

## Parameters

`converged: Array`  
Whether the run reached its end, a scalar.

`value: Array`  
Draws of one site.

## Returns

`Array`  
`value` when `converged`. Otherwise `NaN` for a floating-point site, the smallest value of the type for an integer site, and `False` for a boolean site.
