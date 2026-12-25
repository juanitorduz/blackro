# util.mark_unconverged()

Return `value`, or a mark of the same type when a run did not converge.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/util.py#L211-L236)

``` python
util.mark_unconverged(
    converged,
    value,
)
```

A compiled run cannot raise, so it marks its draws instead. The mark of a boolean or an unsigned site is an ordinary value, so test `converged` and not the draws.

## Parameters

`converged: Array`  
Whether the run reached its end, a scalar.

`value: Array`  
Draws of one site.

## Returns

`Array`  
`value` when `converged`. Otherwise `NaN` for a floating-point site, the smallest value of the type for an integer site, and `False` for a boolean site.
