# ns.nsswig()

Nested slice-within-Gibbs sampling, `blackjax.nsswig`, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/ns.py#L343-L418)

``` python
ns.nsswig(
    model,
    *,
    num_live=1000,
    num_draws=4000,
    tolerance=-3.0,
    max_iterations=2000,
    num_inner_steps=None,
    num_delete=None,
    **parameters,
)
```

The inner sampler moves a point along one coordinate after the other, with a width from the spread of the live points. One inner step is a sweep over all coordinates: with the same `num_inner_steps`, a run took 5 to 7 times as long as [nss()](../reference/ns.nss.md#blackro.ns.nss) on a normal model with 10 parameters and 13 to 22 times as long with 30. The coordinates suit a posterior whose unconstrained sites are close to independent.

## Parameters

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites and a proper prior for each.

`num_live: int = 1000`  
Number of live points.

`num_draws: int = 4000`  
Number of posterior draws in `samples`, resampled from the weighted points.

`tolerance: float = -3.0`  
The run stops when the log of the evidence that the live points hold, minus the log of the evidence of the dead points, is at most this value.

`max_iterations: int = 2000`  
Cap on the iterations; it sizes the buffer of dead points.

`num_inner_steps: int | None = None`  
BlackJAX's number of sweeps for a new point. The default is `max(5, 2 * d)` for `d` unconstrained dimensions, as for [nss()](../reference/ns.nss.md#blackro.ns.nss).

`num_delete: int | None = None`  
BlackJAX's number of points that an iteration replaces. The default is `num_live // 20`. It must be less than `num_live`.

`**parameters: Any`  
Other arguments of `blackjax.nsswig`, for example `max_steps` and `coordinate_order`.

## Returns

`NS`  
Call its `run(rng_key, *model_args, **model_kwargs)` for a [NSResult](../reference/ns.NSResult.md#blackro.ns.NSResult).

## Raises

`TypeError`  
If `blackjax.nsswig` does not take a keyword.

`ValueError`  
If `num_delete` is not between 1 and `num_live - 1`.

## Notes

The notes of [nss()](../reference/ns.nss.md#blackro.ns.nss) apply.

## Examples

``` python
ns = blackro.nsswig(model, num_live=1_000, num_inner_steps=2)
result = jax.jit(ns.run)(random.key(0), x, y)
```
