# ns.nss()

Nested slice sampling, `blackjax.nss`, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/ns.py#L238-L333)

``` python
ns.nss(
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

The inner sampler moves a point along a random direction that the covariance of the live points shapes (hit-and-run slice sampling).

## Parameters

`model: Model`  
NumPyro model with continuous latent sites and a proper prior for each.

`num_live: int = 1000`  
Number of live points. The standard deviation of the log evidence falls with its square root. It must be well above the number of parameters, because the inner sampler takes its widths from the live points.

`num_draws: int = 4000`  
Number of posterior draws in `samples`, resampled from the weighted points.

`tolerance: float = -3.0`  
The run stops when the log of the evidence that the live points hold, minus the log of the evidence of the dead points, is at most this value.

`max_iterations: int = 2000`  
Cap on the iterations; it sizes the buffer of dead points. The run needs about `num_live / num_delete` iterations per nat of information that the data add to the prior, and 4 to 8 nats more to meet the default `tolerance`, so the defaults cover about 90 nats.

`num_inner_steps: int | None = None`  
BlackJAX's number of slice steps for a new point. The default is `max(5, 2 * d)` for `d` unconstrained dimensions, which is the advice of BlackJAX's docstring.

`num_delete: int | None = None`  
BlackJAX's number of points that an iteration replaces. The default is `num_live // 20`. It must be less than `num_live`.

`**parameters: Any`  
Other arguments of `blackjax.nss`, for example `max_steps` and `max_shrinkage`, the caps on the expansions and the shrinkages of one slice.

## Returns

`NS`  
Call its `run(rng_key, *model_args, **model_kwargs)` for a [NSResult](../reference/ns.NSResult.md#blackro.ns.NSResult).

## Raises

`TypeError`  
If `blackjax.nss` does not take a keyword, and for a size that is not an integer.

`ValueError`  
If `num_delete` is not between 1 and `num_live - 1`, and for a size below 1.

## Notes

- Every latent site must be continuous and have a proper prior, because the live points start as draws from the prior. See [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood).
- Check `converged`. When `max_iterations` stops the run, `samples` are marked, and `log_evidence` and `ess` show how far it got. Run again with a larger `max_iterations`.
- `log_evidence_sd` covers the uncertainty of the prior volumes and not the error of the inner sampler. With 30 parameters or more, increase `num_inner_steps` and compare.
- The run holds `max_iterations * num_delete + num_live` points in memory, and 100 simulated volumes for each, also when it stops early.

## Examples

``` python
ns = blackro.nss(model, num_live=1_000)
result = jax.jit(ns.run)(random.key(0), x, y)
result.log_evidence, result.log_evidence_sd, result.converged
```

BlackJAX's utilities take the points of the run without the unused rows:

``` python
keep = ~jnp.isnan(result.info.particles.loglikelihood)
points = jax.tree.map(lambda leaf: leaf[keep], result.info.particles)
run = blackjax.ns.base.NSInfo(points, None)
blackjax.ns.utils.log_weights(random.key(1), run)
```
