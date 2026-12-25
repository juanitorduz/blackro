# ns.nss()

Nested slice sampling, `blackjax.nss`, on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/ns.py#L239-L340)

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

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites and a proper prior for each.

`num_live: int = 1000`  
Number of live points. It sets the accuracy: the standard deviation of the log evidence falls with its square root. It must be well above the number of parameters, because the inner sampler takes its widths from the live points: with 2 or 3 live points on 2 parameters the log evidence was far too low with `converged=True`.

`num_draws: int = 4000`  
Number of posterior draws in `samples`, resampled from the weighted points.

`tolerance: float = -3.0`  
The run stops when the log of the evidence that the live points hold, minus the log of the evidence of the dead points, is at most this value. The live points are added to the run at its end, so a value closer to zero costs effective sample size and not accuracy of the evidence.

`max_iterations: int = 2000`  
Cap on the iterations; it sizes the buffer of dead points. An iteration replaces `num_delete` points. The run needs about `num_live / num_delete` iterations per nat of information that the data add to the prior, and 4 to 8 nats more to meet the default `tolerance` (at 2 to 30 parameters), so the defaults cover about 90 nats.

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

- **The model needs a proper prior and continuous latent sites,** because the live points start as draws from the prior. See [prior_and_likelihood()](../reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood).
- **Check `converged`.** A run that `max_iterations` stopped has marked `samples`. Its `log_evidence` and `ess` show how far it got.
- **`log_evidence_sd` is the uncertainty of the prior volumes only;** the error of the inner sampler is not in it. On normal models with a known evidence, the errors over 16 or more keys spread 0.6 to 1.3 times as wide as it, at 2, 10 and 30 parameters and in both precisions. At 30 parameters the default `num_inner_steps` gave a mean error of about +0.1, half of `log_evidence_sd`, and twice as many inner steps gave none.
- **Memory:** the run holds `max_iterations * num_delete + num_live` points and 100 simulated volumes for each, also when it stops early. Under `jax.vmap` that is per run.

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
