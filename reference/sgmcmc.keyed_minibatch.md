# sgmcmc.keyed_minibatch()

Turn a BlackJAX stochastic gradient sampler into a plain `SamplingAlgorithm`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/sgmcmc.py#L46-L108)

``` python
sgmcmc.keyed_minibatch(
    algorithm,
    **step_parameters,
)
```

## Parameters

`algorithm: SamplingAlgorithm`  
For example `blackjax.sgld(jax.grad(logdensity_fn))`.

`**step_parameters: Any`  
Constant arguments of its `step`, such as `step_size`.

## Returns

`SamplingAlgorithm`  
`step` returns `None` as info.

## Notes

- With a constant step size the draws are wider than the posterior, by an amount that shrinks with the step size. Start near the mode (`init_params`).
- `numpyro.plate(..., subsample_size=B)` builds an index over all rows at every step. With millions of rows, pick the rows in the model instead, as in the second example.

## Examples

The model picks the minibatch with a subsampled plate:

``` python
def model(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    with numpyro.plate("n", len(x), subsample_size=100):
        mean = a * numpyro.subsample(x, event_dim=0)
        numpyro.sample("obs", dist.Normal(mean, 1.0), obs=numpyro.subsample(y, event_dim=0))


mcmc = MCMC(blackro.sgld(model, step_size=1e-5), num_warmup=2_000, num_samples=20_000)
mcmc.run(random.key(0), x, y, init_params=near_the_mode)
```

The model draws the rows itself, at a cost that does not depend on the number of rows:

``` python
def model(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    rows = random.randint(numpyro.prng_key(), (100,), 0, len(x))
    with numpyro.handlers.scale(scale=len(x) / 100), numpyro.plate("batch", 100):
        numpyro.sample("obs", dist.Normal(a * x[rows], 1.0), obs=y[rows])
```
