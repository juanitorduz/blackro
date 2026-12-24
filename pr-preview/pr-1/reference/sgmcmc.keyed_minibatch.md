# sgmcmc.keyed_minibatch()

Turn a BlackJAX stochastic gradient sampler into a plain `SamplingAlgorithm`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/sgmcmc.py#L23-L94)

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

- **Constant step size.** The draws are more spread out than the posterior by an amount that shrinks with the step size. Start near the mode (`init_params`).
- **Large data.** `numpyro.plate(..., subsample_size=B)` builds an index over all rows at every step, so a step costs time proportional to the number of rows. With millions of rows, pick the rows in the model instead, as in the second example.
- **`blackjax.csgld` with `zeta > 0`** samples a flattened density on purpose. Its draws are not posterior draws, and `MCMC` has no place for the weights that correct them.

## Examples

The model picks the minibatch with a subsampled plate:

``` python
def model(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    with numpyro.plate("n", len(x), subsample_size=100):
        mean = a * numpyro.subsample(x, event_dim=0)
        numpyro.sample("obs", dist.Normal(mean, 1.0), obs=numpyro.subsample(y, event_dim=0))


def sgld(logdensity_fn, step_size):
    return keyed_minibatch(blackjax.sgld(jax.grad(logdensity_fn)), step_size=step_size)


kernel = BlackJAXKernel(model, sgld, step_size=1e-5)
mcmc = MCMC(kernel, num_warmup=2_000, num_samples=20_000)
mcmc.run(random.key(0), x, y, init_params=near_the_mode)
```

For large data, the model draws the rows itself, at a cost that does not depend on the number of rows:

``` python
def model(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    rows = random.randint(numpyro.prng_key(), (100,), 0, len(x))
    with numpyro.handlers.scale(scale=len(x) / 100), numpyro.plate("batch", 100):
        numpyro.sample("obs", dist.Normal(a * x[rows], 1.0), obs=y[rows])
```
