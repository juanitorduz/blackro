## blackro

[![ci](https://github.com/juanitorduz/blackro/actions/workflows/ci.yml/badge.svg)](https://github.com/juanitorduz/blackro/actions/workflows/ci.yml) [![docs](https://github.com/juanitorduz/blackro/actions/workflows/docs.yml/badge.svg)](https://juanitorduz.github.io/blackro/)

Run [BlackJAX](https://github.com/blackjax-devs/blackjax) samplers on [NumPyro](https://github.com/pyro-ppl/numpyro) models with NumPyro's own `MCMC`.

You write the model in NumPyro and pick the sampler from BlackJAX. `numpyro.infer.MCMC` drives the run, so chain methods, `Predictive`, `print_summary` and the ArviZ converter work as with `numpyro.infer.NUTS`. The package depends on `blackjax` and `numpyro` only.

### Installation

``` bash
pip install blackro
```

### Quickstart

A NumPyro model and some data:

``` python
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from jax import random
>>> from numpyro.infer import MCMC
>>>
>>> import blackro
>>>
>>> def model(x, y=None):
...     a = numpyro.sample("a", dist.Normal(0.0, 2.0))
...     b = numpyro.sample("b", dist.Normal(0.0, 2.0))
...     sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
...     with numpyro.plate("obs_id", len(x)):
...         numpyro.sample("obs", dist.Normal(a + b * x, sigma), obs=y)
>>>
>>> x = random.normal(random.key(0), (100,))
>>> y = 1.0 + 2.0 * x + 0.5 * random.normal(random.key(1), (100,))
```

BlackJAX's NUTS with window adaptation. `num_warmup` is the budget of the adaptation:

``` python
>>> mcmc = MCMC(blackro.NUTS(model), num_warmup=500, num_samples=500, progress_bar=False)
>>> mcmc.run(random.key(2), x, y, extra_fields=("num_steps", "energy"))
>>> sorted(mcmc.get_samples())
['a', 'b', 'sigma']
```

Microcanonical Langevin Monte Carlo, with its own adaptation:

``` python
>>> mcmc = MCMC(blackro.MCLMC(model), num_warmup=500, num_samples=500, progress_bar=False)
>>> mcmc.run(random.key(3), x, y)
```

Any other BlackJAX sampler or adaptation, with BlackJAX's parameter names:

``` python
>>> import blackjax
>>> from functools import partial
>>>
>>> low_rank = partial(blackjax.window_adaptation_low_rank, blackjax.nuts)
>>> kernel = blackro.BlackJAXKernel(model, blackjax.nuts, low_rank, max_num_doublings=8)
>>> mcmc = MCMC(kernel, num_warmup=500, num_samples=500, progress_bar=False)
>>> mcmc.run(random.key(4), x, y)
```

For parallel chains on a CPU, call `numpyro.set_host_device_count(n)` before you import `blackjax` or `blackro`: BlackJAX starts the JAX backend when it is imported, and the call has no effect after that. `chain_method="vectorized"` needs no such call.

A run converts to an ArviZ `DataTree` like any NumPyro run (`pip install arviz`):

``` python
>>> import arviz as az
>>>
>>> idata = az.from_numpyro(mcmc)
>>> sorted(idata.children)
['observed_data', 'posterior', 'sample_stats']
```

The [documentation](https://juanitorduz.github.io/blackro/) has the API reference and one example notebook. The docstrings of the reference carry examples for stochastic gradient samplers with minibatches and for the inputs of BlackJAX's SMC and nested sampling.

### License

Apache-2.0
