<h1 align='center'>BlackRo</h1>

[![PyPI version](https://img.shields.io/pypi/v/blackro.svg)](https://pypi.org/project/blackro/)
[![ci](https://github.com/juanitorduz/blackro/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/juanitorduz/blackro/actions/workflows/ci.yml?query=branch%3Amain)
[![docs](https://github.com/juanitorduz/blackro/actions/workflows/docs.yml/badge.svg?branch=main)](https://juanitorduz.github.io/blackro/)
[![codecov](https://codecov.io/gh/juanitorduz/blackro/branch/main/graph/badge.svg)](https://codecov.io/gh/juanitorduz/blackro)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**BlackRo** is a lean [BlackJAX](https://github.com/blackjax-devs/blackjax) sampling algorithms wrapper for [NumPyro](https://github.com/pyro-ppl/numpyro)[^1]. Note that NumPyro provides tooling for this integration: see [NumPyro Integration with Other Libraries](https://num.pyro.ai/en/stable/tutorials/other_samplers.html). See also BlackJAX's guide [Use with Numpyro models](https://blackjax-devs.github.io/blackjax/examples/howto_use_numpyro.html). BlackRo just takes some common boilerplate out of the way. BlackRo's integration lets you run `blackjax.<name>` as `blackro.<name>(model, ...)` with BlackJAX's argument names. We aim to keep this layer consistent. For example:

- MCMC samplers are kernels for `numpyro.infer.MCMC`.
- Variational inference, sequential Monte Carlo and nested sampling have a `run(rng_key, *model_args)` method that returns draws of the sites of the model.
- Consistent integration with [ArviZ](https://github.com/arviz-devs/arviz).

See the [documentation](https://juanitorduz.github.io/blackro/) for the API reference and the example notebooks.

> [!WARNING]
> 🚧 This is an early development version. Feedback on the API is welcome (as a GitHub issue).

## Installation

```bash
pip install blackro
```

## Quickstart

Write a NumPyro model:

```python
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from jax import random
>>>
>>> def model(x, y=None):
...     a = numpyro.sample("a", dist.Normal(0.0, 2.0))
...     b = numpyro.sample("b", dist.Normal(0.0, 2.0))
...     sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
...     with numpyro.plate("obs_id", len(x)):
...         numpyro.sample("obs", dist.Normal(a + b * x, sigma), obs=y)
>>>
>>> x = random.normal(random.key(0), (1_000,))
>>> y = 1.0 + 2.0 * x + 0.5 * random.normal(random.key(1), (1_000,))

```

### MCMC

Run NUTS with BlackJAX's window adaptation:

```python
>>> import blackro
>>> from numpyro.infer import MCMC
>>>
>>> kernel = blackro.nuts(model, target_acceptance_rate=0.9)
>>> mcmc = MCMC(kernel, num_warmup=500, num_samples=1_000, progress_bar=False)
>>> mcmc.run(random.key(2), x, y)
>>> {name: round(float(draws.mean()), 1) for name, draws in mcmc.get_samples().items()}
{'a': 1.0, 'b': 2.0, 'sigma': 0.5}

```

Use another sampler, or another adaptation:

```python
>>> import blackjax
>>> from functools import partial
>>>
>>> kernel = blackro.slice_sampling(model, width=0.2)
>>> low_rank = partial(blackjax.window_adaptation_low_rank, blackjax.nuts)
>>> kernel = blackro.nuts(model, adaptation=low_rank)

```

### Sequential Monte Carlo

Get posterior draws and the log evidence:

```python
>>> smc = blackro.adaptive_tempered_smc(model, num_particles=1_000)
>>> result = smc.run(random.key(3), x, y)
>>> bool(result.converged)
True
>>> samples, log_evidence = result.samples, result.log_evidence

```

### Variational inference

Fit an approximation, and predict with its NumPyro guide:

```python
>>> import optax
>>> from numpyro.infer import Predictive
>>>
>>> vi = blackro.meanfield_vi(model, optimizer=optax.adam(1e-2), num_steps=2_000)
>>> fit = vi.run(random.key(4), x, y)
>>> predictive = Predictive(model, guide=vi.guide, params=fit.params, num_samples=200)
>>> predictive(random.key(5), x)["obs"].shape
(200, 1000)

```

### ArviZ

Convert an MCMC run directly, and the draws of any other run with `inference_adapter`. This needs `pip install arviz`:

```python
>>> import arviz as az
>>>
>>> idata = az.from_numpyro(mcmc)
>>> adapter = blackro.inference_adapter(model, result.samples, model_args=(x, y))
>>> idata = az.from_numpyro(adapter, log_likelihood=True)

```

## Algorithms

| Family | Entries |
|---|---|
| MCMC with a default tuner | `nuts`, `hmc`, `mclmc`, `adjusted_mclmc`, `adjusted_mclmc_dynamic` |
| MCMC | `mhmc`, `dhmc`, `dmhmc`, `rmhmc`, `ghmc`, `mala`, `barker`, `rmh`, `irmh`, `additive_step_random_walk`, `slice_sampling`, `coordinate_slice`, `gist_step_size`, `gist_trajectory_length`, `elliptical_slice`, `mgrad_gaussian`, `laplace_hmc`, `laplace_mhmc`, `laplace_dhmc`, `laplace_dmhmc` |
| Stochastic gradient MCMC | `sgld`, `sghmc`, `sgnht`, `csgld` |
| Variational inference | `meanfield_vi`, `fullrank_vi`, `pathfinder`, `multipathfinder`, `svgd` |
| Sequential Monte Carlo | `tempered_smc`, `adaptive_tempered_smc`, `persistent_sampling_smc`, `adaptive_persistent_sampling_smc`, `inner_kernel_tuning`, `pretuning` |
| Nested sampling | `nss`, `nsswig` |

`orbital_hmc`, `schrodinger_follmer` and `partial_posteriors_smc` have no entry.

For an algorithm of your own, use `blackro.BlackJAXKernel` (an MCMC sampler), `blackro.VI` (an approximation) or `blackro.prior_and_likelihood` (the inputs of a particle sampler).

## License

Apache-2.0

[^1]: The name and motivation for this package come from the pull request [feat: Add Microcanonical Langevin Monte Carlo (MCLMC) kernel #2124](https://github.com/pyro-ppl/numpyro/pull/2124). From @fehiepsi:

    > It's great to have the flexibility to use any package while building a probabilistic program. But it is unclear to me why NumPyro needs to depend on BlackJAX though. If the end goal is to have a familiar api for new algorithms, we can build a package like **BlackRo** or something.
