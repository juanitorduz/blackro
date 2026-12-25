## blackro

[![ci](https://github.com/juanitorduz/blackro/actions/workflows/ci.yml/badge.svg)](https://github.com/juanitorduz/blackro/actions/workflows/ci.yml) [![docs](https://github.com/juanitorduz/blackro/actions/workflows/docs.yml/badge.svg)](https://juanitorduz.github.io/blackro/)

Run [BlackJAX](https://github.com/blackjax-devs/blackjax) algorithms on [NumPyro](https://github.com/pyro-ppl/numpyro) models: `blackro.<name>(model, ...)` stands for `blackjax.<name>(logdensity_fn, ...)`.

You write the model in NumPyro and pick the algorithm from BlackJAX, with BlackJAX's argument names. blackro builds what BlackJAX needs from the model and returns what NumPyro and ArviZ read:

- **MCMC and stochastic gradient samplers** return a kernel for `numpyro.infer.MCMC`, so chain methods, `Predictive`, `print_summary` and the ArviZ converter work as with `numpyro.infer.NUTS`.
- **Variational inference, sequential Monte Carlo and nested sampling** return an object with `run(rng_key, *model_args)`. The result holds the draws on the sites of the model, and `run` can be wrapped in `jax.jit` and `jax.vmap`.

The package depends on `blackjax` and `numpyro` only.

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

#### MCMC

BlackJAX's NUTS with its window adaptation. `num_warmup` is the budget of the adaptation:

``` python
>>> mcmc = MCMC(blackro.nuts(model), num_warmup=500, num_samples=500, progress_bar=False)
>>> mcmc.run(random.key(2), x, y, extra_fields=("num_steps", "energy"))
>>> sorted(mcmc.get_samples())
['a', 'b', 'sigma']
```

Options of the sampler and of its adaptation are keywords of the entry, under BlackJAX's names. A name that BlackJAX does not have fails when the entry is built:

``` python
>>> kernel = blackro.nuts(model, target_acceptance_rate=0.9, max_num_doublings=8)
>>> blackro.nuts(model, target_accept_prob=0.9)
Traceback (most recent call last):
    ...
TypeError: nuts() got unexpected keyword arguments ['target_accept_prob']; it takes [...]
```

A sampler without a tuner takes fixed parameters, and any BlackJAX adaptation can be passed as `adaptation`:

``` python
>>> import blackjax
>>> from functools import partial
>>>
>>> kernel = blackro.slice_sampling(model, width=0.2)
>>> low_rank = partial(blackjax.window_adaptation_low_rank, blackjax.nuts)
>>> mcmc = MCMC(
...     blackro.nuts(model, adaptation=low_rank), num_warmup=500, num_samples=500, progress_bar=False
... )
>>> mcmc.run(random.key(3), x, y)
```

For parallel chains on a CPU, call `numpyro.set_host_device_count(n)` before you import `blackjax` or `blackro`: BlackJAX starts the JAX backend when it is imported, and the call has no effect after that. `chain_method="vectorized"` needs no such call.

#### Sequential Monte Carlo, nested sampling and variational inference

Adaptive tempered SMC returns posterior draws and the log evidence. `converged` says whether the run reached the posterior:

``` python
>>> smc = blackro.adaptive_tempered_smc(model, num_particles=500)
>>> result = smc.run(random.key(4), x, y)
>>> bool(result.converged), result.samples["a"].shape, result.log_evidence.shape
(True, (500,), ())
```

A variational entry also has a NumPyro guide, for `Predictive` and for `arviz.from_numpyro_svi`:

``` python
>>> import optax
>>> from numpyro.infer import Predictive
>>>
>>> vi = blackro.meanfield_vi(model, optimizer=optax.adam(1e-2), num_steps=2_000)
>>> fit = vi.run(random.key(5), x, y)
>>> predictive = Predictive(model, guide=vi.guide, params=fit.params, num_samples=200)
>>> predictive(random.key(6), x)["obs"].shape
(200, 100)
```

#### ArviZ

An MCMC run converts like any NumPyro run, and the draws of every other run convert through an adapter (`pip install arviz`):

``` python
>>> import arviz as az
>>>
>>> sorted(az.from_numpyro(mcmc).children)
['observed_data', 'posterior', 'sample_stats']
>>> adapter = blackro.inference_adapter(model, result.samples, model_args=(x, y))
>>> idata = az.from_numpyro(adapter, log_likelihood=True)
>>> idata["posterior"]["a"].dims
('sample',)
```

### What is covered

| BlackJAX family | Entries |
|----|----|
| MCMC | [nuts](./reference/mcmc.nuts.md#blackro.mcmc.nuts), [hmc](./reference/mcmc.hmc.md#blackro.mcmc.hmc), [mclmc](./reference/mcmc.mclmc.md#blackro.mcmc.mclmc), [adjusted_mclmc](./reference/mcmc.adjusted_mclmc.md#blackro.mcmc.adjusted_mclmc), [adjusted_mclmc_dynamic](./reference/mcmc.adjusted_mclmc_dynamic.md#blackro.mcmc.adjusted_mclmc_dynamic) (each with a default tuner), [mhmc](./reference/mcmc.mhmc.md#blackro.mcmc.mhmc), [dhmc](./reference/mcmc.dhmc.md#blackro.mcmc.dhmc), [dmhmc](./reference/mcmc.dmhmc.md#blackro.mcmc.dmhmc), [rmhmc](./reference/mcmc.rmhmc.md#blackro.mcmc.rmhmc), [ghmc](./reference/mcmc.ghmc.md#blackro.mcmc.ghmc), [mala](./reference/mcmc.mala.md#blackro.mcmc.mala), [barker](./reference/mcmc.barker.md#blackro.mcmc.barker), [rmh](./reference/mcmc.rmh.md#blackro.mcmc.rmh), [irmh](./reference/mcmc.irmh.md#blackro.mcmc.irmh), [additive_step_random_walk](./reference/mcmc.additive_step_random_walk.md#blackro.mcmc.additive_step_random_walk), [slice_sampling](./reference/mcmc.slice_sampling.md#blackro.mcmc.slice_sampling), [coordinate_slice](./reference/mcmc.coordinate_slice.md#blackro.mcmc.coordinate_slice), [gist_step_size](./reference/mcmc.gist_step_size.md#blackro.mcmc.gist_step_size), [gist_trajectory_length](./reference/mcmc.gist_trajectory_length.md#blackro.mcmc.gist_trajectory_length), [elliptical_slice](./reference/mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice), [mgrad_gaussian](./reference/mcmc.mgrad_gaussian.md#blackro.mcmc.mgrad_gaussian), [laplace_hmc](./reference/mcmc.laplace_hmc.md#blackro.mcmc.laplace_hmc), [laplace_mhmc](./reference/mcmc.laplace_mhmc.md#blackro.mcmc.laplace_mhmc), [laplace_dhmc](./reference/mcmc.laplace_dhmc.md#blackro.mcmc.laplace_dhmc), [laplace_dmhmc](./reference/mcmc.laplace_dmhmc.md#blackro.mcmc.laplace_dmhmc) |
| Stochastic gradient MCMC | [sgld](./reference/sgmcmc.sgld.md#blackro.sgmcmc.sgld), [sghmc](./reference/sgmcmc.sghmc.md#blackro.sgmcmc.sghmc), [sgnht](./reference/sgmcmc.sgnht.md#blackro.sgmcmc.sgnht), [csgld](./reference/sgmcmc.csgld.md#blackro.sgmcmc.csgld) |
| Variational inference | [meanfield_vi](./reference/vi.meanfield_vi.md#blackro.vi.meanfield_vi), [fullrank_vi](./reference/vi.fullrank_vi.md#blackro.vi.fullrank_vi), [pathfinder](./reference/vi.pathfinder.md#blackro.vi.pathfinder), [multipathfinder](./reference/vi.multipathfinder.md#blackro.vi.multipathfinder), [svgd](./reference/vi.svgd.md#blackro.vi.svgd) |
| Sequential Monte Carlo | [tempered_smc](./reference/smc.tempered_smc.md#blackro.smc.tempered_smc), [adaptive_tempered_smc](./reference/smc.adaptive_tempered_smc.md#blackro.smc.adaptive_tempered_smc), [persistent_sampling_smc](./reference/smc.persistent_sampling_smc.md#blackro.smc.persistent_sampling_smc), [adaptive_persistent_sampling_smc](./reference/smc.adaptive_persistent_sampling_smc.md#blackro.smc.adaptive_persistent_sampling_smc), [inner_kernel_tuning](./reference/smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning), [pretuning](./reference/smc.pretuning.md#blackro.smc.pretuning) |
| Nested sampling | [nss](./reference/ns.nss.md#blackro.ns.nss), [nsswig](./reference/ns.nsswig.md#blackro.ns.nsswig) |

Three BlackJAX algorithms have no entry, because BlackJAX's own result is wrong or limited for them and blackro never replaces BlackJAX's arithmetic: `orbital_hmc`, `schrodinger_follmer` and `partial_posteriors_smc`. A sampler of your own runs through [blackro.BlackJAXKernel](./reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel), an approximation of your own through [blackro.VI](./reference/vi.VI.md#blackro.vi.VI), and a particle sampler of your own on the inputs that [blackro.prior_and_likelihood](./reference/util.prior_and_likelihood.md#blackro.util.prior_and_likelihood) builds.

The [documentation](https://juanitorduz.github.io/blackro/) has the API reference and one example notebook. The limits of each algorithm are in the `Notes` of its docstring.

### License

Apache-2.0
