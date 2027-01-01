---
name: blackro
description: >-
  Run BlackJAX algorithms on NumPyro models. Use when writing Python code that
  uses the blackro package.
license: Apache-2.0
compatibility: Requires Python >=3.12.
---

# BlackRo

Run BlackJAX algorithms on NumPyro models.

## Installation

```bash
pip install blackro
```

## When to use what

| Need | Use |
|------|-----|
| A BlackJAX algorithm on a NumPyro model | `blackro.<name>(model, ...) for blackjax.<name>(logdensity_fn, ...), with BlackJAX's argument names as keywords` |
| NUTS with window adaptation | `MCMC(blackro.nuts(model), num_warmup=..., num_samples=...)` |
| An MCMC sampler with fixed parameters | `MCMC(blackro.mala(model, step_size=...), ...); for a sampler with a default tuner pass adaptation=None` |
| Another BlackJAX adaptation | `blackro.nuts(model, adaptation=functools.partial(blackjax.window_adaptation_low_rank, blackjax.nuts))` |
| Stochastic gradient MCMC with minibatches | `MCMC(blackro.sgld(model, step_size=...), ...) with a model that has a subsampled plate` |
| Variational inference | `vi = blackro.meanfield_vi(model, optimizer=optax.adam(1e-2), num_steps=...); result = vi.run(rng_key, *model_args)` |
| Posterior draws and the log evidence | `blackro.adaptive_tempered_smc(model, num_particles=...).run(rng_key, *model_args), or blackro.nss(model).run(...)` |
| ArviZ DataTree of an MCMC run | `arviz.from_numpyro(mcmc), with extra_fields=("num_steps", "energy") for the sample stats` |
| ArviZ DataTree of a run that is not MCMC | `arviz.from_numpyro(blackro.inference_adapter(model, result.samples, model_args=...)), then arviz.summary(idata, sample_dims=["sample"], kind="stats")` |
| A sampler or an approximation of your own | `blackro.BlackJAXKernel(model, algorithm, adaptation, **parameters) for MCMC, blackro.VI(model, fit, draw) for an approximation, blackro.prior_and_likelihood(...) for the inputs of a particle sampler` |

## API overview

### MCMC

One entry per BlackJAX sampler. Each returns a kernel for numpyro.infer.MCMC.

- `mcmc.nuts`
- `mcmc.hmc`
- `mcmc.mclmc`
- `mcmc.adjusted_mclmc`
- `mcmc.adjusted_mclmc_dynamic`
- `mcmc.mhmc`
- `mcmc.dhmc`
- `mcmc.dmhmc`
- `mcmc.rmhmc`
- `mcmc.ghmc`
- `mcmc.mala`
- `mcmc.barker`
- `mcmc.rmh`
- `mcmc.irmh`
- `mcmc.additive_step_random_walk`
- `mcmc.slice_sampling`
- `mcmc.coordinate_slice`
- `mcmc.gist_step_size`
- `mcmc.gist_trajectory_length`
- `mcmc.elliptical_slice`
- `mcmc.mgrad_gaussian`
- `mcmc.laplace_hmc`
- `mcmc.laplace_mhmc`
- `mcmc.laplace_dhmc`
- `mcmc.laplace_dmhmc`

### The kernel

The NumPyro kernel behind every MCMC entry, for a sampler or an adaptation without one.

- `mcmc.BlackJAXKernel`
- `mcmc.KernelState`

### Adaptation

BlackJAX tuners whose call shape does not fit the kernel as they are.

- `adaptation.mclmc_adaptation`
- `adaptation.adjusted_mclmc_adaptation`
- `adaptation.adjusted_mclmc_dynamic_adaptation`
- `adaptation.chees_adaptation`

### Stochastic gradient MCMC

BlackJAX's stochastic gradient samplers, with the minibatch picked by the model.

- `sgmcmc.sgld`
- `sgmcmc.sghmc`
- `sgmcmc.sgnht`
- `sgmcmc.csgld`
- `sgmcmc.keyed_minibatch`

### Variational inference

BlackJAX's approximations behind an object with run, a NumPyro guide and a result.

- `vi.meanfield_vi`
- `vi.fullrank_vi`
- `vi.pathfinder`
- `vi.multipathfinder`
- `vi.svgd`
- `vi.VI`
- `vi.VIResult`

### Sequential Monte Carlo

BlackJAX's tempering algorithms, with posterior draws and the log evidence.

- `smc.tempered_smc`
- `smc.adaptive_tempered_smc`
- `smc.persistent_sampling_smc`
- `smc.adaptive_persistent_sampling_smc`
- `smc.inner_kernel_tuning`
- `smc.pretuning`
- `smc.SMC`
- `smc.SMCResult`

### Nested sampling

BlackJAX's nested samplers, with posterior draws and the log evidence.

- `ns.nss`
- `ns.nsswig`
- `ns.NS`
- `ns.NSResult`

### Utilities

The way to ArviZ, the inputs of the particle samplers, and the checks the entries share.

- `util.inference_adapter`
- `util.prior_and_likelihood`
- `util.minibatch_model`
- `util.mark_unconverged`
- `util.keywords`
- `util.check_keywords`

### Types

Type aliases of the signatures.

- `typing.Model`
- `typing.InitStrategy`
- `typing.Position`
- `typing.Sites`
- `typing.LogDensityFn`
- `typing.Algorithm`
- `typing.Adaptation`
- `typing.ResamplingFn`
- `typing.StepFn`
- `typing.InitFn`

### Names

Names and constants shared with NumPyro and BlackJAX.

- `names.Field`
- `names.Info`
- `names.State`
- `names.SiteType`
- `names.Parameter`
- `names.Tempering`
- `names.DEFAULT`
- `names.SAMPLE_DIM`
- `names.POSTPROCESS_SEED`
- `names.ADAPTATION_NUM_STEPS`
- `names.SMC_MIN_PARTICLES`
- `names.SAME_MATRIX_TOLERANCE`
- `names.NS_LIVE_PER_DELETE`
- `names.NS_MIN_INNER_STEPS`
- `names.NS_INNER_STEPS_PER_DIMENSION`
- `names.NS_VOLUME_PATHS`
- `names.MCLMC_PRECONDITIONER_DIVISOR`
- `names.ADJUSTED_MCLMC_MIN_STEPS`

## Gotchas

1. num_warmup of MCMC is the budget of the adaptation: the adaptation runs inside the kernel's init and the loop then skips num_warmup iterations. Without an adaptation it is ordinary burn-in.
2. Parameters keep BlackJAX's names (target_acceptance_rate, max_num_doublings, is_mass_matrix_diagonal). With the default tuner of an entry, a keyword goes to every place that names it: integrator reaches the tuner and the sampler, and a parameter that the tuner sets raises TypeError. With BlackJAXKernel and an adaptation of your own, give such a setting to both yourself.
3. A wrong call fails when the entry is built: a keyword BlackJAX does not have (NumPyro's target_accept_prob), a missing required parameter, a parameter the default tuner sets (step_size), an unknown adaptation.
4. An entry with a default tuner needs num_warmup > 0. For fixed parameters pass adaptation=None with the parameters of the sampler, and init_params near the mode.
5. A dense inverse mass matrix from an adaptation (is_mass_matrix_diagonal=False, blackjax.pathfinder_adaptation) is factored at every draw, at a cost cubic in the dimension of the model, and the window adaptation also factors it at every warmup step: for a model of a few hundred dimensions or more use blackjax.window_adaptation_low_rank.
6. hmc needs num_integration_steps, and adjusted_mclmc needs target (the acceptance rate to tune for; BlackJAX's own callers use 0.9).
7. hmc with the default tuner can stand still at an acceptance rate near 1 when num_integration_steps times the tuned step size is near a full period. Check the effective sample size.
8. mclmc, adjusted_mclmc and adjusted_mclmc_dynamic need standardized data or a start near the mode, and zero divergences do not mean that the chain moved or converged: check r_hat and the effective sample size.
9. mgrad_gaussian with covariance and cov_svd needs both of the same matrix. A schedule of tempered_smc must not decrease and must end at exactly 1.
10. elliptical_slice raises in single precision: call jax.config.update("jax_enable_x64", True) first.
11. The result of an SMC or nested sampling run has converged. When it is False, the draws are marked (NaN for floating-point sites) and are not a posterior.
12. The guide of a variational entry (vi.guide) exists after the first run and takes result.params of one run. svgd has no guide. A compiled run on a model without a valid start returns NaN draws and NaN params.
13. blackjax.orbital_hmc, blackjax.schrodinger_follmer and blackjax.partial_posteriors_smc have no entry, because BlackJAX's own result is wrong or limited for them.
14. To continue from mcmc.last_state use the same kernel object or pickle the whole MCMC object.
15. Stochastic gradient samplers reject discrete latent sites and latent sites inside a subsampled plate with ValueError.
16. blackjax.csgld with zeta > 0 samples a flattened density: its draws are not posterior draws.

## Best practices

- Run several chains with chain_method="vectorized", or call numpyro.set_host_device_count(n) for parallel chains before importing blackjax or blackro (BlackJAX starts the JAX backend at import, and the call has no effect after that).
- Write integers with four or more digits with underscores (1_000) and thread PRNG keys explicitly with jax.random.split.

## Resources

- [Full documentation](https://juanitorduz.github.io/blackro/)
- [llms.txt](llms.txt) — Indexed API reference for LLMs
- [llms-full.txt](llms-full.txt) — Comprehensive documentation for LLMs
- [Source code](https://github.com/juanitorduz/blackro)
