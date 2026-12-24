---
name: blackro
description: >-
  Run BlackJAX samplers on NumPyro models with NumPyro's MCMC. Use when writing
  Python code that uses the blackro package.
license: Apache-2.0
compatibility: Requires Python >=3.12.
---

# blackro

Run BlackJAX samplers on NumPyro models with NumPyro's MCMC.

## Installation

```bash
pip install blackro
```

## When to use what

| Need | Use |
|------|-----|
| NUTS on a NumPyro model with BlackJAX | `MCMC(blackro.NUTS(model), num_warmup=..., num_samples=...)` |
| Microcanonical Langevin Monte Carlo | `MCMC(blackro.MCLMC(model), ...) on standardized data` |
| Any other BlackJAX MCMC sampler | `blackro.BlackJAXKernel(model, blackjax.<sampler>, **parameters)` |
| Another BlackJAX adaptation | `blackro.BlackJAXKernel(model, blackjax.nuts, functools.partial(blackjax.window_adaptation_low_rank, blackjax.nuts))` |
| Stochastic gradient MCMC with minibatches | `blackro.keyed_minibatch(blackjax.sgld(jax.grad(logdensity_fn)), step_size=...) inside the algorithm function of BlackJAXKernel` |
| Inputs for BlackJAX SMC or nested sampling | `blackro.prior_and_likelihood(rng_key, model, num_particles, model_args)` |
| ArviZ DataTree of a run | `arviz.from_numpyro(mcmc), with extra_fields=("num_steps", "energy") for the sample stats` |

## API overview

### Kernels

NumPyro MCMC kernels that run a BlackJAX sampler, and the state they carry.

- `mcmc.BlackJAXKernel`
- `mcmc.NUTS`
- `mcmc.MCLMC`
- `mcmc.KernelState`

### Adaptation

Warmup routines beyond the ones BlackJAX ships.

- `adaptation.mclmc_adaptation`

### Stochastic gradient MCMC

Minibatch support for BlackJAX's stochastic gradient samplers.

- `sgmcmc.keyed_minibatch`
- `sgmcmc.minibatch_model`

### SMC and nested sampling

Inputs that BlackJAX's SMC and nested sampling algorithms take from a NumPyro model.

- `util.prior_and_likelihood`

### Names

Names and constants shared with NumPyro and BlackJAX.

- `names.Field`
- `names.Info`
- `names.State`
- `names.SiteType`
- `names.MCLMC_BUDGET_FACTOR`
- `names.POSTPROCESS_SEED`

## Gotchas

1. num_warmup of MCMC is the budget of the adaptation: the adaptation runs inside the kernel's init and the loop then skips num_warmup iterations. Without an adaptation it is ordinary burn-in.
2. Parameters keep BlackJAX's names (target_acceptance_rate, max_num_doublings, is_mass_matrix_diagonal). A parameter that the user fixes and the adaptation also returns raises TypeError. A setting the adaptation does not return, such as integrator, goes to both the sampler and the adaptation.
3. NUTS and MCLMC need num_warmup > 0. For fixed parameters use BlackJAXKernel(model, blackjax.nuts, step_size=..., inverse_mass_matrix=...) and pass init_params near the mode.
4. MCLMC needs standardized data or a start near the mode, and zero divergences do not mean that it converged: check r_hat and the effective sample size.
5. To continue from mcmc.last_state use the same kernel object or pickle the whole MCMC object.
6. Stochastic gradient samplers reject discrete latent sites and latent sites inside a subsampled plate with ValueError.
7. blackjax.csgld with zeta > 0 samples a flattened density: its draws are not posterior draws.

## Best practices

- Run several chains with chain_method="vectorized", or call numpyro.set_host_device_count(n) for parallel chains before importing blackjax or blackro (BlackJAX starts the JAX backend at import, and the call has no effect after that).
- Write integers with four or more digits with underscores (1_000) and thread PRNG keys explicitly with jax.random.split.

## Resources

- [Full documentation](https://juanitorduz.github.io/blackro/)
- [llms.txt](llms.txt) — Indexed API reference for LLMs
- [llms-full.txt](llms-full.txt) — Comprehensive documentation for LLMs
- [Source code](https://github.com/juanitorduz/blackro)
