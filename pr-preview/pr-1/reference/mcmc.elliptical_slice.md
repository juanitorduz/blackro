# mcmc.elliptical_slice()

Run `blackjax.elliptical_slice` on a NumPyro model. Needs double precision.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1691-L1769)

``` python
mcmc.elliptical_slice(
    model,
    *,
    adaptation=None,
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

Elliptical slice sampling moves on ellipses of a reference Gaussian and has no parameter to tune. BlackJAX takes the Gaussian and the factor of the density that is not Gaussian. The entry builds that factor: the log density of the model minus the log density of the Gaussian. So any Gaussian gives the posterior, and a Gaussian near the posterior mixes fastest.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Callable[…, AdaptationAlgorithm] | None = None`  
`None`, or a function `logdensity_fn -> AdaptationAlgorithm` that returns `mean` and `cov`. BlackJAX has no tuner for this sampler.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"`.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients. The sampler needs none.

`**parameters: Any`  
`mean` and `cov` of the reference Gaussian, as in BlackJAX: a vector and a matrix over the unconstrained position, flattened with `jax.flatten_util.ravel_pytree` (sites in alphabetical order). Give both or neither. Without them, and without an adaptation that returns them, the Gaussian is the prior, which is read from the model in the first run.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not `mean` or `cov`, or only one of the two is given.

## Notes

- **The run raises `ValueError` in single precision.** BlackJAX's slice loop compares the log density with a sum that rounds back to it when the log density is large, and then never ends. A compiled loop cannot be interrupted. With the prior as the Gaussian the log density that counts is the log likelihood, which grows with the data. On a linear model with three covariates and four group intercepts, started at the prior mean, the loop stopped returning in 1 of 16 chains on 2,000 rows and in 6 of 8 on 20,000, and in none in double precision; on a regression with three sites every chain returned. Call `jax.config.update("jax_enable_x64", True)` first.
- **An adaptation must return the Gaussian that it built its state with.** BlackJAX keeps the log density of the state, and with another Gaussian the slice loop did not return in 150 seconds.
- **Reading the prior needs fixed normal priors.** Every latent site must have a `Normal` or `MultivariateNormal` prior whose parameters do not depend on another latent site. Any other model raises in the first run and needs `mean` and `cov`.
- **A narrow Gaussian needs a start inside it.** Pass `init_params`.
- [potential_energy](../reference/blackro.mcmc.KernelState.potential_energy.md) is minus the factor that is not Gaussian, not the joint density.
