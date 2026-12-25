# mcmc.mgrad_gaussian()

Run `blackjax.mgrad_gaussian` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L1772-L1861)

``` python
mcmc.mgrad_gaussian(
    model,
    *,
    adaptation=None,
    init_strategy=init_to_uniform,
    cross_chain=False,
    validate_grad=True,
    **parameters,
)
```

The marginal sampler for latent Gaussian models proposes with the gradient of the factor of the density that is not Gaussian. The entry builds that factor as [elliptical_slice()](../reference/mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice) does.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`adaptation: Callable[…, AdaptationAlgorithm] | None = None`  
`None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner for this sampler.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`cross_chain: bool = False`  
Hand all chains to one adaptation. Needs `chain_method="vectorized"`.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients.

`**parameters: Any`  
Parameters of `blackjax.mgrad_gaussian` under BlackJAX's names: `step_size`, and the reference Gaussian as `covariance` or `cov_svd`. `mean` is zero when left out, and BlackJAX needs `covariance` next to it. They are over the unconstrained position, flattened with `jax.flatten_util.ravel_pytree` (sites in alphabetical order). Without a covariance the Gaussian is the prior, which is read from the model in the first run.

## Returns

`BlackJAXKernel`  
A kernel for `numpyro.infer.MCMC`.

## Raises

`TypeError`  
If a keyword is not one of BlackJAX's, or `mean` comes without `covariance`.

`ValueError`  
If `covariance` and `cov_svd` are both given and their difference is more than a thousandth of the norm of `covariance`.

## Notes

- **`covariance` and `cov_svd` must be the same matrix.** BlackJAX samples with `cov_svd` and the entry subtracts the Gaussian of `covariance`, so two matrices give a wrong posterior. The check when the entry is built compares norms: it does not see a difference in a direction of small variance, and it does not see what an adaptation returns.
- **The step size is found by hand.** BlackJAX's default of 1 fits a density on the scale of its Gaussian. On the regression model of the tests the sampler matched at 0.003 to 0.005 and accepted less than 1% of the proposals a decade above. Aim for an acceptance rate near one half.
- **The chain needs a start near the mode.** Pass `init_params`.
- **The covariance is dense:** BlackJAX decomposes it, at a cost cubic in the dimension.
- **Reading the prior needs fixed normal priors,** as for [elliptical_slice()](../reference/mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice).
- [potential_energy](../reference/blackro.mcmc.KernelState.potential_energy.md) is minus the factor that is not Gaussian, not the joint density.
