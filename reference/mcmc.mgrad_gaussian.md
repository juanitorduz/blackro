# mcmc.mgrad_gaussian()

Run `blackjax.mgrad_gaussian` on a NumPyro model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L1920-L2004)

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

The marginal sampler for latent Gaussian models splits the log density into a reference Gaussian and the rest, as in [elliptical_slice()](../reference/mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice), and proposes with the gradient of the rest.

## Parameters

`model: Model`  
NumPyro model.

`adaptation: Adaptation | None = None`  
`None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner for this sampler.

`init_strategy: InitStrategy = init_to_uniform`  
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
If `covariance` and `cov_svd` differ by more than a thousandth of the norm of `covariance`, or if `adaptation` is neither `None` nor a function.

## Notes

- `covariance` and `cov_svd` must be the same matrix, or the posterior is wrong. The check compares norms, so it can miss a difference in a direction of small variance, and it does not see what an adaptation returns.
- Tune `step_size` by hand to an acceptance rate near one half. BlackJAX's default of 1 fits a density on the scale of its Gaussian and is often far too large.
- The chain needs a start near the mode. Pass `init_params`.
- The covariance is dense, and BlackJAX decomposes it at a cost cubic in the dimension.
- Without a covariance the priors must be fixed normal priors, as for [elliptical_slice()](../reference/mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice).
