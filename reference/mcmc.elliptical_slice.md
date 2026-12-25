# mcmc.elliptical_slice()

Run `blackjax.elliptical_slice` on a NumPyro model. Needs double precision.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/mcmc.py#L1845-L1917)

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

Elliptical slice sampling moves on ellipses of a reference Gaussian and has no parameter to tune. BlackJAX takes the Gaussian and the rest of the log density, which the entry computes as the log density of the model minus that of the Gaussian. Any Gaussian gives the posterior, and one near the posterior mixes fastest.

## Parameters

`model: Model`  
NumPyro model.

`adaptation: Adaptation | None = None`  
`None`, or a function `logdensity_fn -> AdaptationAlgorithm` that returns `mean` and `cov`. BlackJAX has no tuner for this sampler.

`init_strategy: InitStrategy = init_to_uniform`  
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

`ValueError`  
If `adaptation` is neither `None` nor a function.

## Notes

- The run raises `ValueError` in single precision, where BlackJAX's slice loop can run without end: a large log density absorbs the small term that the loop compares with. Call `jax.config.update("jax_enable_x64", True)` first.
- An adaptation must return the Gaussian that it built its state with. With another one the slice loop can also run without end.
- Without `mean` and `cov`, every latent site must have a `Normal` or `MultivariateNormal` prior whose parameters do not depend on another latent site. Any other model raises in the first run.
- A narrow Gaussian needs a start inside it. Pass `init_params`.
