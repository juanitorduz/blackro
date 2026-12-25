# util.inference_adapter()

Wrap the draws of one run that is not MCMC for `arviz.from_numpyro`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/util.py#L142-L213)

``` python
util.inference_adapter(
    model,
    samples,
    *,
    model_args=(),
    model_kwargs=None,
)
```

This is the route of the ArviZ guide "Extending NumPyro Conversion to other Inference Objects". ArviZ is imported when the function is called, so it must be installed then, and `import blackro` does not need it.

## Parameters

`model: Callable[…, Any]`  
NumPyro model that the draws belong to.

`samples: dict[str, Array]`  
The sites of the model with one leading axis, the draws: `result.samples` of a variational, SMC or nested sampling run.

`model_args: tuple[Any, …] = ()`  
Positional arguments of the model.

`model_kwargs: dict[str, Any] | None = None`  
Keyword arguments of the model.

## Returns

`arviz_base.NumPyroInferenceAdapter`  
An adapter with the one sample dimension `"sample"`.

## Raises

`ValueError`  
If a site does not have the shape that the model gives it after one leading axis, as the draws of a `jax.vmap` over keys do. Convert each run on its own.

## Notes

The tree has one [sample](../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel.sample) dimension and no chains, so `arviz.summary` needs `sample_dims=["sample"]` and `kind="stats"`: the default diagnostics compare chains.

## Examples

``` python
result = blackro.adaptive_tempered_smc(model).run(random.key(0), x, y)
adapter = blackro.inference_adapter(model, result.samples, model_args=(x, y))
idata = arviz.from_numpyro(adapter, log_likelihood=True)
arviz.summary(idata, sample_dims=["sample"], kind="stats")
```
