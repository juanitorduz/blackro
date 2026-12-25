# util.inference_adapter()

Wrap the draws of one run that is not MCMC for `arviz.from_numpyro`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/util.py#L137-L208)

``` python
util.inference_adapter(
    model,
    samples,
    *,
    model_args=(),
    model_kwargs=None,
)
```

ArviZ must be installed. `import blackro` does not import it.

## Parameters

`model: Model`  
NumPyro model that the draws belong to.

`samples: Sites`  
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
If a site does not have its shape in the model after one leading axis, for example in the draws of a `jax.vmap` over keys. Convert each run on its own.

`ImportError`  
If ArviZ is not installed.

## Notes

The draws have no chains, so `arviz.summary` needs `sample_dims=["sample"]` and `kind="stats"`.

## Examples

``` python
result = blackro.adaptive_tempered_smc(model, num_particles=1_000).run(random.key(0), x, y)
adapter = blackro.inference_adapter(model, result.samples, model_args=(x, y))
idata = arviz.from_numpyro(adapter, log_likelihood=True)
arviz.summary(idata, sample_dims=["sample"], kind="stats")
```
