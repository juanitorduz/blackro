# util.minibatch_model()

Return the model to evaluate with a fresh key, or one that raises when that is unsafe.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/util.py#L239-L272)

``` python
util.minibatch_model(
    model,
    model_trace,
)
```

A minibatch gives a wrong posterior with a discrete latent site, which would be drawn from its prior, and with a latent site inside a subsampled plate, which would meet other rows at every step. The returned model then raises `ValueError` when it is called. This function does not raise, because exact samplers handle the same models. `param` and `mutable` sites keep the value that they have in the trace.

## Parameters

`model: Model`  
NumPyro model.

`model_trace: dict[str, Any]`  
A trace of `model`, for example `numpyro.infer.util.initialize_model(...).model_trace`.

## Returns

`Callable`  
The model with its `param` sites fixed, or a function that raises `ValueError`.
