# sgmcmc.minibatch_model()

Return the model to evaluate with a fresh key, or one that raises when that is unsafe.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/sgmcmc.py#L97-L130)

``` python
sgmcmc.minibatch_model(
    model,
    model_trace,
)
```

Two shapes of model give a wrong posterior with minibatches and no error. A discrete latent site would be drawn from its prior instead of summed out. A latent site inside a subsampled plate would meet other rows of the data at every step. For both, the returned model raises `ValueError` when it is called. It does not raise here, because exact samplers handle the same models correctly. `param` and `mutable` sites keep the value they have in the trace.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`model_trace: dict[str, Any]`  
A trace of `model`, for example `numpyro.infer.util.initialize_model(...).model_trace`.

## Returns

`Callable`  
The model with its `param` sites fixed, or a function that raises `ValueError`.
