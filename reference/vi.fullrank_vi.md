# vi.fullrank_vi()

Full-rank variational inference, `blackjax.fullrank_vi` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/vi.py#L376-L435)

``` python
vi.fullrank_vi(
    model,
    *,
    optimizer,
    num_steps,
    num_samples=100,
    num_draws=1000,
    init_strategy=init_to_uniform,
    **parameters,
)
```

The approximation is a Gaussian with a full covariance on the unconstrained space. BlackJAX starts it with a unit covariance, so it can need many more steps than [meanfield_vi](../reference/vi.meanfield_vi.md#blackro.vi.meanfield_vi) when the posterior is narrow.

## Parameters

`model: Model`  
NumPyro model with continuous latent sites.

`optimizer: GradientTransformation`  
Optax optimizer of the objective, for example `optax.adam(1e-2)`.

`num_steps: int`  
Number of optimization steps.

`num_samples: int = 100`  
Number of draws that estimate the objective at every step, as in BlackJAX.

`num_draws: int = 1000`  
Number of posterior draws of a run.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy, which only checks that the model has a valid start. BlackJAX starts the approximation at a mean of zero.

`**parameters: Any`  
Other arguments of `blackjax.fullrank_vi`: `objective`, `stl_estimator`.

## Returns

`VI`  
`result.info.elbo` holds the objective of every step.

## Raises

`TypeError`  
If `blackjax.fullrank_vi` does not take a keyword.

## Examples

``` python
vi = blackro.fullrank_vi(model, optimizer=optax.adam(1e-2), num_steps=5_000)
result = vi.run(random.key(0), x, y)
```
