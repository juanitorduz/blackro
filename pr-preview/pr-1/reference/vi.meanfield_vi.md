# vi.meanfield_vi()

Mean-field variational inference, `blackjax.meanfield_vi` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L279-L342)

``` python
vi.meanfield_vi(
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

The approximation is a Gaussian with a diagonal covariance on the unconstrained space.

## Parameters

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites.

`optimizer: GradientTransformation`  
Optax optimizer of the objective. It has no default: a learning rate that suits one model does not suit the next.

`num_steps: int`  
Number of optimization steps.

`num_samples: int = 100`  
Number of draws that estimate the objective at every step, as in BlackJAX.

`num_draws: int = 1000`  
Number of posterior draws of a run.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy for the start.

`**parameters: Any`  
Other arguments of `blackjax.meanfield_vi`: `objective`, `stl_estimator`.

## Returns

`VI`  
`result.info.elbo` holds the objective of every step.

## Raises

`TypeError`  
If `blackjax.meanfield_vi` does not take a keyword.

## Notes

A diagonal covariance cannot hold the correlations of the posterior, and the objective makes the approximation narrower than the posterior where sites are correlated.

## Examples

``` python
vi = blackro.meanfield_vi(model, optimizer=optax.adam(1e-2), num_steps=5_000)
result = vi.run(random.key(0), x, y)
posterior = Predictive(vi.guide, params=result.params, num_samples=1_000)(random.key(1), x, y)
```
