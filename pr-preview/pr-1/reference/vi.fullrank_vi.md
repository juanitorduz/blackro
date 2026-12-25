# vi.fullrank_vi()

Full-rank variational inference, `blackjax.fullrank_vi` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L393-L454)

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

The approximation is a Gaussian with a full covariance on the unconstrained space. BlackJAX starts it with a unit covariance, so it needs more steps than the mean-field form when the posterior is narrow: on a regression with three sites and 100 rows, with `optax.adam(1e-2)`, it matched the posterior at 10,000 steps and not at 5,000, where the mean-field form matched at 500.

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
