# vi.multipathfinder()

Multi-path Pathfinder, `blackjax.multipathfinder` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/vi.py#L512-L589)

``` python
vi.multipathfinder(
    model,
    *,
    num_paths,
    num_samples=200,
    maxiter=30,
    maxcor=10,
    maxls=1000,
    gtol=1e-08,
    ftol=1e-05,
    num_draws=1000,
    init_strategy=init_to_uniform,
)
```

Pathfinder runs from `num_paths` starts. Every path contributes `num_samples` draws to a pool, and the posterior draws are resampled from the pool with Pareto-smoothed importance weights, which corrects the Gaussian of each path toward the posterior.

## Parameters

`model: Model`  
NumPyro model with continuous latent sites.

`num_paths: int`  
Number of starts, each with its own path.

`num_samples: int = 200`  
Number of draws of every path: they estimate the objective along the path, and they are the share of the path in the pool.

`maxiter: int = 30`  
Maximum number of L-BFGS iterations of a path.

`maxcor: int = 10`  
Number of past iterations that L-BFGS keeps.

`maxls: int = 1000`  
Maximum number of line search steps of one iteration.

`gtol: float = 1e-08`  
L-BFGS stops when the norm of the gradient is below this value.

`ftol: float = 1e-05`  
L-BFGS stops when the relative change of the objective is below this value.

`num_draws: int = 1000`  
Number of posterior draws of a run.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy for the starts.

## Returns

`VI`  
`result.info.path` holds the best Gaussian of every path, the same as `result.state.path_states`, and `result.state` the pool with its log densities.

## Notes

- The draws are picked from the pool with replacement, so some repeat. A larger `num_samples` gives more distinct draws.
- BlackJAX evaluates the log density of all draws of all paths at every L-BFGS iteration at once, so the memory grows with `num_paths * num_samples`.
- The guide resamples from the same pool, which is stored in `result.params`.

## Examples

``` python
result = blackro.multipathfinder(model, num_paths=4).run(random.key(0), x, y)
```
