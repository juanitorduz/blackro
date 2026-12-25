# vi.multipathfinder()

Multi-path Pathfinder, `blackjax.multipathfinder` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L483-L564)

``` python
vi.multipathfinder(
    model,
    *,
    num_paths,
    num_samples=None,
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

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites.

`num_paths: int`  
Number of starts, each with its own path.

`num_samples: int | None = None`  
Number of draws of every path: they estimate the objective along the path, and they are the share of the path in the pool. `None` sizes the pool from `num_draws`, at 10 times `num_draws` over all paths and at least BlackJAX's default of 200 draws per path.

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

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy for the starts.

## Returns

`VI`  
`result.info.path` holds the Gaussians of every point of every path, and `result.state` the pool with its log densities.

## Notes

- **The draws repeat.** They are picked from the pool with replacement, so the number of distinct draws is below `num_draws`, and it falls when few draws of the pool carry most of the weight. With BlackJAX's default of 200 draws per path and 4 paths, about half of 1,000 draws are distinct; this is why the default pool is larger here.
- **The guide resamples from the same pool,** which is stored in `result.params`.
- **The log density is evaluated once per draw of every path at every L-BFGS iteration,** so a large `num_samples` costs time in proportion.

## Examples

``` python
result = blackro.multipathfinder(model, num_paths=4).run(random.key(0), x, y)
```
