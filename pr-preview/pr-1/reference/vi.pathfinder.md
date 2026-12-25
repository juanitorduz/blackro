# vi.pathfinder()

Pathfinder, `blackjax.pathfinder` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L408-L480)

``` python
vi.pathfinder(
    model,
    *,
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

L-BFGS walks from the start toward the mode. Every point of the path gives a Gaussian from the curvature that L-BFGS has estimated so far, and the one with the best objective is the approximation. The defaults are BlackJAX's.

## Parameters

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites.

`num_samples: int = 200`  
Number of draws that estimate the objective at every point of the path.

`maxiter: int = 30`  
Maximum number of L-BFGS iterations.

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
NumPyro initialization strategy for the start.

## Returns

`VI`  
`result.info.path` holds the Gaussian of every point of the path.

## Notes

- **One path is a rough approximation, and it depends on the start.** On a regression with three sites and 100 rows, over 100 keys, the median error of a posterior mean was 0.2 posterior standard deviations and the worst was 1.6. The median error of a posterior standard deviation was $`7\%`$ and the worst was $`43\%`$. Use [multipathfinder](../reference/vi.multipathfinder.md#blackro.vi.multipathfinder) when the draws are the result, and this entry for a fast first look or a start for MCMC.
- **BlackJAX's `lbfgs_kwargs` is not an argument here.** BlackJAX passes these keywords to an L-BFGS function that takes none, so every value fails.

## Examples

``` python
result = blackro.pathfinder(model).run(random.key(0), x, y)
```
