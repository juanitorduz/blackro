# vi.pathfinder()

Pathfinder, `blackjax.pathfinder` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/vi.py#L438-L509)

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

`model: Model`  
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

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy for the start.

## Returns

`VI`  
`result.info.path` holds the Gaussian of every point of the path.

## Notes

- One path is a rough approximation that depends on the start. Use it for a first look or for a start of MCMC, and [multipathfinder](../reference/vi.multipathfinder.md#blackro.vi.multipathfinder) when you need the draws.
- BlackJAX's `lbfgs_kwargs` is not available, because BlackJAX passes it to a function that does not take it.

## Examples

``` python
result = blackro.pathfinder(model).run(random.key(0), x, y)
```
