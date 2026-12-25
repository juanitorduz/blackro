# vi.svgd()

Stein variational gradient descent, `blackjax.svgd` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/vi.py#L567-L658)

``` python
vi.svgd(
    model,
    *,
    optimizer,
    num_steps,
    num_particles=200,
    kernel_parameters=None,
    init_strategy=init_to_uniform,
    **parameters,
)
```

A set of particles moves toward the posterior while a kernel keeps them apart. The particles after the last step are the posterior draws.

## Parameters

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites.

`optimizer: GradientTransformation`  
Optax optimizer that applies the update of the particles. It has no default. A choice that worked on a small regression is `optax.adam(optax.cosine_decay_schedule(0.1, num_steps), b2=0.9)`.

`num_steps: int`  
Number of updates of the particles.

`num_particles: int = 200`  
Number of particles, which is the number of posterior draws.

`kernel_parameters: dict[str, Any] | None = None`  
Starting parameters of the kernel, which BlackJAX takes in [init](../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel.init). `None` is BlackJAX's default, `{"length_scale": 1.0}`. The entry passes a copy, because BlackJAX writes the tuned value into the dictionary that it gets.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy for the starting particles.

`**parameters: Any`  
Other arguments of `blackjax.svgd`: `kernel`, `update_kernel_parameters`.

## Returns

`VI`  
`result.info` is the mean log density of the particles after every step. BlackJAX reports nothing itself. The run is done when this curve is flat.

## Raises

`TypeError`  
If `blackjax.svgd` does not take a keyword.

## Notes

- **No guide.** The particles are the draws, so there is no distribution to draw from again, and `vi.guide` raises. Use `Predictive(model, posterior_samples=result.samples)` for predictions and [inference_adapter](../reference/util.inference_adapter.md#blackro.util.inference_adapter) for ArviZ.
- **The standard deviations are too small with few particles:** by about $`10\%`$ with 50 particles and $`5\%`$ with 200 on a regression with three sites. More steps do not change that.
- **A step costs time proportional to the square of `num_particles`.**

## Examples

``` python
optimizer = optax.adam(optax.cosine_decay_schedule(0.1, 1_000), b2=0.9)
result = blackro.svgd(model, optimizer=optimizer, num_steps=1_000).run(random.key(0), x, y)
predictive = Predictive(model, posterior_samples=result.samples)
```
