# vi.svgd()

Stein variational gradient descent, `blackjax.svgd` on a model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/vi.py#L592-L679)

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

`model: Model`  
NumPyro model with continuous latent sites.

`optimizer: GradientTransformation`  
Optax optimizer that applies the update of the particles, for example `optax.adam(optax.cosine_decay_schedule(0.1, num_steps), b2=0.9)`.

`num_steps: int`  
Number of updates of the particles.

`num_particles: int = 200`  
Number of particles, which is the number of posterior draws.

`kernel_parameters: dict[str, Any] | None = None`  
Starting parameters of the kernel, which BlackJAX takes when it builds its first state. `None` is BlackJAX's default.

`init_strategy: InitStrategy = init_to_uniform`  
NumPyro initialization strategy for the starting particles, which must differ.

`**parameters: Any`  
Other arguments of `blackjax.svgd`: `kernel`, `update_kernel_parameters`.

## Returns

`VI`  
`result.info` is the mean log density of the particles after every step. BlackJAX reports nothing itself. The run is done when this curve is flat.

## Raises

`TypeError`  
If `blackjax.svgd` does not take a keyword.

## Notes

- `vi.guide` raises, because the particles are the draws and there is no distribution to draw from. Use `Predictive(model, posterior_samples=result.samples)` for predictions and [inference_adapter](../reference/util.inference_adapter.md#blackro.util.inference_adapter) for ArviZ.
- Few particles give standard deviations that are too small, and more steps do not help.
- The cost of a step grows with the square of `num_particles`.

## Examples

``` python
optimizer = optax.adam(optax.cosine_decay_schedule(0.1, 1_000), b2=0.9)
result = blackro.svgd(model, optimizer=optimizer, num_steps=1_000).run(random.key(0), x, y)
predictive = Predictive(model, posterior_samples=result.samples)
```
