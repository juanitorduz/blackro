# util.prior_and_likelihood()

Split a model into what BlackJAX's SMC and nested samplers consume.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/util.py#L27-L134)

``` python
util.prior_and_likelihood(
    rng_key,
    model,
    num_particles,
    model_args=(),
    model_kwargs=None,
)
```

Everything lives in the unconstrained space. Observed sites and `numpyro.factor` count as likelihood; the Jacobian of the constraining transforms belongs to the prior.

## Parameters

`rng_key: Array`  
PRNG key for the particles.

`model: Model`  
NumPyro model with continuous latent sites and a proper prior for each.

`num_particles: int`  
Number of prior draws.

`model_args: tuple[Any, …] = ()`  
Positional arguments of the model.

`model_kwargs: dict[str, Any] | None = None`  
Keyword arguments of the model.

## Returns

`tuple`  
`(particles, logprior_fn, loglikelihood_fn, postprocess_fn)`. `particles` are prior draws with a leading axis. The three functions take one position, and [postprocess_fn](../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel.postprocess_fn) maps it to the constrained latent sites and the deterministic sites.

## Raises

`ValueError`  
If the model has discrete latent sites, a prior that cannot be sampled, or a masked latent site.

## Notes

- A masked latent site, such as `dist.Normal(0.0, 1.0).mask(False)`, is drawn from the normal distribution and scored as flat, so its draws would not come from the prior.
- `param` and `mutable` sites keep the value that `rng_key` gives them.

## Examples

Nested sampling with BlackJAX's own loop:

``` python
particles, logprior_fn, loglikelihood_fn, postprocess_fn = prior_and_likelihood(
    random.key(0), model, 1_000, model_args=(x, y)
)
nested = blackjax.nss(logprior_fn, loglikelihood_fn, num_inner_steps=10, num_delete=50)
live, step, dead, rng_key = nested.init(particles), jax.jit(nested.step), [], random.key(1)
while live.integrator.logZ_live - live.integrator.logZ > -3:
    rng_key, key_step = random.split(rng_key)
    live, info = step(key_step, live)
    dead.append(info)
run = blackjax.ns.utils.finalise(live, dead)
draws = blackjax.ns.utils.sample(random.key(2), run, 4_000).position
samples = jax.vmap(postprocess_fn)(draws)
```
