# util.prior_and_likelihood()

Split a model into what BlackJAX's SMC and nested samplers consume.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/util.py#L25-L114)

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

`model: Callable[…, Any]`  
NumPyro model with continuous latent sites and proper priors.

`num_particles: int`  
Number of prior draws.

`model_args: tuple[Any, …] = ()`  
Positional arguments of the model.

`model_kwargs: dict[str, Any] | None = None`  
Keyword arguments of the model.

## Returns

`tuple`  
`(particles, logprior_fn, loglikelihood_fn)`. `particles` are prior draws with a leading axis; the two functions take a single position.

## Raises

`ValueError`  
If the model has discrete latent sites, or a prior that cannot be sampled.

## Examples

Nested sampling. blackro supplies the three inputs, BlackJAX the loop, and NumPyro the map back to the constrained sites:

``` python
particles, logprior_fn, loglikelihood_fn = prior_and_likelihood(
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
samples = constrain_fn(model, (x, y), {}, draws, return_deterministic=True, batch_ndims=1)
```
