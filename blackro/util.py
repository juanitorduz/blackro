"""NumPyro model to the inputs of BlackJAX's particle samplers.

SMC and nested sampling do not produce chains, so `numpyro.infer.MCMC` cannot drive them, and
BlackJAX leaves their loops to the caller. What goes wrong in hand-written glue is not the loop
but its inputs, which this module builds.
"""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jax import Array, random
from numpyro.handlers import block, seed, trace
from numpyro.infer import init_to_sample
from numpyro.infer.util import (
    compute_log_probs,
    constrain_fn,
    initialize_model,
    potential_energy,
)

from blackro.names import SiteType


def prior_and_likelihood(
    rng_key: Array,
    model: Callable[..., Any],
    num_particles: int,
    model_args: tuple[Any, ...] = (),
    model_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, Array], Callable[..., Array], Callable[..., Array]]:
    """Split a model into what BlackJAX's SMC and nested samplers consume.

    Everything lives in the unconstrained space. Observed sites and `numpyro.factor` count as
    likelihood; the Jacobian of the constraining transforms belongs to the prior.

    Parameters
    ----------
    rng_key
        PRNG key for the particles.
    model
        NumPyro model with continuous latent sites and proper priors.
    num_particles
        Number of prior draws.
    model_args
        Positional arguments of the model.
    model_kwargs
        Keyword arguments of the model.

    Returns
    -------
    tuple
        `(particles, logprior_fn, loglikelihood_fn)`. `particles` are prior draws with a
        leading axis; the two functions take a single position.

    Raises
    ------
    ValueError
        If the model has discrete latent sites, or a prior that cannot be sampled.

    Examples
    --------
    Nested sampling. blackro supplies the three inputs, BlackJAX the loop, and NumPyro the map
    back to the constrained sites:

    ```python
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
    """
    model_kwargs = model_kwargs or {}
    key_trace, key_particles = random.split(rng_key)
    try:
        model_trace = trace(seed(model, key_trace)).get_trace(*model_args, **model_kwargs)
    except NotImplementedError as error:
        msg = "prior_and_likelihood needs proper priors: a site of the model cannot be sampled"
        raise ValueError(msg) from error
    samples = {k: site for k, site in model_trace.items() if site["type"] == SiteType.SAMPLE}
    observed = [name for name, site in samples.items() if site["is_observed"]]
    discrete = [n for n in samples if n not in observed and samples[n]["fn"].support.is_discrete]
    if discrete:
        msg = f"cannot split a model with discrete latent sites {discrete}"
        raise ValueError(msg)
    # Hiding the model's own observed sites keeps the Jacobian factors NumPyro adds as observed.
    prior = block(model, hide=observed)
    # On the full model, NumPyro would reject draws with zero likelihood and bias the evidence.
    particles = initialize_model(
        random.split(key_particles, num_particles),
        prior,
        init_strategy=init_to_sample,
        model_args=model_args,
        model_kwargs=model_kwargs,
        validate_grad=False,
    ).param_info.z

    def logprior_fn(z: dict[str, Array]) -> Array:
        return -potential_energy(prior, model_args, model_kwargs, z)

    def loglikelihood_fn(z: dict[str, Array]) -> Array:
        sites = constrain_fn(model, model_args, model_kwargs, z)
        log_probs, _ = compute_log_probs(model, model_args, model_kwargs, sites)
        return sum((log_probs[name] for name in observed), start=jnp.zeros(()))

    return particles, logprior_fn, loglikelihood_fn
