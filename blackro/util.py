#   Copyright 2026 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Helpers that the families share: model checks, inputs for particle samplers, ArviZ."""

import inspect
from collections.abc import Callable, Iterable
from functools import partial
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
from jax import Array, random
from numpyro.distributions import Distribution, MaskedDistribution
from numpyro.handlers import block, seed, substitute, trace
from numpyro.infer import init_to_sample
from numpyro.infer.util import (
    compute_log_probs,
    constrain_fn,
    initialize_model,
    potential_energy,
)

from blackro.names import POSTPROCESS_SEED, SAMPLE_DIM, SiteType
from blackro.typing import LogDensityFn, Model, Position, Sites

if TYPE_CHECKING:
    from arviz_base import NumPyroInferenceAdapter


def prior_and_likelihood(
    rng_key: Array,
    model: Model,
    num_particles: int,
    model_args: tuple[Any, ...] = (),
    model_kwargs: dict[str, Any] | None = None,
) -> tuple[Position, LogDensityFn, LogDensityFn, Callable[[Position], Sites]]:
    """Split a model into what BlackJAX's SMC and nested samplers consume.

    Everything lives in the unconstrained space. Observed sites and `numpyro.factor` count as
    likelihood; the Jacobian of the constraining transforms belongs to the prior.

    Parameters
    ----------
    rng_key
        PRNG key for the particles.
    model
        NumPyro model with continuous latent sites and a proper prior for each.
    num_particles
        Number of prior draws.
    model_args
        Positional arguments of the model.
    model_kwargs
        Keyword arguments of the model.

    Returns
    -------
    tuple
        `(particles, logprior_fn, loglikelihood_fn, postprocess_fn)`. `particles` are prior
        draws with a leading axis. The three functions take one position, and `postprocess_fn`
        maps it to the constrained latent sites and the deterministic sites.

    Raises
    ------
    ValueError
        If the model has discrete latent sites, a prior that cannot be sampled, or a masked
        latent site.

    Notes
    -----
    - A masked latent site, such as `dist.Normal(0.0, 1.0).mask(False)`, is drawn from the normal
      distribution and scored as flat, so its draws would not come from the prior.
    - `param` and `mutable` sites keep the value that `rng_key` gives them.

    Examples
    --------
    Nested sampling with BlackJAX's own loop:

    ```python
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
    masked = [n for n in samples if n not in observed and _is_masked(samples[n]["fn"])]
    if masked:
        msg = f"prior_and_likelihood needs a prior density for every latent site, got masked {masked}"
        raise ValueError(msg)
    fixed = (SiteType.PARAM, SiteType.MUTABLE)
    params = {name: site["value"] for name, site in model_trace.items() if site["type"] in fixed}
    # Otherwise a `param` site that starts from a function needs a PRNG key at every call.
    model = substitute(model, data=params)
    # Hide only the observed sites of the model: NumPyro adds the Jacobians as observed too.
    prior = block(model, hide=observed)
    # On `prior`, because NumPyro rejects starts with zero likelihood, which biases the evidence.
    particles = initialize_model(
        random.split(key_particles, num_particles),
        prior,
        init_strategy=init_to_sample,
        model_args=model_args,
        model_kwargs=model_kwargs,
        validate_grad=False,
    ).param_info.z

    def logprior_fn(z: Position) -> Array:
        return -potential_energy(prior, model_args, model_kwargs, z)

    def loglikelihood_fn(z: Position) -> Array:
        sites = constrain_fn(model, model_args, model_kwargs, z)
        log_probs, _ = compute_log_probs(model, model_args, model_kwargs, sites)
        return sum((log_probs[name] for name in observed), start=jnp.zeros(()))

    def postprocess_fn(z: Position) -> Sites:
        return constrain_fn(model, model_args, model_kwargs, z, return_deterministic=True)

    return particles, logprior_fn, loglikelihood_fn, postprocess_fn


def inference_adapter(
    model: Model,
    samples: Sites,
    *,
    model_args: tuple[Any, ...] = (),
    model_kwargs: dict[str, Any] | None = None,
) -> "NumPyroInferenceAdapter":
    """Wrap the draws of one run that is not MCMC for `arviz.from_numpyro`.

    ArviZ must be installed. `import blackro` does not import it.

    Parameters
    ----------
    model
        NumPyro model that the draws belong to.
    samples
        The sites of the model with one leading axis, the draws: `result.samples` of a
        variational, SMC or nested sampling run.
    model_args
        Positional arguments of the model.
    model_kwargs
        Keyword arguments of the model.

    Returns
    -------
    arviz_base.NumPyroInferenceAdapter
        An adapter with the one sample dimension `"sample"`.

    Raises
    ------
    ValueError
        If a site does not have its shape in the model after one leading axis, for example in
        the draws of a `jax.vmap` over keys. Convert each run on its own.
    ImportError
        If ArviZ is not installed.

    Notes
    -----
    The draws have no chains, so `arviz.summary` needs `sample_dims=["sample"]` and
    `kind="stats"`.

    Examples
    --------
    ```python
    result = blackro.adaptive_tempered_smc(model, num_particles=1_000).run(random.key(0), x, y)
    adapter = blackro.inference_adapter(model, result.samples, model_args=(x, y))
    idata = arviz.from_numpyro(adapter, log_likelihood=True)
    arviz.summary(idata, sample_dims=["sample"], kind="stats")
    ```
    """
    from arviz_base import NumPyroInferenceAdapter

    seeded = substitute(seed(model, POSTPROCESS_SEED), substitute_fn=init_to_sample)
    model_trace = trace(seeded).get_trace(*model_args, **(model_kwargs or {}))
    shapes = {name: jnp.shape(value) for name, value in samples.items()}
    sample_shape = next(iter(shapes.values()), ())[:1]
    wrong = {
        name: shape
        for name, shape in shapes.items()
        if name in model_trace and shape != sample_shape + jnp.shape(model_trace[name]["value"])
    }
    if wrong or not sample_shape:
        msg = f"inference_adapter takes the draws of one run, with one leading axis, got {shapes}"
        raise ValueError(msg)

    class Adapter(NumPyroInferenceAdapter):
        sample_dims = [SAMPLE_DIM]

        def get_samples(self, seed: int | None = None, **kwargs: Any) -> Any:
            return samples

    return Adapter(samples, model, model_args, model_kwargs or {}, (sample_shape[0],))


def mark_unconverged(converged: Array, value: Array) -> Array:
    """Return `value`, or a mark of the same type when a run did not converge.

    A compiled run cannot raise, so it marks its draws instead. The mark of a boolean or an
    unsigned site is an ordinary value, so test `converged` and not the draws.

    Parameters
    ----------
    converged
        Whether the run reached its end, a scalar.
    value
        Draws of one site.

    Returns
    -------
    Array
        `value` when `converged`. Otherwise `NaN` for a floating-point site, the smallest
        value of the type for an integer site, and `False` for a boolean site.
    """
    if jnp.issubdtype(value.dtype, jnp.inexact):
        missing = jnp.nan
    elif jnp.issubdtype(value.dtype, jnp.integer):
        missing = jnp.iinfo(value.dtype).min
    else:
        missing = False
    return jnp.where(converged, value, jnp.asarray(missing, value.dtype))


def minibatch_model(model: Model, model_trace: dict[str, Any]) -> Model:
    """Return the model to evaluate with a fresh key, or one that raises when that is unsafe.

    A minibatch gives a wrong posterior with a discrete latent site, which would be drawn from its
    prior, and with a latent site inside a subsampled plate, which would meet other rows at every
    step. The returned model then raises `ValueError` when it is called. This function does not
    raise, because exact samplers handle the same models. `param` and `mutable` sites keep the
    value that they have in the trace.

    Parameters
    ----------
    model
        NumPyro model.
    model_trace
        A trace of `model`, for example `numpyro.infer.util.initialize_model(...).model_trace`.

    Returns
    -------
    Callable
        The model with its `param` sites fixed, or a function that raises `ValueError`.
    """
    subsampled = {
        name
        for name, site in model_trace.items()
        if site["type"] == SiteType.PLATE and site["args"][1] not in (None, site["args"][0])
    }
    for name, site in model_trace.items():
        if site["type"] == SiteType.SAMPLE and not site["is_observed"]:
            plates = {frame.name for frame in site["cond_indep_stack"]}
            if site["fn"].support.is_discrete or plates & subsampled:
                return partial(_reject, name)
    fixed = (SiteType.PARAM, SiteType.MUTABLE)
    params = {name: site["value"] for name, site in model_trace.items() if site["type"] in fixed}
    return substitute(model, data=params)


def keywords(function: Callable[..., Any], skip: int = 1) -> dict[str, bool]:
    """Read the keywords that a BlackJAX function takes.

    Parameters
    ----------
    function
        For example `blackjax.nuts.differentiable`, the constructor behind `blackjax.nuts`.
    skip
        Number of leading parameters to leave out. The first one is the log density.

    Returns
    -------
    dict
        Maps the name of every named parameter to whether it has no default. `*args` and
        `**kwargs` are left out.
    """
    parameters = list(inspect.signature(function).parameters.values())[skip:]
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return {p.name: p.default is p.empty for p in parameters if p.kind in named}


def check_keywords(
    entry: str, given: Iterable[str], allowed: Iterable[str], required: Iterable[str] = ()
) -> None:
    """Fail for a keyword that an entry does not take, and for a required one that is missing.

    BlackJAX reports such a call only inside the compiled run.

    Parameters
    ----------
    entry
        Name of the entry, for the message.
    given
        Keywords of the call.
    allowed
        Keywords that the entry passes on.
    required
        Keywords that the call must have.

    Raises
    ------
    TypeError
        If a keyword is not in `allowed`, or one of `required` is not in `given`.
    """
    unknown = sorted(set(given) - set(allowed))
    if unknown:
        msg = f"{entry}() got unexpected keyword arguments {unknown}; it takes {sorted(allowed)}"
        raise TypeError(msg)
    missing = sorted(set(required) - set(given))
    if missing:
        msg = f"{entry}() needs the keyword arguments {missing}"
        raise TypeError(msg)


def _reject(name: str, *args: Any, **kwargs: Any) -> None:
    """Raise for the latent site `name`, whatever the model arguments."""
    msg = (
        "stochastic gradient samplers need continuous latent sites outside subsampled plates, "
        f"got {name!r}"
    )
    raise ValueError(msg)


def _is_masked(fn: Distribution | None) -> bool:
    """Tell whether a mask hides some of the density of a distribution."""
    # NumPyro drops `mask(True)` itself, so any mask among the wrappers hides something.
    while fn is not None and not isinstance(fn, MaskedDistribution):
        fn = getattr(fn, "base_dist", None)
    return fn is not None
