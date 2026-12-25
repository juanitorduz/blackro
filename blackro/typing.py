"""Type aliases shared by the modules of the package."""

from collections.abc import Callable
from typing import Any

from blackjax.base import AdaptationAlgorithm, SamplingAlgorithm
from jax import Array

Model = Callable[..., Any]
"""A NumPyro model."""

InitStrategy = Callable[..., Any]
"""A NumPyro initialization strategy, for example `numpyro.infer.init_to_uniform`."""

Position = dict[str, Array]
"""One unconstrained value per latent site, keyed by the name of the site."""

Sites = dict[str, Array]
"""Values of the sites of a model, keyed by name, as `mcmc.get_samples()` returns them."""

LogDensityFn = Callable[..., Array]
"""A log density, called with a `Position`; a stochastic one also takes a PRNG key."""

PyTree = Any
"""A tree of arrays whose structure BlackJAX defines, such as a sampler state or its info."""

Algorithm = Callable[..., SamplingAlgorithm]
"""Builds a BlackJAX sampler, called as `algorithm(logdensity_fn, **parameters)`."""

Adaptation = Callable[..., AdaptationAlgorithm]
"""Builds a BlackJAX adaptation, called as `adaptation(logdensity_fn)`."""

ResamplingFn = Callable[..., Array]
"""A function of `blackjax.smc.resampling`, called as `resample(rng_key, weights, num_samples)`."""

StepFn = Callable[..., tuple[PyTree, PyTree]]
"""A BlackJAX kernel, called as `step(rng_key, state, logdensity_fn, **parameters)`."""

InitFn = Callable[..., PyTree]
"""Builds the first state of a BlackJAX kernel, called as `init(position, logdensity_fn)`."""
