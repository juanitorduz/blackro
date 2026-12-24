"""Run BlackJAX samplers on NumPyro models with NumPyro's `MCMC`."""

from importlib.metadata import PackageNotFoundError, version

from blackro.adaptation import mclmc_adaptation
from blackro.mcmc import MCLMC, NUTS, BlackJAXKernel, KernelState
from blackro.sgmcmc import keyed_minibatch, minibatch_model
from blackro.util import prior_and_likelihood

try:
    __version__ = version("blackro")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = [
    "MCLMC",
    "NUTS",
    "BlackJAXKernel",
    "KernelState",
    "__version__",
    "keyed_minibatch",
    "mclmc_adaptation",
    "minibatch_model",
    "prior_and_likelihood",
]
