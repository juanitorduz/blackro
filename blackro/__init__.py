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
"""Run BlackJAX algorithms on NumPyro models: `blackro.<name>` runs `blackjax.<name>`."""

from importlib.metadata import PackageNotFoundError, version

from blackro.adaptation import (
    adjusted_mclmc_adaptation,
    adjusted_mclmc_dynamic_adaptation,
    chees_adaptation,
    mclmc_adaptation,
)
from blackro.mcmc import (
    BlackJAXKernel,
    KernelState,
    additive_step_random_walk,
    adjusted_mclmc,
    adjusted_mclmc_dynamic,
    barker,
    coordinate_slice,
    dhmc,
    dmhmc,
    elliptical_slice,
    ghmc,
    gist_step_size,
    gist_trajectory_length,
    hmc,
    irmh,
    laplace_dhmc,
    laplace_dmhmc,
    laplace_hmc,
    laplace_mhmc,
    mala,
    mclmc,
    mgrad_gaussian,
    mhmc,
    nuts,
    rmh,
    rmhmc,
    slice_sampling,
)
from blackro.ns import NS, NSResult, nss, nsswig
from blackro.sgmcmc import csgld, keyed_minibatch, sghmc, sgld, sgnht
from blackro.smc import (
    SMC,
    SMCResult,
    adaptive_persistent_sampling_smc,
    adaptive_tempered_smc,
    inner_kernel_tuning,
    persistent_sampling_smc,
    pretuning,
    tempered_smc,
)
from blackro.util import inference_adapter, prior_and_likelihood
from blackro.vi import (
    VI,
    VIResult,
    fullrank_vi,
    meanfield_vi,
    multipathfinder,
    pathfinder,
    svgd,
)

try:
    __version__ = version("blackro")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+unknown"

__all__ = [
    "NS",
    "SMC",
    "VI",
    "BlackJAXKernel",
    "KernelState",
    "NSResult",
    "SMCResult",
    "VIResult",
    "__version__",
    "adaptive_persistent_sampling_smc",
    "adaptive_tempered_smc",
    "additive_step_random_walk",
    "adjusted_mclmc",
    "adjusted_mclmc_adaptation",
    "adjusted_mclmc_dynamic",
    "adjusted_mclmc_dynamic_adaptation",
    "barker",
    "chees_adaptation",
    "coordinate_slice",
    "csgld",
    "dhmc",
    "dmhmc",
    "elliptical_slice",
    "fullrank_vi",
    "ghmc",
    "gist_step_size",
    "gist_trajectory_length",
    "hmc",
    "inference_adapter",
    "inner_kernel_tuning",
    "irmh",
    "keyed_minibatch",
    "laplace_dhmc",
    "laplace_dmhmc",
    "laplace_hmc",
    "laplace_mhmc",
    "mala",
    "mclmc",
    "mclmc_adaptation",
    "meanfield_vi",
    "mgrad_gaussian",
    "mhmc",
    "multipathfinder",
    "nss",
    "nsswig",
    "nuts",
    "pathfinder",
    "persistent_sampling_smc",
    "pretuning",
    "prior_and_likelihood",
    "rmh",
    "rmhmc",
    "sghmc",
    "sgld",
    "sgnht",
    "slice_sampling",
    "svgd",
    "tempered_smc",
]
