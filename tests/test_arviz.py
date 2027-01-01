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
"""ArviZ's NumPyro converter reads a BlackRo run as it reads a NumPyro run.

The first test follows the guide "Converting NumPyro objects to DataTree":
https://python.arviz.org/projects/base/en/stable/how_to/ConversionGuideNumPyro.html
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import NEAR_MODE, regression, run
from jax import random
from numpyro.infer import Predictive

from blackro import inference_adapter, mclmc, nuts, slice_sampling

az = pytest.importorskip("arviz")


def eight_schools(sigma, y=None):
    mu = numpyro.sample("mu", dist.Normal(0, 5))
    tau = numpyro.sample("tau", dist.HalfCauchy(5))
    with numpyro.plate("J", len(sigma)):
        eta = numpyro.sample("eta", dist.Normal(0, 1))
        theta = numpyro.deterministic("theta", mu + tau * eta)
        return numpyro.sample("obs", dist.Normal(theta, sigma), obs=y)


def test_conversion_guide():
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    kernel = nuts(eight_schools, max_num_doublings=3)
    fields = ("num_steps", "energy", "info.num_trajectory_expansions")
    options = dict(samples=200, chains=2, method="vectorized", extra_fields=fields)
    mcmc = run(kernel, sigma=sigma, y=y, **options)
    predictions = Predictive(eight_schools, mcmc.get_samples())(random.key(1), sigma=sigma)
    idata = az.from_numpyro(mcmc, posterior_predictive=predictions, log_likelihood=True)
    assert idata["posterior"]["eta"].dims == ("chain", "draw", "J")
    assert set(idata["posterior"].data_vars) == {"mu", "tau", "eta", "theta"}
    assert idata["posterior_predictive"]["obs"].dims == ("chain", "draw", "J")
    assert idata["log_likelihood"]["obs"].dims == ("chain", "draw", "J")
    np.testing.assert_allclose(idata["observed_data"]["obs"], y)
    stats = idata["sample_stats"]
    np.testing.assert_array_equal(stats["tree_depth"], stats["info.num_trajectory_expansions"])
    np.testing.assert_array_equal(stats["reached_max_tree_depth"], stats["tree_depth"] >= 3)
    assert stats["reached_max_tree_depth"].any()
    assert np.isfinite(np.asarray(stats["energy"])).all()


def test_numpyro_stat_names_become_arviz_names(data):
    fields = ("potential_energy", "energy", "accept_prob", "adapt_state.step_size")
    fields = (*fields, "state.logdensity")
    mcmc = run(nuts(regression), *data, samples=100, chains=2, extra_fields=fields)
    stats = az.from_numpyro(mcmc)["sample_stats"]
    np.testing.assert_array_equal(stats["lp"], stats["state.logdensity"])
    # The energy is minus the log density plus a kinetic energy, which is not negative.
    assert (stats["energy"] + stats["lp"] > -1e-3).all()
    assert ((stats["acceptance_rate"] >= 0) & (stats["acceptance_rate"] <= 1 + 1e-6)).all()
    step_sizes = mcmc.last_state.parameters["step_size"]
    np.testing.assert_allclose(stats["step_size"].isel(draw=-1), step_sizes)


@pytest.mark.parametrize("kernel", [mclmc(regression), slice_sampling(regression, width=0.2)])
def test_samplers_without_the_stats_of_nuts_convert(kernel, data):
    idata = az.from_numpyro(run(kernel, *data, samples=40, init_params=NEAR_MODE))
    assert idata["posterior"]["a"].shape == (1, 40)
    assert not idata["sample_stats"]["diverging"].any()


def test_a_stat_the_sampler_does_not_have_is_an_error(data):
    with pytest.raises(ValueError, match="'energy' is not available: MCLMCInfo"):
        run(mclmc(regression), *data, warmup=50, samples=5, extra_fields=("energy",))


@pytest.fixture(scope="module")
def samples(data):
    return run(nuts(regression), *data, samples=40).get_samples()


def test_the_adapter_converts_the_draws_of_one_run(samples, data):
    adapter = inference_adapter(regression, samples, model_args=data)
    idata = az.from_numpyro(adapter, log_likelihood=True)
    expected = dist.Normal(samples["mu"], samples["sigma"][:, None]).log_prob(data[1])
    assert idata["log_likelihood"]["obs"].dims == ("sample", "data")
    np.testing.assert_allclose(idata["log_likelihood"]["obs"], expected, atol=1e-4)
    np.testing.assert_allclose(idata["posterior"]["a"], samples["a"])


@pytest.mark.parametrize("change", [lambda v: jnp.stack([v, v]), lambda v: v[0]])
def test_the_adapter_rejects_draws_that_are_not_those_of_one_run(change, samples, data):
    with pytest.raises(ValueError, match="draws of one run"):
        inference_adapter(regression, jax.tree.map(change, samples), model_args=data)
