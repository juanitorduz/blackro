"""ArviZ's NumPyro converter reads a blackro run as it reads a NumPyro run.

The first tests follow the ArviZ guide "Converting NumPyro objects to DataTree":
https://python.arviz.org/projects/base/en/stable/how_to/ConversionGuideNumPyro.html
"""

import subprocess
import sys

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import NEAR_MODE, regression, run
from jax import random
from numpyro.infer import MCMC, Predictive
from numpyro.infer.util import initialize_model

from blackro import BlackJAXKernel, inference_adapter, mclmc, nuts

az = pytest.importorskip("arviz")

J = 8
Y_OBS = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
SIGMA = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def eight_schools_model(J, sigma, y=None):
    mu = numpyro.sample("mu", dist.Normal(0, 5))
    tau = numpyro.sample("tau", dist.HalfCauchy(5))
    with numpyro.plate("J", J):
        eta = numpyro.sample("eta", dist.Normal(0, 1))
        theta = numpyro.deterministic("theta", mu + tau * eta)
        return numpyro.sample("obs", dist.Normal(theta, sigma), obs=y)


def eight_schools_model_zsn(J, sigma, y=None):
    mu = numpyro.sample("mu", dist.Normal(0, 5))
    tau = numpyro.sample("tau", dist.HalfCauchy(5))
    eta = numpyro.sample(
        "eta", dist.ZeroSumNormal(tau, event_shape=(J,)), infer={"event_dims": ["J"]}
    )
    with numpyro.plate("J", J):
        theta = numpyro.deterministic("theta", mu + eta)
        return numpyro.sample("obs", dist.Normal(theta, sigma), obs=y)


def fit(model, **options):
    mcmc = MCMC(
        nuts(model, max_num_doublings=6),
        num_warmup=500,
        num_samples=200,
        num_chains=2,
        chain_method="vectorized",
        progress_bar=False,
        **options,
    )
    fields = ("num_steps", "energy", "info.num_trajectory_expansions")
    mcmc.run(random.PRNGKey(0), J=J, sigma=SIGMA, y=Y_OBS, extra_fields=fields)
    return mcmc


def test_conversion_guide_from_mcmc():
    mcmc = fit(eight_schools_model)
    predictive = Predictive(eight_schools_model, mcmc.get_samples())
    samples_predictive = predictive(random.PRNGKey(1), J=J, sigma=SIGMA)
    idata = az.from_numpyro(mcmc, posterior_predictive=samples_predictive, log_likelihood=True)
    groups = {"posterior", "posterior_predictive", "sample_stats", "log_likelihood"}
    assert groups | {"observed_data"} == set(idata.children)
    assert idata["posterior"]["eta"].dims == ("chain", "draw", "J")
    assert dict(idata["posterior"].sizes) == {"chain": 2, "draw": 200, "J": 8}
    assert set(idata["posterior"].data_vars) == {"mu", "tau", "eta", "theta"}
    assert idata["posterior_predictive"]["obs"].dims == ("chain", "draw", "J")
    assert idata["log_likelihood"]["obs"].dims == ("chain", "draw", "J")
    np.testing.assert_allclose(idata["observed_data"]["obs"], Y_OBS)
    stats = idata["sample_stats"]
    names = {"diverging", "n_steps", "tree_depth", "reached_max_tree_depth", "energy"}
    assert names <= set(stats.data_vars)
    assert all(stats[name].dims == ("chain", "draw") for name in names)
    np.testing.assert_array_equal(stats["tree_depth"], stats["info.num_trajectory_expansions"])
    assert int(stats["tree_depth"].max()) <= 6
    np.testing.assert_array_equal(stats["reached_max_tree_depth"], stats["tree_depth"] >= 6)
    assert np.isfinite(stats["energy"]).all()


def test_conversion_guide_event_dims():
    idata = az.from_numpyro(fit(eight_schools_model_zsn))
    assert idata["posterior"]["eta"].dims == ("chain", "draw", "J")


def test_dims_and_coords_name_a_deterministic_site(data):
    mcmc = run(nuts(regression), *data, samples=50, chains=2)
    rows = np.arange(len(data[0])) + 1_000
    idata = az.from_numpyro(mcmc, dims={"mu": ["row"]}, coords={"row": rows})
    assert idata["posterior"]["mu"].dims == ("chain", "draw", "row")
    np.testing.assert_array_equal(idata["posterior"]["row"], rows)


def test_numpyro_stat_names_become_arviz_names(data):
    fields = ("potential_energy", "energy", "accept_prob", "adapt_state.step_size")
    fields = (*fields, "state.logdensity")
    mcmc = run(nuts(regression), *data, samples=100, chains=2, extra_fields=fields)
    stats = az.from_numpyro(mcmc)["sample_stats"]
    assert {"lp", "acceptance_rate", "step_size", "diverging"} <= set(stats.data_vars)
    np.testing.assert_array_equal(stats["lp"], stats["state.logdensity"])
    assert (stats["energy"] + stats["lp"] > -1e-3).all()
    assert ((stats["acceptance_rate"] >= 0) & (stats["acceptance_rate"] <= 1 + 1e-6)).all()
    step_sizes = mcmc.last_state.parameters["step_size"]
    np.testing.assert_allclose(stats["step_size"].isel(draw=-1), step_sizes)


def test_log_density_matches_numpyro(data):
    fields = ("potential_energy", "state.position")
    mcmc = run(nuts(regression), *data, samples=50, extra_fields=fields)
    extra = mcmc.get_extra_fields()
    info = initialize_model(random.key(0), regression, model_args=data)
    expected = jax.vmap(info.potential_fn)(extra["state.position"])
    np.testing.assert_allclose(extra["potential_energy"], expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("kernel", "options"),
    [
        (lambda: mclmc(regression), dict(extra_fields=("potential_energy",))),
        (
            lambda: BlackJAXKernel(regression, blackjax.slice_sampling, width=0.2),
            dict(init_params=NEAR_MODE),
        ),
    ],
)
def test_other_samplers_convert(kernel, options, data):
    mcmc = run(kernel(), *data, samples=120, thinning=3, **options)
    idata = az.from_numpyro(mcmc, log_likelihood=True)
    assert idata["posterior"]["a"].shape == (1, 40)
    assert not idata["sample_stats"]["diverging"].any()
    assert idata["log_likelihood"]["obs"].dims == ("chain", "draw", "data")


def test_a_stat_the_sampler_does_not_have_is_an_error(data):
    with pytest.raises(ValueError, match="'energy' is not available: MCLMCInfo"):
        run(mclmc(regression), *data, warmup=50, samples=5, extra_fields=("energy",))


def test_the_adapter_converts_the_draws_of_one_run(data):
    samples = run(nuts(regression), *data, samples=40).get_samples()
    adapter = inference_adapter(regression, samples, model_args=data)
    idata = az.from_numpyro(adapter, log_likelihood=True)
    assert idata["posterior"]["mu"].dims == ("sample", "mu_dim_0")
    assert idata["log_likelihood"]["obs"].dims == ("sample", "data")
    np.testing.assert_allclose(idata["posterior"]["a"], samples["a"])
    stats = az.summary(idata, var_names=["a"], sample_dims=["sample"], kind="stats")
    assert abs(float(stats["mean"]["a"]) - float(samples["a"].mean())) < 0.01


@pytest.mark.parametrize("change", [lambda v: jnp.stack([v, v]), lambda v: v[0]])
def test_the_adapter_rejects_draws_that_are_not_those_of_one_run(change, data):
    samples = run(nuts(regression), *data, samples=40).get_samples()
    with pytest.raises(ValueError, match="draws of one run"):
        inference_adapter(regression, jax.tree.map(change, samples), model_args=data)


def test_importing_blackro_does_not_import_arviz():
    code = (
        "import sys, blackro; "
        "leaked = [m for m in ('arviz', 'arviz_base', 'xarray') if m in sys.modules]; "
        "assert not leaked, leaked"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603
