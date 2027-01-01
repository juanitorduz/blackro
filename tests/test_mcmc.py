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
import pickle
from functools import partial
from typing import NamedTuple

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import pytest
from blackjax.adaptation.base import AdaptationResults
from blackjax.base import AdaptationAlgorithm
from blackjax.mcmc.integrators import yoshida
from blackjax.mcmc.marginal_latent_gaussian import svd_from_covariance
from conftest import (
    NEAR_MODE,
    assert_matches,
    mixture,
    moments,
    normal_with_batch,
    regression,
    run,
)
from jax import random
from jax.flatten_util import ravel_pytree
from jax.scipy.stats import multivariate_normal
from numpyro.infer import MCMC, init_to_value
from numpyro.infer import NUTS as NumPyroNUTS

import blackro
from blackro import BlackJAXKernel, KernelState, chees_adaptation, mclmc, nuts

WINDOW = partial(blackjax.window_adaptation, blackjax.nuts)
IMM = jnp.ones(3) * 0.01
# One start per chain for two chains.
STARTS = jax.tree.map(lambda v: jnp.stack([v, v + 0.02]), NEAR_MODE)


def random_walk(key, z):
    keys = dict(zip(z, random.split(key, len(z)), strict=True))
    return {k: v + 0.08 * random.normal(keys[k], v.shape) for k, v in z.items()}


def gaussian_part(z, mean, cov):
    return multivariate_normal.logpdf(ravel_pytree(z)[0], mean, cov)


def independent_proposal(mean, cov):
    names = ("a", "b", "sigma")
    draw = lambda key: dict(  # noqa: E731
        zip(names, random.multivariate_normal(key, mean, cov), strict=True)
    )
    return dict(
        proposal_distribution=draw,
        proposal_logdensity_fn=lambda _, new: gaussian_part(new.position, mean, cov),
    )


GAUSS = dict(mean=jnp.array([1.0, 0.7, -0.7]), cov=jnp.eye(3) * 0.02)
SAMPLERS = {
    "hmc": dict(step_size=0.5, inverse_mass_matrix=IMM, num_integration_steps=5),
    "mhmc": dict(step_size=0.5, inverse_mass_matrix=IMM, num_integration_steps=5),
    "dhmc": dict(step_size=0.5, inverse_mass_matrix=IMM),
    "dmhmc": dict(step_size=0.5, inverse_mass_matrix=IMM),
    "rmhmc": dict(step_size=0.3, mass_matrix=IMM, num_integration_steps=8),
    "ghmc": dict(step_size=0.3, momentum_inverse_scale=jnp.ones(3) * 0.06, alpha=0.8, delta=0.4),
    "nuts": dict(step_size=0.5, inverse_mass_matrix=IMM),
    "mala": dict(step_size=0.0003),
    "barker": dict(step_size=0.1),
    "rmh": dict(proposal_generator=random_walk),
    "irmh": independent_proposal(
        jnp.array([1.007, 0.709, -0.662]), jnp.diag(jnp.array([0.052, 0.024, 0.072]) ** 2) * 2
    ),
    "additive_step_random_walk": dict(
        random_step=blackjax.mcmc.random_walk.normal(jnp.eye(3) * 0.08)
    ),
    "slice_sampling": dict(width=0.2),
    "coordinate_slice": dict(initial_widths=0.2),
    "gist_step_size": dict(
        inverse_mass_matrix=IMM, initial_step_size=0.5, num_integration_steps=8
    ),
    "gist_trajectory_length": dict(inverse_mass_matrix=IMM, step_size=0.5),
    "mclmc": dict(L=0.1, step_size=0.02),
    "adjusted_mclmc": dict(step_size=0.08, integration_steps_params=(4,)),
    "adjusted_mclmc_dynamic": dict(step_size=0.08),
    "mgrad_gaussian": dict(step_size=0.005, mean=GAUSS["mean"], covariance=GAUSS["cov"]),
}


@pytest.mark.parametrize("name", SAMPLERS)
def test_every_entry_recovers_the_posterior_with_fixed_parameters(name, data):
    kernel = getattr(blackro, name)(regression, adaptation=None, **SAMPLERS[name])
    mcmc = run(kernel, *data, samples=20_000, chains=2, method="vectorized", init_params=STARTS)
    assert_matches(mcmc.get_samples())


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("hmc", dict(num_integration_steps=2)),
        ("mclmc", {}),
        ("adjusted_mclmc", dict(target=0.9)),
        ("adjusted_mclmc_dynamic", dict(target=0.9)),
    ],
)
def test_default_tuner_recovers_the_posterior(name, parameters, data):
    kernel = getattr(blackro, name)(regression, **parameters)
    options = dict(warmup=1_000, samples=5_000, chains=2, method="vectorized")
    assert_matches(run(kernel, *data, **options).get_samples())


@pytest.mark.parametrize("method", ["sequential", "vectorized", "parallel"])
def test_nuts_recovers_the_posterior_on_every_chain_method(method, data):
    mcmc = run(nuts(regression), *data, samples=2_000, chains=4, method=method)
    assert_matches(mcmc.get_samples())


@pytest.mark.parametrize(
    "adaptation",
    [
        blackjax.window_adaptation_low_rank,
        blackjax.staged_adaptation,
        blackjax.pathfinder_adaptation,
    ],
)
def test_other_adaptations_recover_the_posterior(adaptation, data):
    kernel = nuts(regression, adaptation=partial(adaptation, blackjax.nuts))
    assert_matches(run(kernel, *data, samples=4_000).get_samples())


@pytest.mark.parametrize(
    ("algorithm", "adaptation"),
    [
        (blackjax.ghmc, partial(blackjax.meads_adaptation, num_chains=32)),
        (
            blackjax.dhmc,
            partial(chees_adaptation, num_chains=32, step_size=0.1, optim=optax.adam(0.02)),
        ),
    ],
    ids=["meads", "chees"],
)
def test_cross_chain_adaptation_recovers_the_posterior(algorithm, adaptation, data):
    kernel = BlackJAXKernel(regression, algorithm, adaptation, cross_chain=True)
    starts = {
        name: value + 0.1 * random.normal(random.key(index), (32,))
        for index, (name, value) in enumerate(NEAR_MODE.items())
    }
    options = dict(warmup=1_000, samples=500, chains=32, method="vectorized")
    mcmc = run(kernel, *data, init_params=starts, **options)
    assert_matches(mcmc.get_samples())
    with pytest.raises(ValueError, match="vectorized"):
        run(kernel, *data, chains=2, method="sequential")


# elliptical_slice and mgrad_gaussian


def normal_priors(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0).expand([1]).to_event(1))
    b = numpyro.sample("b", dist.MultivariateNormal(jnp.zeros(2), 4.0 * jnp.eye(2)))
    with numpyro.plate("data", len(x)):
        numpyro.sample("obs", dist.Normal(a[0] + b[0] * x, jnp.exp(b[1])), obs=y)


NORMAL_START = {"a": jnp.array([1.0]), "b": jnp.array([2.0, -0.7])}
CORRELATED = jnp.array([[4.0, 1.5, -1.0], [1.5, 3.0, 0.5], [-1.0, 0.5, 2.0]])
DOUBLE = jax.config.jax_enable_x64
double_precision = pytest.mark.skipif(not DOUBLE, reason="elliptical_slice needs double precision")


def numpyro_moments(model, *args, target_accept_prob=0.8):
    kernel = NumPyroNUTS(model, target_accept_prob=target_accept_prob)
    return moments(run(kernel, *args, warmup=1_000, samples=8_000).get_samples())


@pytest.fixture(scope="module")
def normal_priors_reference(data):
    return numpyro_moments(normal_priors, *data)


@double_precision
def test_elliptical_slice_with_the_prior_of_the_model(data, normal_priors_reference):
    kernel = blackro.elliptical_slice(normal_priors)
    draws = run(kernel, *data, samples=20_000, init_params=NORMAL_START).get_samples()
    assert_matches(draws, normal_priors_reference)


@double_precision
def test_elliptical_slice_with_a_gaussian_of_the_caller(data):
    kernel = blackro.elliptical_slice(regression, **GAUSS)
    mcmc = run(kernel, *data, samples=20_000, chains=2, method="vectorized", init_params=STARTS)
    assert_matches(mcmc.get_samples())


@pytest.mark.skipif(DOUBLE, reason="the error is for single precision")
def test_elliptical_slice_raises_in_single_precision(data):
    with pytest.raises(ValueError, match="jax_enable_x64"):
        run(blackro.elliptical_slice(regression, **GAUSS), *data, warmup=0, samples=2)


@pytest.mark.parametrize(
    "gaussian",
    # Narrow, so that subtracting another Gaussian would move the posterior.
    [{}, dict(cov_svd=svd_from_covariance(0.05 * CORRELATED))],
    ids=["prior", "svd"],
)
def test_mgrad_gaussian_recovers_the_posterior(gaussian, data, normal_priors_reference):
    kernel = blackro.mgrad_gaussian(normal_priors, step_size=0.005, **gaussian)
    draws = run(kernel, *data, samples=40_000, init_params=NORMAL_START).get_samples()
    assert_matches(draws, normal_priors_reference)


def test_mgrad_gaussian_rejects_a_covariance_and_a_decomposition_of_another_matrix():
    other = svd_from_covariance(0.004 * jnp.eye(3))
    with pytest.raises(ValueError, match="covariance and cov_svd of the same matrix"):
        blackro.mgrad_gaussian(regression, step_size=0.005, covariance=CORRELATED, cov_svd=other)


def test_mgrad_gaussian_takes_a_large_ill_conditioned_matrix_with_its_decomposition():
    points = jnp.linspace(0.0, 10.0, 500)
    matrix = jnp.exp(-0.5 * (points[:, None] - points[None, :]) ** 2) + 1e-4 * jnp.eye(500)
    options = dict(covariance=matrix, cov_svd=svd_from_covariance(matrix))
    blackro.mgrad_gaussian(regression, step_size=0.1, **options)


def test_the_prior_must_be_a_fixed_gaussian(data):
    def hierarchy(x, y):
        scale = numpyro.sample("scale", dist.Normal(0.0, 1.0))
        a = numpyro.sample("a", dist.Normal(0.0, jnp.exp(scale)))
        numpyro.sample("obs", dist.Normal(a * x, 1.0), obs=y)

    def rescaled(x, y):
        with numpyro.handlers.scale(scale=2.0):
            a = numpyro.sample("a", dist.Normal(0.0, 1.0))
        numpyro.sample("obs", dist.Normal(a * x, 1.0), obs=y)

    for model, message in [
        (regression, "'b' has a HalfNormal prior"),
        (rescaled, "'a' has a rescaled log density"),
        (hierarchy, r"'a' has a prior that depends on .*'scale'"),
    ]:
        with pytest.raises(ValueError, match=message):
            run(blackro.mgrad_gaussian(model, step_size=0.005), *data, warmup=0, samples=2)


def gaussian_adaptation(name, logdensity_fn, **gaussian):
    def adapt(rng_key, position, num_steps):
        reference = gaussian.get("cov", gaussian.get("covariance"))
        remainder = lambda z: logdensity_fn(z) - gaussian_part(z, gaussian["mean"], reference)  # noqa: E731
        algorithm = getattr(blackjax, name)(remainder, **gaussian)
        return AdaptationResults(algorithm.init(position), gaussian), None

    return AdaptationAlgorithm(adapt)


@pytest.mark.parametrize(
    ("name", "wide"),
    [
        ("mgrad_gaussian", dict(covariance=100.0 * jnp.eye(3), step_size=0.005)),
        pytest.param("elliptical_slice", dict(cov=100.0 * jnp.eye(3)), marks=double_precision),
    ],
)
def test_gaussian_of_an_adaptation_comes_before_the_prior_of_the_model(name, wide, data):
    wide = dict(mean=jnp.array([1.0, 2.0, -0.7]), **wide)
    adaptation = partial(gaussian_adaptation, name, **wide)
    kernel = getattr(blackro, name)(normal_priors, adaptation=adaptation)
    # The adaptation returns its own state, and the kernel must build the same one.
    tuned = kernel.init(random.key(0), 10, NORMAL_START, data, {})
    built = kernel._build(tuned.parameters, data, {}).init(NORMAL_START, random.key(0))
    assert float(built.logdensity) == pytest.approx(float(tuned.state.logdensity), rel=1e-5)


# Laplace entries

NOISY = (
    1.0
    + 0.8 * random.normal(random.key(0), (30,), "float32")
    + 0.5 * random.normal(random.key(7), (30,), "float32")
)
LAPLACE = dict(latent="t", step_size=0.25, inverse_mass_matrix=jnp.ones(2) * 0.05)


def groups_model(obs):
    mu = numpyro.sample("mu", dist.Normal(0, 2.0))
    tau = numpyro.sample("tau", dist.HalfNormal(1.0))
    with numpyro.plate("n", 30):
        t = numpyro.sample("t", dist.Normal(mu, tau))
        # Its spread shows whether `t` was drawn for the `mu` and `tau` of the same draw.
        numpyro.deterministic("centered", (t - mu) / tau)
        numpyro.sample("obs", dist.Normal(t, 0.5), obs=obs)


@pytest.fixture(scope="module")
def groups_reference():
    return numpyro_moments(groups_model, NOISY, target_accept_prob=0.9)


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("laplace_hmc", dict(num_integration_steps=8)),
        ("laplace_mhmc", dict(num_integration_steps=8)),
        ("laplace_dhmc", {}),
        ("laplace_dmhmc", {}),
    ],
)
def test_laplace_entries_recover_the_posterior_of_every_site(name, parameters, groups_reference):
    options = dict(optimizer_kwargs={"maxiter": 50}, **LAPLACE, **parameters)
    kernel = getattr(blackro, name)(groups_model, **options)
    mcmc = run(kernel, NOISY, samples=6_000, extra_fields=("info.lbfgs_hit_maxiter",))
    assert not mcmc.get_extra_fields()["info.lbfgs_hit_maxiter"].any()
    assert_matches(mcmc.get_samples(), groups_reference)


def test_laplace_start_and_options_reach_the_inner_optimizer():
    options = dict(optimizer_kwargs={"maxiter": 1}, **LAPLACE)
    near = blackro.laplace_dhmc(groups_model, **options)
    far = blackro.laplace_dhmc(groups_model, theta_init={"t": jnp.full(30, 50.0)}, **options)
    modes = [
        kernel.init(random.key(0), 0, None, (NOISY,), {}).state.chain.theta_star["t"]
        for kernel in (near, far)
    ]
    # With more than one iteration, both starts would end at the same mode.
    assert float(jnp.abs(modes[0] - modes[1]).max()) > 1e-3


@pytest.mark.parametrize("latent", ["nope", ["mu", "tau", "t"], []])
def test_laplace_latent_must_name_some_of_the_sites(latent):
    options = LAPLACE | dict(latent=latent)
    with pytest.raises(ValueError, match="latent"):
        run(blackro.laplace_dhmc(groups_model, **options), NOISY, warmup=0, samples=2)


@pytest.mark.parametrize("theta_init", [{"t": jnp.zeros(30), "mu": 0.0}, jnp.zeros(30)])
def test_laplace_start_must_have_one_value_per_marginalized_site(theta_init):
    with pytest.raises(ValueError, match="theta_init as a dictionary with one start per site"):
        blackro.laplace_dhmc(groups_model, theta_init=theta_init, **LAPLACE)


# Keywords of the entries


def test_a_keyword_goes_to_the_tuner_the_sampler_or_both():
    tuner = dict(target_acceptance_rate=0.9, max_num_doublings=5)
    sampler = dict(divergence_threshold=500)
    kernel = nuts(regression, integrator=yoshida, **tuner, **sampler)
    assert kernel._adaptation.keywords == dict(integrator=yoshida, **tuner)
    assert kernel._parameters == dict(integrator=yoshida, **sampler)


WRONG_CALLS = {
    "NumPyro name": (TypeError, "nuts.*target_accept_prob", nuts, dict(target_accept_prob=0.9)),
    "parameter that the tuner sets": (
        TypeError,
        "nuts.*adaptation sets",
        nuts,
        dict(step_size=0.1),
    ),
    "option of the tuner without it": (
        TypeError,
        "nuts.*target_acceptance_rate",
        nuts,
        dict(SAMPLERS["nuts"], adaptation=None, target_acceptance_rate=0.9),
    ),
    "unknown adaptation": (ValueError, "nuts.*defualt", nuts, dict(adaptation="defualt")),
    "cross_chain with the tuner": (ValueError, "nuts.*cross_chain", nuts, dict(cross_chain=True)),
    "missing parameter": (TypeError, "mala.*step_size", blackro.mala, {}),
    "missing parameter next to the tuner": (TypeError, "hmc.*num_integration", blackro.hmc, {}),
    "missing option of the tuner": (
        TypeError,
        "adjusted_mclmc.*target",
        blackro.adjusted_mclmc,
        {},
    ),
    "missing steps": (
        TypeError,
        "adjusted_mclmc.*integration_steps_params",
        blackro.adjusted_mclmc,
        dict(adaptation=None, step_size=0.1),
    ),
    "no default tuner": (
        ValueError,
        "mala.*no default adaptation",
        blackro.mala,
        dict(step_size=1e-3, adaptation="default"),
    ),
    "misspelled Laplace keyword": (
        TypeError,
        "laplace_hmc.*stepsize",
        blackro.laplace_hmc,
        dict(latent="a", stepsize=1.0),
    ),
    "half a Gaussian": (
        TypeError,
        "elliptical_slice.*cov",
        blackro.elliptical_slice,
        dict(mean=jnp.zeros(3)),
    ),
    "mean without a covariance": (
        TypeError,
        "mgrad_gaussian.*covariance",
        blackro.mgrad_gaussian,
        dict(mean=jnp.zeros(3), cov_svd=svd_from_covariance(jnp.eye(3))),
    ),
    "steps that are not whole": (
        ValueError,
        "whole number",
        blackro.adjusted_mclmc,
        dict(target=0.9, target_num_integration_steps=2.5),
    ),
    "steps below the floor of the tuner": (
        ValueError,
        "below 1.1",
        blackro.adjusted_mclmc_dynamic,
        dict(target=0.9, target_num_integration_steps=1),
    ),
    "tuner without a stage": (
        ValueError,
        "must not all be zero",
        mclmc,
        dict(frac_tune1=0.0, frac_tune2=0.0, frac_tune3=0.0),
    ),
}


@pytest.mark.parametrize(
    ("error", "message", "entry", "options"), WRONG_CALLS.values(), ids=WRONG_CALLS
)
def test_a_wrong_call_fails_when_the_entry_is_built(error, message, entry, options):
    with pytest.raises(error, match=message):
        entry(regression, **options)


# The kernel


def test_num_warmup_is_the_adaptation_budget(data):
    seen = []

    def adaptation(logdensity_fn):
        inner = WINDOW(logdensity_fn)

        def spy(key, position, num_steps):
            seen.append(num_steps)
            return inner.run(key, position, num_steps=num_steps)

        return AdaptationAlgorithm(spy)

    kernel = nuts(regression, adaptation=adaptation)
    first = kernel.init(random.key(0), 321, None, data, {})
    second = kernel.sample(first, data, {})
    assert seen == [321]
    assert (int(first.skip), int(second.skip)) == (321, 320)
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first.state, second.state))


def test_a_parameter_that_is_fixed_and_tuned_raises(data):
    kernel = BlackJAXKernel(regression, blackjax.nuts, WINDOW, step_size=1e-3)
    with pytest.raises(TypeError, match="multiple values for keyword argument 'step_size'"):
        run(kernel, *data, warmup=50, samples=5)


def test_init_strategy_sets_the_first_position(data):
    values = {"a": 0.5, "b": 1.5, "sigma": 1.0}
    kernel = blackro.mala(regression, step_size=1e-3, init_strategy=init_to_value(values=values))
    state = kernel.init(random.key(0), 0, None, data, {})
    sites = kernel.postprocess_fn(data, {})(state.z)
    assert {name: float(sites[name]) for name in values} == pytest.approx(values)


def test_num_warmup_zero_needs_fixed_parameters(data):
    with pytest.raises(TypeError, match="step_size"):
        run(nuts(regression), *data, warmup=0, samples=5)


def test_tuned_values_differ_per_chain_and_static_ones_stay_on_the_kernel(data):
    kernel = nuts(regression, max_num_doublings=6)
    mcmc = run(kernel, *data, chains=2, samples=100)
    assert len(np.unique(mcmc.last_state.parameters["step_size"])) == 2
    assert kernel._static == {"max_num_doublings": 6}


def test_a_fixed_dense_matrix_is_not_factored_at_every_draw(data):
    kernel = nuts(regression, adaptation=None, step_size=0.5, inverse_mass_matrix=jnp.diag(IMM))
    state = kernel.init(random.key(0), 0, None, data, {})
    # The program of one draw, nested programs included.
    step = jax.make_jaxpr(lambda state: kernel.sample(state, data, {}))(state)
    assert "cholesky" not in str(step)


def test_tree_depth_of_an_adaptation_is_the_depth_that_arviz_reads(data):
    shallow = partial(blackjax.window_adaptation, blackjax.nuts, max_num_doublings=2)
    kernel = nuts(regression, adaptation=shallow)
    run(kernel, *data, warmup=50, samples=5)
    assert kernel._max_tree_depth == 2
    assert nuts(regression, max_num_doublings=6)._max_tree_depth == 6


def funnel():
    v = numpyro.sample("v", dist.Normal(0, 3))
    numpyro.sample("w", dist.Normal(0, jnp.exp(v / 2)).expand([9]).to_event(1))


def test_divergences_are_reported():
    kernel = nuts(funnel, adaptation=None, step_size=0.8, inverse_mass_matrix=jnp.ones(10))
    extra = run(kernel, extra_fields=("info.is_divergent",)).get_extra_fields()
    assert int(extra["diverging"].sum()) == int(extra["info.is_divergent"].sum()) > 0


class SliceState(NamedTuple):
    position: dict
    logdensity: jax.Array


@pytest.mark.parametrize(
    ("logdensity", "lost"), [(-1.5, False), (-jnp.inf, True), (jnp.nan, True)]
)
def test_state_without_a_finite_log_density_is_reported_as_diverging(logdensity, lost):
    state = SliceState({"a": jnp.zeros(())}, jnp.asarray(logdensity))
    kernel_state = KernelState(state, None, {}, jnp.zeros((), int), random.key(0))
    assert bool(kernel_state.diverging) == lost


def test_mclmc_reports_no_divergence_before_the_first_step(data):
    state = mclmc(regression).init(random.key(0), 100, None, data, {})
    assert not bool(state.diverging)


def test_a_pickled_run_continues_and_a_fresh_kernel_does_not(data):
    mcmc = pickle.loads(pickle.dumps(run(nuts(regression), *data)))  # noqa: S301
    state = mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.key(1), *data)
    assert_matches(mcmc.get_samples())
    fresh = MCMC(nuts(regression), num_warmup=0, num_samples=10, progress_bar=False)
    fresh.post_warmup_state = state
    with pytest.raises(TypeError, match="step_size"):
        fresh.run(random.key(1), *data)


def test_a_later_run_uses_its_own_data_with_jit_model_args(data):
    x, y = data
    mcmc = run(nuts(regression), x, y, jit_model_args=True)
    mcmc.run(random.key(0), x, y + 3)
    assert abs(float(mcmc.get_samples()["a"].mean()) - 4.0075) < 0.02


def test_a_later_run_uses_its_own_supports():
    def bounded(upper, y):
        theta = numpyro.sample("theta", dist.Uniform(0.0, upper))
        numpyro.sample("obs", dist.Normal(theta, 1.0), obs=y)

    y = 8.0 + random.normal(random.key(0), (50,), "float32")
    mcmc = run(nuts(bounded), 5.0, y, warmup=300, samples=500)
    assert float(mcmc.get_samples()["theta"].max()) <= 5.0
    mcmc.run(random.key(1), 20.0, y)
    assert abs(float(mcmc.get_samples()["theta"].mean() - y.mean())) < 0.1


def test_every_chain_and_run_uses_the_density_of_the_first_init(data):
    def with_param(x, y):
        w = numpyro.param("w", lambda key: 0.3 * random.normal(key))
        a = numpyro.sample("a", dist.Normal(w, 2.0))
        numpyro.sample("obs", dist.Normal(a + w + 2.0 * x, 0.5), obs=y)

    mcmc = run(nuts(with_param), *data, warmup=300, samples=300, chains=2)
    draws = [mcmc.get_samples(group_by_chain=True)["a"]]
    mcmc.run(random.key(1), *data)
    draws.append(mcmc.get_samples(group_by_chain=True)["a"])
    # A chain that meets another density than the compiled one freezes.
    assert min(len(np.unique(chain)) for chain in np.concatenate(draws)) > 150


def test_sequential_chains_share_one_compiled_adaptation(data):
    traces = []

    def adaptation(logdensity_fn):
        traces.append(1)
        return WINDOW(logdensity_fn)

    run(nuts(regression, adaptation=adaptation), *data, warmup=100, samples=20, chains=3)
    assert len(traces) == 1


def test_discrete_latents_are_summed_out(mixture_rows):
    start = {"m": jnp.array([-2.0, 2.0])}
    m = run(nuts(mixture), mixture_rows, init_params=start).get_samples()["m"].mean(0)
    np.testing.assert_allclose(m, [-1.97, 1.98], atol=0.05)


def test_exact_samplers_reject_subsampling(many_rows):
    with pytest.raises(ValueError, match="subsampl"):
        run(nuts(partial(normal_with_batch, batch=100)), many_rows, warmup=10, samples=5)


def test_sampler_that_drops_a_site_is_rejected(data):
    def only_a(logdensity_fn):
        fixed = {k: v for k, v in NEAR_MODE.items() if k != "a"}
        inner = blackjax.mala(lambda z: logdensity_fn({**z, **fixed}), 1e-3)
        return inner._replace(init=lambda z, key: inner.init({"a": z["a"]}))

    with pytest.raises(ValueError, match="one position per latent site"):
        run(BlackJAXKernel(regression, only_a), *data, samples=5)


def test_missing_site_is_an_error_when_mapping_back(data):
    kernel = nuts(regression)
    kernel.init(random.key(0), 10, None, data, {})
    with pytest.raises(AssertionError):
        kernel.postprocess_fn(data, {})({"a": NEAR_MODE["a"], "b": NEAR_MODE["b"]})


def test_gradient_free_sampler_on_a_model_without_reverse_mode():
    def newton_model(y):
        def cond(carry):
            t, i = carry
            return (jnp.abs(t**3 + t - theta) > 1e-5) & (i < 50)

        def body(carry):
            t, i = carry
            return t - (t**3 + t - theta) / (3 * t**2 + 1), i + 1

        theta = numpyro.sample("theta", dist.Normal(0.0, 3.0))
        root = jax.lax.while_loop(cond, body, (jnp.zeros_like(theta), 0))[0]
        numpyro.sample("obs", dist.Normal(root, 0.5).expand([len(y)]), obs=y)

    y = 1.0 + 0.5 * random.normal(random.key(0), (50,), "float32")
    with pytest.raises(ValueError, match="Reverse-mode differentiation does not work"):
        run(blackro.slice_sampling(newton_model, width=0.5), y, samples=5)
    kernel = blackro.slice_sampling(newton_model, width=0.5, validate_grad=False)
    theta = run(kernel, y, warmup=1_000, samples=10_000).get_samples()["theta"]
    assert abs(float(theta.mean()) - 2.197) < 0.05
    assert abs(float(theta.std()) - 0.302) < 0.03
