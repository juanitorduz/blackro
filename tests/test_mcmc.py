import importlib
import inspect
import pickle
from functools import partial
from typing import Any, NamedTuple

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
from blackjax.mcmc.integrators import isokinetic_velocity_verlet, yoshida
from blackjax.mcmc.marginal_latent_gaussian import svd_from_covariance
from conftest import (
    METHODS,
    NEAR_MODE,
    assert_matches_reference,
    mixture,
    normal_with_batch,
    regression,
    run,
)
from jax import random
from jax.flatten_util import ravel_pytree
from jax.scipy.stats import multivariate_normal
from numpyro.infer import MCMC
from numpyro.infer import NUTS as NumPyroNUTS

import blackro
from blackro import BlackJAXKernel, KernelState, mclmc, nuts
from blackro.adaptation import (
    adjusted_mclmc_adaptation,
    adjusted_mclmc_dynamic_adaptation,
    chees_adaptation,
    mclmc_adaptation,
)
from blackro.util import keywords

WINDOW = partial(blackjax.window_adaptation, blackjax.nuts)
IMM = jnp.ones(3) * 0.01


def standard_normal():
    numpyro.sample("x", dist.Normal(0, 1).expand([50]).to_event(1))


def funnel():
    v = numpyro.sample("v", dist.Normal(0, 3))
    numpyro.sample("w", dist.Normal(0, jnp.exp(v / 2)).expand([9]).to_event(1))


def gaussian_part(z, mean, cov):
    return multivariate_normal.logpdf(ravel_pytree(z)[0], mean, cov)


def random_walk(key, z):
    keys = dict(zip(z, random.split(key, len(z)), strict=True))
    return {k: v + 0.08 * random.normal(keys[k], v.shape) for k, v in z.items()}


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
WIDE = independent_proposal(
    jnp.array([1.007, 0.709, -0.662]), jnp.diag(jnp.array([0.052, 0.024, 0.072]) ** 2) * 2
)
DOUBLE = jax.config.jax_enable_x64
double_precision = pytest.mark.skipif(not DOUBLE, reason="elliptical_slice needs double precision")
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
    "irmh": WIDE,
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
STARTS = jax.tree.map(lambda v: jnp.stack([v, v + 0.02]), NEAR_MODE)


@pytest.mark.parametrize("name", SAMPLERS)
def test_every_entry_recovers_the_posterior_with_fixed_parameters(name, data):
    kernel = getattr(blackro, name)(regression, adaptation=None, **SAMPLERS[name])
    mcmc = run(kernel, *data, samples=20_000, chains=2, method="vectorized", init_params=STARTS)
    assert_matches_reference(mcmc.get_samples())


def normal_priors(x, y):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0).expand([1]).to_event(1))
    b = numpyro.sample("b", dist.MultivariateNormal(jnp.zeros(2), 4.0 * jnp.eye(2)))
    with numpyro.plate("data", len(x)):
        numpyro.sample("obs", dist.Normal(a[0] + b[0] * x, jnp.exp(b[1])), obs=y)


NORMAL_START = {"a": jnp.array([1.0]), "b": jnp.array([2.0, -0.7])}


@pytest.fixture(scope="module")
def normal_priors_reference(data):
    mcmc = MCMC(
        NumPyroNUTS(normal_priors), num_warmup=1_000, num_samples=8_000, progress_bar=False
    )
    mcmc.run(random.key(11), *data)
    return mcmc.get_samples()


def assert_matches(samples, reference, bias=0.25, spread=0.15):
    for name, exact in reference.items():
        error = jnp.abs(samples[name].mean(0) - exact.mean(0)) / exact.std(0)
        assert float(error.max()) < bias, name
        assert float(jnp.abs(samples[name].std(0) / exact.std(0) - 1).max()) < spread, name


@double_precision
def test_elliptical_slice_with_the_prior_of_the_model(data, normal_priors_reference):
    kernel = blackro.elliptical_slice(normal_priors)
    draws = run(kernel, *data, samples=20_000, init_params=NORMAL_START).get_samples()
    assert_matches(draws, normal_priors_reference)


@double_precision
def test_elliptical_slice_with_a_gaussian_of_the_caller(data):
    kernel = blackro.elliptical_slice(regression, **GAUSS)
    mcmc = run(kernel, *data, samples=20_000, chains=2, method="vectorized", init_params=STARTS)
    assert_matches_reference(mcmc.get_samples())


@pytest.mark.skipif(DOUBLE, reason="the error is for single precision")
@pytest.mark.parametrize("parameters", [GAUSS, {}], ids=["given", "prior"])
def test_elliptical_slice_does_not_start_in_single_precision(parameters, data):
    model = regression if parameters else normal_priors
    with pytest.raises(ValueError, match="jax_enable_x64"):
        run(blackro.elliptical_slice(model, **parameters), *data, warmup=0, samples=2)


def test_the_prior_of_the_two_gaussian_samplers_must_be_a_fixed_gaussian(data):
    def hierarchy(x, y):
        scale = numpyro.sample("scale", dist.Normal(0.0, 1.0))
        a = numpyro.sample("a", dist.Normal(0.0, jnp.exp(scale)))
        numpyro.sample("obs", dist.Normal(a * x, 1.0), obs=y)

    def rescaled(x, y):
        with numpyro.handlers.scale(scale=2.0):
            a = numpyro.sample("a", dist.Normal(0.0, 1.0))
        numpyro.sample("obs", dist.Normal(a * x, 1.0), obs=y)

    with pytest.raises(ValueError, match="'b' has a HalfNormal prior"):
        run(blackro.mgrad_gaussian(regression, step_size=0.005), *data, warmup=0, samples=2)
    with pytest.raises(ValueError, match="'a' has a rescaled log density"):
        run(blackro.mgrad_gaussian(rescaled, step_size=0.005), *data, warmup=0, samples=2)
    with pytest.raises(ValueError, match=r"'a' has a prior that depends on .*'scale'"):
        run(blackro.mgrad_gaussian(hierarchy, step_size=0.005), *data, warmup=0, samples=2)


CORRELATED = jnp.array([[4.0, 1.5, -1.0], [1.5, 3.0, 0.5], [-1.0, 0.5, 2.0]])


@pytest.mark.parametrize(
    "gaussian",
    [
        {},
        dict(cov_svd=svd_from_covariance(4.0 * jnp.eye(3))),
        dict(cov_svd=svd_from_covariance(CORRELATED)),
        dict(covariance=CORRELATED, cov_svd=svd_from_covariance(CORRELATED)),
    ],
    ids=["prior", "svd", "correlated_svd", "correlated_both"],
)
def test_mgrad_gaussian_with_the_prior_of_the_model(gaussian, data, normal_priors_reference):
    kernel = blackro.mgrad_gaussian(normal_priors, step_size=0.005, **gaussian)
    draws = run(kernel, *data, samples=40_000, init_params=NORMAL_START).get_samples()
    assert_matches(draws, normal_priors_reference)


def test_mgrad_gaussian_rejects_a_covariance_and_a_decomposition_of_another_matrix():
    other = svd_from_covariance(0.004 * jnp.eye(3))
    with pytest.raises(ValueError, match="covariance and cov_svd of the same matrix"):
        blackro.mgrad_gaussian(regression, step_size=0.005, covariance=CORRELATED, cov_svd=other)


def test_mgrad_gaussian_takes_a_large_kernel_matrix_with_its_decomposition():
    points = jnp.linspace(0.0, 10.0, 500)
    kernel_matrix = jnp.exp(-0.5 * (points[:, None] - points[None, :]) ** 2) + 1e-4 * jnp.eye(500)
    decomposition = tuple(svd_from_covariance(kernel_matrix))
    options = dict(covariance=kernel_matrix.tolist(), cov_svd=decomposition)
    assert isinstance(blackro.mgrad_gaussian(regression, step_size=0.1, **options), BlackJAXKernel)


def gaussian_adaptation(name, logdensity_fn, **gaussian):
    def adapt(rng_key, position, num_steps):
        reference = gaussian.get("cov", gaussian.get("covariance"))
        remainder = lambda z: logdensity_fn(z) - gaussian_part(z, gaussian["mean"], reference)  # noqa: E731
        algorithm = getattr(blackjax, name)(remainder, **gaussian)
        return AdaptationResults(algorithm.init(position), gaussian), None

    return AdaptationAlgorithm(adapt)


@double_precision
def test_elliptical_slice_takes_a_gaussian_from_an_adaptation_where_the_prior_has_none(data):
    adaptation = partial(gaussian_adaptation, "elliptical_slice", **GAUSS)
    kernel = blackro.elliptical_slice(regression, adaptation=adaptation)
    mcmc = run(kernel, *data, warmup=10, samples=20_000, init_params=NEAR_MODE)
    assert_matches_reference(mcmc.get_samples())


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
    state = kernel.init(random.key(0), 10, NORMAL_START, data, {})
    sampler = kernel._build(state.parameters, data, {})
    by_hand = gaussian_adaptation(name, kernel._logdensity_fn(data, {}), **wide)
    (expected, _), _ = by_hand.run(random.key(0), NORMAL_START, 10)
    built: Any = sampler.init(NORMAL_START, random.key(0))
    assert float(built.logdensity) == pytest.approx(float(expected.logdensity), rel=1e-5)


def test_adaptation_that_returns_the_step_size_keeps_the_prior_of_the_model(
    data, normal_priors_reference
):
    def adaptation(logdensity_fn):
        def adapt(rng_key, position, num_steps):
            prior = dict(mean=jnp.zeros(3), covariance=4.0 * jnp.eye(3))
            remainder = lambda z: logdensity_fn(z) - gaussian_part(z, *prior.values())  # noqa: E731
            state = blackjax.mgrad_gaussian(remainder, step_size=0.005, **prior).init(position)
            return AdaptationResults(state, {"step_size": jnp.asarray(0.005)}), None

        return AdaptationAlgorithm(adapt)

    kernel = blackro.mgrad_gaussian(normal_priors, adaptation=adaptation)
    draws = run(kernel, *data, warmup=10, samples=40_000, init_params=NORMAL_START).get_samples()
    assert_matches(draws, normal_priors_reference)


def test_gaussian_sampler_without_a_gaussian_raises(data):
    def adaptation(logdensity_fn):
        return AdaptationAlgorithm(
            lambda rng_key, position, num_steps: (AdaptationResults(position, {}), None)
        )

    kernel = blackro.mgrad_gaussian(regression, adaptation=adaptation, step_size=0.005)
    with pytest.raises(ValueError, match="needs covariance or cov_svd"):
        run(kernel, *data, warmup=10, samples=2)
    kernel = blackro.mgrad_gaussian(regression, step_size=0.005, covariance=None)
    with pytest.raises(ValueError, match="'b' has a HalfNormal prior"):
        run(kernel, *data, warmup=0, samples=2)


GROUPS = 1.0 + 0.8 * random.normal(random.key(0), (30,), "float32")
NOISY = GROUPS + 0.5 * random.normal(random.key(7), (30,), "float32")
LAPLACE = dict(step_size=0.25, inverse_mass_matrix=jnp.ones(2) * 0.05)


def groups_model(obs):
    mu = numpyro.sample("mu", dist.Normal(0, 2.0))
    tau = numpyro.sample("tau", dist.HalfNormal(1.0))
    with numpyro.plate("n", 30):
        t = numpyro.sample("t", dist.Normal(mu, tau))
        numpyro.sample("obs", dist.Normal(t, 0.5), obs=obs)
    numpyro.deterministic("t_mean", jnp.mean(t))


@pytest.fixture(scope="module")
def groups_reference():
    kernel = NumPyroNUTS(groups_model, target_accept_prob=0.9)
    mcmc = MCMC(kernel, num_warmup=1_000, num_samples=10_000, progress_bar=False)
    mcmc.run(random.key(11), NOISY)
    return mcmc.get_samples()


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("laplace_hmc", dict(num_integration_steps=8)),
        ("laplace_mhmc", dict(num_integration_steps=8)),
        ("laplace_dhmc", {}),
        ("laplace_dmhmc", {}),
    ],
)
def test_laplace_entries_return_every_site_and_match_nuts(name, parameters, groups_reference):
    options = dict(latent=["t"], optimizer_kwargs={"maxiter": 50}, **LAPLACE, **parameters)
    kernel = getattr(blackro, name)(groups_model, **options)
    draws = run(kernel, NOISY, samples=6_000, extra_fields=("info.lbfgs_hit_maxiter",))
    samples = draws.get_samples()
    assert samples["t"].shape == (6_000, 30)
    assert not draws.get_extra_fields()["info.lbfgs_hit_maxiter"].any()
    assert_matches(samples, groups_reference)
    centered = (samples["t"] - samples["mu"][:, None]) / samples["tau"][:, None]
    exact = (groups_reference["t"] - groups_reference["mu"][:, None]) / (
        groups_reference["tau"][:, None]
    )
    assert float(centered.var()) == pytest.approx(float(exact.var()), rel=0.07)


def test_laplace_latent_must_name_some_of_the_sites():
    with pytest.raises(ValueError, match=r"latent=\['nope'\] must name some, not all"):
        kernel = blackro.laplace_hmc(
            groups_model, latent="nope", num_integration_steps=2, **LAPLACE
        )
        run(kernel, NOISY, warmup=0, samples=2)
    with pytest.raises(ValueError, match="must name some, not all"):
        everything = ["mu", "tau", "t"]
        kernel = blackro.laplace_dhmc(groups_model, latent=everything, **LAPLACE)
        run(kernel, NOISY, warmup=0, samples=2)
    with pytest.raises(ValueError, match="latent"):
        blackro.laplace_hmc(groups_model, latent=[], num_integration_steps=2, **LAPLACE)


@pytest.mark.parametrize(
    "theta_init",
    [{"t": jnp.zeros(30), "mu": 0.0}, {"mu": 0.0}, {}, jnp.zeros(30)],
    ids=["another_site", "not_the_latent_site", "empty", "bare_array"],
)
def test_laplace_start_must_have_one_value_per_marginalized_site(theta_init):
    options = dict(latent="t", num_integration_steps=2, **LAPLACE)
    with pytest.raises(ValueError, match="theta_init as a dictionary with one start per site"):
        blackro.laplace_hmc(groups_model, theta_init=theta_init, **options)


def test_laplace_start_and_options_of_the_inner_optimizer_reach_blackjax():
    options = dict(latent="t", num_integration_steps=2, **LAPLACE)
    one = dict(optimizer_kwargs={"maxiter": 1}, **options)
    zeros = blackro.laplace_hmc(groups_model, **one)
    far = blackro.laplace_hmc(groups_model, theta_init={"t": jnp.full(30, 50.0)}, **one)
    modes = [
        kernel.init(random.key(0), 0, None, (NOISY,), {}).state.chain.theta_star["t"]
        for kernel in (zeros, far)
    ]
    assert float(jnp.abs(modes[0] - modes[1]).max()) > 1e-3
    fields = ("info.lbfgs_hit_maxiter",)
    stopped = run(far, NOISY, warmup=0, samples=5, extra_fields=fields).get_extra_fields()
    assert stopped["info.lbfgs_hit_maxiter"].all()


ADJUSTED_OPTIONS = {
    "target",
    "frac_tune1",
    "frac_tune2",
    "frac_tune3",
    "diagonal_preconditioning",
    "max",
    "num_windows",
    "tuning_factor",
    "target_num_integration_steps",
}
ROUTES = {
    "nuts": dict(
        tuner={
            "is_mass_matrix_diagonal",
            "initial_inverse_mass_matrix",
            "imm_shrinkage_to_previous",
            "initial_step_size",
            "target_acceptance_rate",
            "adaptation_info_fn",
            "max_num_doublings",
        },
        both={"integrator"},
        sampler={"divergence_threshold"},
        tuned={"step_size", "inverse_mass_matrix"},
        passed=dict(max_num_doublings=5),
    ),
    "hmc": dict(
        tuner={
            "is_mass_matrix_diagonal",
            "initial_inverse_mass_matrix",
            "imm_shrinkage_to_previous",
            "initial_step_size",
            "target_acceptance_rate",
            "adaptation_info_fn",
            "num_integration_steps",
        },
        both={"integrator"},
        sampler={"divergence_threshold", "build_proposal"},
        tuned={"step_size", "inverse_mass_matrix"},
        passed=dict(num_integration_steps=3),
    ),
    "mclmc": dict(
        tuner={
            "desired_energy_var",
            "frac_tune1",
            "frac_tune2",
            "frac_tune3",
            "trust_in_estimate",
            "num_effective_samples",
            "diagonal_preconditioning",
            "params",
            "l_factor",
        },
        both={"integrator"},
        sampler={"desired_energy_var_max_ratio"},
        tuned={"L", "step_size", "inverse_mass_matrix"},
        passed={},
    ),
    "adjusted_mclmc": dict(
        tuner=ADJUSTED_OPTIONS,
        both={"integrator", "L_proposal_factor"},
        sampler={"divergence_threshold"},
        tuned={"step_size", "inverse_mass_matrix", "integration_steps_params"},
        alias={"num_integration_steps"},
        passed=dict(target=0.9),
    ),
    "adjusted_mclmc_dynamic": dict(
        tuner=ADJUSTED_OPTIONS,
        both={"integrator", "L_proposal_factor"},
        sampler={"divergence_threshold", "next_random_arg_fn"},
        tuned={
            "step_size",
            "inverse_mass_matrix",
            "integration_steps_params",
            "integration_steps_fn",
        },
        passed=dict(target=0.9),
    ),
}
TUNERS = {
    "nuts": blackjax.window_adaptation,
    "hmc": blackjax.window_adaptation,
    "mclmc": mclmc_adaptation,
    "adjusted_mclmc": adjusted_mclmc_adaptation,
    "adjusted_mclmc_dynamic": adjusted_mclmc_dynamic_adaptation,
}


@pytest.mark.parametrize("name", ROUTES)
def test_the_keyword_lists_of_a_default_tuner_agree_with_blackjax(name, data):
    route, algorithm = ROUTES[name], getattr(blackjax, name)
    constructor = set(keywords(algorithm.differentiable))
    named = set(keywords(TUNERS[name], skip=0)) - {"algorithm", "logdensity_fn"}
    step = set(keywords(algorithm.build_kernel(), skip=0))
    assert route["sampler"] | route["both"] <= constructor
    assert route["tuner"] | route["both"] <= named | step
    alias = route.get("alias", set())
    groups = [route["tuner"] & constructor, route["both"], route["sampler"], route["tuned"]]
    assert sorted(k for group in [*groups, alias] for k in group) == sorted(constructor)
    assert constructor & named == route["both"]
    kernel = getattr(blackro, name)(regression, **route["passed"])
    mcmc = run(kernel, *data, warmup=50, samples=2)
    returned = set(mcmc.last_state.parameters) | set(kernel._static)
    assert returned == route["tuned"] | (set(route["passed"]) & constructor)


@pytest.mark.parametrize("name", ROUTES)
def test_a_keyword_goes_to_every_place_that_names_it(name):
    route, entry = ROUTES[name], getattr(blackro, name)
    for keyword in route["tuner"] | route["both"] | route["sampler"]:
        value = jnp.ones(3) if keyword == "initial_inverse_mass_matrix" else 3
        kernel = entry(regression, **{**route["passed"], keyword: value})
        assert (keyword in kernel._adaptation.keywords) == (
            keyword in route["tuner"] | route["both"]
        ), keyword
        assert (keyword in kernel._parameters) == (keyword in route["sampler"] | route["both"]), (
            keyword
        )
    for keyword in route["tuned"] | route.get("alias", set()):
        with pytest.raises(TypeError, match=f"{name}.*default adaptation sets.*{keyword}"):
            entry(regression, **{**route["passed"], keyword: 3})


@pytest.mark.parametrize(
    ("name", "integrator", "parameters"),
    [
        ("nuts", yoshida, {}),
        ("hmc", yoshida, dict(num_integration_steps=3)),
        ("mclmc", isokinetic_velocity_verlet, {}),
        ("adjusted_mclmc", isokinetic_velocity_verlet, dict(target=0.9)),
        ("adjusted_mclmc_dynamic", isokinetic_velocity_verlet, dict(target=0.9)),
    ],
)
def test_an_integrator_reaches_the_tuner_and_the_sampler(name, integrator, parameters, data):
    api = getattr(blackjax, name)
    module = importlib.import_module(api.differentiable.__module__)
    build_kernel = module.build_kernel
    seen = {"tuner": [], "sampler": []}

    def spy(place):
        def builder(*args, **kwargs):
            call = inspect.signature(build_kernel).bind(*args, **kwargs)
            seen[place].append(call.arguments.get("integrator"))
            return build_kernel(*args, **kwargs)

        return builder

    module.build_kernel = spy("sampler")
    object.__setattr__(api, "build_kernel", spy("tuner"))
    try:
        kernel = getattr(blackro, name)(regression, integrator=integrator, **parameters)
        run(kernel, *data, warmup=60, samples=3)
    finally:
        module.build_kernel = build_kernel
        object.__setattr__(api, "build_kernel", build_kernel)
    assert seen["tuner"]
    assert seen["sampler"]
    assert all(given is integrator for given in seen["tuner"] + seen["sampler"])


@pytest.mark.parametrize(
    ("name", "parameters", "message"),
    [
        ("adjusted_mclmc", dict(target=0.9, target_num_integration_steps=2.5), "whole number"),
        ("adjusted_mclmc", dict(target=0.9, target_num_integration_steps=1), "below 1.1"),
        ("adjusted_mclmc_dynamic", dict(target=0.9, target_num_integration_steps=1), "below 1.1"),
        ("mclmc", dict(frac_tune1=0.0, frac_tune2=0.0, frac_tune3=0.0), "must not all be zero"),
    ],
)
def test_value_that_the_default_tuner_rejects_raises_when_the_entry_is_built(
    name, parameters, message
):
    with pytest.raises(ValueError, match=message):
        getattr(blackro, name)(regression, **parameters)


def test_tree_depth_that_an_adaptation_returns_is_the_depth_that_arviz_reads(data):
    shallow = partial(blackjax.window_adaptation, blackjax.nuts, max_num_doublings=2)
    kernel = nuts(regression, adaptation=shallow)
    assert kernel._max_tree_depth == 10
    run(kernel, *data, warmup=50, samples=5)
    assert kernel._max_tree_depth == 2


class LostState(NamedTuple):
    position: dict
    logdensity: jax.Array


@pytest.mark.parametrize(
    ("logdensity", "lost"), [(-1.5, False), (-jnp.inf, True), (jnp.nan, True)]
)
def test_state_without_a_finite_log_density_is_reported_as_diverging(logdensity, lost):
    state = LostState({"a": jnp.zeros(())}, jnp.asarray(logdensity))
    kernel_state = KernelState(state, None, {}, jnp.zeros((), int), random.key(0))
    assert bool(kernel_state.diverging) == lost


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("hmc", dict(num_integration_steps=2)),
        ("adjusted_mclmc", dict(target=0.9)),
        ("adjusted_mclmc_dynamic", dict(target=0.9)),
    ],
)
def test_the_other_default_tuners_recover_the_posterior(name, parameters, data):
    kernel = getattr(blackro, name)(regression, **parameters)
    options = dict(warmup=1_000, samples=5_000, chains=2, method="vectorized")
    assert_matches_reference(run(kernel, *data, **options).get_samples())


WRONG_CALLS = {
    "a NumPyro name": (
        TypeError,
        "nuts.*target_accept_prob",
        lambda: nuts(regression, target_accept_prob=0.9),
    ),
    "a misspelled adaptation": (
        ValueError,
        "nuts.*adaptation must be",
        lambda: nuts(regression, adaptation="defualt"),
    ),
    "cross_chain with the default tuner": (
        ValueError,
        "cross_chain",
        lambda: nuts(regression, cross_chain=True),
    ),
    "the adjusted tuner without its target": (
        TypeError,
        "adjusted_mclmc.*target",
        lambda: blackro.adjusted_mclmc(regression),
    ),
    "the static adjusted sampler without its steps": (
        TypeError,
        "adjusted_mclmc.*integration_steps_params",
        lambda: blackro.adjusted_mclmc(regression, adaptation=None, step_size=0.1),
    ),
    "hmc without its steps": (
        TypeError,
        "hmc.*num_integration_steps",
        lambda: blackro.hmc(regression),
    ),
    "a missing parameter": (TypeError, "mala.*step_size", lambda: blackro.mala(regression)),
    "no default tuner": (
        ValueError,
        "mala.*no default adaptation",
        lambda: blackro.mala(regression, step_size=1e-3, adaptation="default"),
    ),
    "a tuner keyword without the tuner": (
        TypeError,
        "nuts.*target_acceptance_rate",
        lambda: nuts(
            regression,
            adaptation=None,
            step_size=0.5,
            inverse_mass_matrix=IMM,
            target_acceptance_rate=0.9,
        ),
    ),
    "fixed parameters incomplete": (
        TypeError,
        "nuts.*inverse_mass_matrix",
        lambda: nuts(regression, adaptation=None, step_size=0.5),
    ),
    "a positional parameter": (TypeError, "positional", lambda: blackro.mala(regression, 0.01)),
    "a positional random step": (
        TypeError,
        "positional",
        lambda: blackro.additive_step_random_walk(regression, random_walk),
    ),
    "a misspelled Laplace keyword": (
        TypeError,
        "laplace_hmc.*stepsize",
        lambda: blackro.laplace_hmc(regression, latent="a", stepsize=1.0),
    ),
    "half a Gaussian": (
        TypeError,
        "elliptical_slice.*cov",
        lambda: blackro.elliptical_slice(regression, mean=jnp.zeros(3)),
    ),
    "a mean without a covariance": (
        TypeError,
        "mgrad_gaussian.*covariance",
        lambda: blackro.mgrad_gaussian(
            regression, mean=jnp.zeros(3), cov_svd=svd_from_covariance(jnp.eye(3))
        ),
    ),
}


@pytest.mark.parametrize("case", WRONG_CALLS)
def test_a_wrong_call_fails_when_the_entry_is_built(case):
    error, message, call = WRONG_CALLS[case]
    with pytest.raises(error, match=message):
        call()


ADAPTATIONS = {
    "window": WINDOW,
    "low_rank": partial(blackjax.window_adaptation_low_rank, blackjax.nuts),
    "staged": partial(blackjax.staged_adaptation, blackjax.nuts),
    "pathfinder": partial(blackjax.pathfinder_adaptation, blackjax.nuts),
}


@pytest.mark.parametrize("name", ADAPTATIONS)
def test_blackjax_adaptations_work_unchanged(name, data):
    mcmc = run(BlackJAXKernel(regression, blackjax.nuts, ADAPTATIONS[name]), *data, samples=4_000)
    assert_matches_reference(mcmc.get_samples())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("entry", [nuts, mclmc])
def test_default_tuners_on_every_chain_method(entry, method, data):
    mcmc = run(entry(regression), *data, warmup=1_000, samples=2_000, chains=4, method=method)
    assert_matches_reference(mcmc.get_samples())


def test_callable_chain_method(data):
    mcmc = run(nuts(regression), *data, samples=2_000, chains=2, method=jax.vmap)
    assert_matches_reference(mcmc.get_samples())


def test_num_warmup_is_the_adaptation_budget(data):
    seen = []

    def adaptation(logdensity_fn):
        inner = WINDOW(logdensity_fn)

        def spy(key, position, num_steps):
            seen.append(num_steps)
            return inner.run(key, position, num_steps=num_steps)

        return AdaptationAlgorithm(spy)

    mcmc = run(BlackJAXKernel(regression, blackjax.nuts, adaptation), *data, warmup=321, samples=5)
    assert seen == [321]
    assert int(mcmc.last_state.skip) == 0


def test_skipped_iterations_leave_the_state_alone(data):
    kernel = nuts(regression)
    first = kernel.init(random.key(0), 100, None, data, {})
    second = kernel.sample(first, data, {})
    assert int(first.skip) == 100
    assert int(second.skip) == 99
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first.state, second.state))


def test_without_adaptation_warmup_is_burn_in(data):
    kernel = BlackJAXKernel(regression, blackjax.slice_sampling, width=0.2)
    assert_matches_reference(run(kernel, *data, samples=20_000).get_samples())


def test_user_value_and_tuned_value_clash(data):
    kernel = BlackJAXKernel(regression, blackjax.nuts, WINDOW, step_size=1e-3)
    with pytest.raises(TypeError, match="multiple values for keyword argument 'step_size'"):
        run(kernel, *data, warmup=50, samples=5)


def test_num_warmup_zero_needs_explicit_parameters(data):
    with pytest.raises(TypeError, match="step_size"):
        run(nuts(regression), *data, warmup=0, samples=5)
    kernel = BlackJAXKernel(regression, blackjax.nuts, step_size=0.5, inverse_mass_matrix=IMM)
    mcmc = run(kernel, *data, warmup=0, samples=4_000, init_params=NEAR_MODE)
    assert_matches_reference(mcmc.get_samples())


def test_integrator_given_to_both_places():
    adaptation = partial(blackjax.window_adaptation, blackjax.nuts, integrator=yoshida)
    kernel = BlackJAXKernel(standard_normal, blackjax.nuts, adaptation, integrator=yoshida)
    draws = np.asarray(run(kernel).get_samples()["x"])
    assert len(np.unique(draws[:, 0])) > 900
    assert abs(draws.std() - 1) < 0.03


def test_tuned_values_differ_per_chain_and_static_ones_stay_on_the_kernel(data):
    kernel = nuts(regression, max_num_doublings=6)
    mcmc = run(kernel, *data, chains=2, samples=100)
    assert set(mcmc.last_state.parameters) == {"step_size", "inverse_mass_matrix"}
    assert mcmc.last_state.parameters["step_size"].shape == (2,)
    assert kernel._static == {"max_num_doublings": 6}


@pytest.mark.parametrize("kind", ["int", "callable"])
def test_tuned_value_cannot_become_static(kind, data):
    def adaptation(logdensity_fn):
        def adapt(key, position, num_steps):
            inner = WINDOW(logdensity_fn)
            (state, parameters), info = inner.run(key, position, num_steps=num_steps)
            n = 5 / parameters["step_size"]
            extra = {"num_integration_steps": int(n)} if kind == "int" else {"hidden": lambda: n}
            return AdaptationResults(state, {**parameters, **extra}), info

        return AdaptationAlgorithm(adapt)

    def algorithm(logdensity_fn, step_size, inverse_mass_matrix, hidden):
        return blackjax.nuts(logdensity_fn, step_size * hidden(), inverse_mass_matrix)

    kernel = BlackJAXKernel(regression, algorithm, adaptation)
    errors = (jax.errors.ConcretizationTypeError, jax.errors.UnexpectedTracerError)
    with pytest.raises(errors):
        run(kernel, *data, warmup=50, samples=5, chains=2)


def test_numpyro_fields_and_exclusions(data):
    fields = ("~z.mu", "info.acceptance_rate", "parameters.step_size")
    mcmc = run(nuts(regression), *data, samples=50, chains=2, extra_fields=fields)
    assert set(mcmc.get_samples()) == {"a", "b", "sigma"}
    extra = mcmc.get_extra_fields(group_by_chain=True)
    assert set(extra) == {"diverging", "info.acceptance_rate", "parameters.step_size"}
    assert all(v.shape == (2, 50) for v in extra.values())


def test_divergences_are_always_reported(data, capsys):
    kernel = BlackJAXKernel(funnel, blackjax.nuts, step_size=0.8, inverse_mass_matrix=jnp.ones(10))
    mcmc = run(kernel, samples=1_000, extra_fields=("info.is_divergent",))
    extra = mcmc.get_extra_fields()
    assert int(extra["diverging"].sum()) == int(extra["info.is_divergent"].sum()) > 0
    mcmc.print_summary()
    assert "Number of divergences" in capsys.readouterr().out
    slices = run(BlackJAXKernel(regression, blackjax.slice_sampling, width=0.2), *data, samples=50)
    assert not slices.get_extra_fields()["diverging"].any()


def test_cross_chain_adaptation_through_an_entry(data):
    chees = partial(chees_adaptation, num_chains=32, step_size=0.1, optim=optax.adam(0.02))
    kernel = blackro.dhmc(regression, adaptation=chees, cross_chain=True)
    starts = jax.tree.map(
        lambda v, key: v + 0.1 * random.normal(key, (32,)),
        NEAR_MODE,
        dict(zip(NEAR_MODE, random.split(random.key(3), 3), strict=True)),
    )
    options = dict(warmup=1_000, samples=500, chains=32, method="vectorized")
    mcmc = run(kernel, *data, init_params=starts, **options)
    assert_matches_reference(mcmc.get_samples())
    with pytest.raises(ValueError, match="vectorized"):
        run(kernel, *data, chains=2, method="sequential")


def test_new_data_under_jit_model_args(data):
    x, y = data
    mcmc = run(nuts(regression), x, y, jit_model_args=True)
    mcmc.run(random.key(0), x, y + 3)
    assert abs(float(mcmc.get_samples()["a"].mean()) - 4.0075) < 0.02


def test_continuation_does_not_adapt_again(data):
    calls = []

    def adaptation(logdensity_fn):
        calls.append(1)
        return WINDOW(logdensity_fn)

    mcmc = run(BlackJAXKernel(regression, blackjax.nuts, adaptation), *data)
    before = len(calls)
    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.key(1), *data)
    assert len(calls) == before
    assert_matches_reference(mcmc.get_samples())


def test_pickle_then_continue(data):
    mcmc = pickle.loads(pickle.dumps(run(nuts(regression), *data)))  # noqa: S301
    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.key(1), *data)
    assert_matches_reference(mcmc.get_samples())


def test_thinning(data):
    assert run(nuts(regression), *data, samples=100, thinning=5).get_samples()["a"].shape == (20,)


def test_discrete_latents_are_summed_out(mixture_rows):
    start = {"m": jnp.array([-2.0, 2.0])}
    m = run(nuts(mixture), mixture_rows, init_params=start).get_samples()["m"].mean(0)
    np.testing.assert_allclose(m, [-1.97, 1.98], atol=0.05)


def test_exact_samplers_reject_subsampling(many_rows):
    with pytest.raises(ValueError, match="subsampl"):
        run(nuts(partial(normal_with_batch, batch=100)), many_rows, warmup=10, samples=5)


def test_sampler_without_a_position_is_rejected(data):
    orbital = dict(step_size=0.05, inverse_mass_matrix=jnp.ones(3), period=8)
    with pytest.raises(AttributeError, match="position"):
        run(BlackJAXKernel(regression, blackjax.orbital_hmc, **orbital), *data, samples=5)


def test_sampler_with_missing_sites_is_rejected(data):
    def only_a(logdensity_fn):
        fixed = {k: v for k, v in NEAR_MODE.items() if k != "a"}
        inner = blackjax.mala(lambda z: logdensity_fn({**z, **fixed}), 1e-3)
        return inner._replace(init=lambda z, key: inner.init({"a": z["a"]}))

    with pytest.raises(ValueError, match="one position per latent site"):
        run(BlackJAXKernel(regression, only_a), *data, samples=5)


def test_missing_site_is_an_error_when_mapping_back(data):
    kernel = nuts(regression)
    kernel.init(random.key(0), 10, None, data, {})
    constrain = kernel.postprocess_fn(data, {})
    assert set(constrain(NEAR_MODE)) == {"a", "b", "sigma", "mu"}
    with pytest.raises(AssertionError):
        constrain({k: v for k, v in NEAR_MODE.items() if k != "sigma"})


def param_model(x, y=None):
    w = numpyro.param("w", lambda key: 0.3 * random.normal(key))
    a = numpyro.sample("a", dist.Normal(w, 2.0))
    b = numpyro.sample("b", dist.HalfNormal(2.0))
    sigma = numpyro.sample("sigma", dist.Exponential(1.0))
    numpyro.sample("obs", dist.Normal(a + w + b * x, sigma), obs=y)


def distinct_draws(mcmc):
    draws = np.asarray(mcmc.get_samples(group_by_chain=True)["a"])
    return [len(np.unique(chain)) for chain in draws]


def test_every_chain_and_run_uses_the_density_of_the_first_init(data):
    mcmc = run(nuts(param_model), *data, warmup=300, samples=300, chains=3)
    assert min(distinct_draws(mcmc)) > 150
    mcmc.run(random.key(1), *data)
    assert min(distinct_draws(mcmc)) > 150


def test_a_later_run_reads_the_draws_through_its_own_supports():
    def bounded(upper, y):
        theta = numpyro.sample("theta", dist.Uniform(0.0, upper))
        numpyro.sample("obs", dist.Normal(theta, 1.0), obs=y)

    y = 8.0 + random.normal(random.key(0), (50,), "float32")
    mcmc = run(nuts(bounded), 5.0, y, warmup=300, samples=500)
    assert float(mcmc.get_samples()["theta"].max()) <= 5.0
    mcmc.run(random.key(1), 20.0, y)
    assert abs(float(mcmc.get_samples()["theta"].mean() - y.mean())) < 0.1


def test_sequential_chains_share_one_compiled_adaptation(data):
    calls = []

    def adaptation(logdensity_fn):
        calls.append(1)
        return WINDOW(logdensity_fn)

    kernel = BlackJAXKernel(regression, blackjax.nuts, adaptation)
    mcmc = run(kernel, *data, warmup=100, samples=20, chains=3)
    assert len(calls) == 1
    step_sizes = np.asarray(mcmc.last_state.parameters["step_size"])
    assert len(np.unique(step_sizes)) == 3
    mcmc.run(random.key(1), *data)
    assert len(calls) == 2


def test_mclmc_reports_no_divergence_before_the_first_step(data):
    kernel = mclmc(regression)
    assert not bool(kernel.init(random.key(0), 100, None, data, {}).diverging)
    mcmc = MCMC(mclmc(regression), num_warmup=100, num_samples=50, progress_bar=False)
    mcmc.warmup(random.key(0), *data, collect_warmup=True)
    assert not mcmc.get_extra_fields()["diverging"].any()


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


def test_gradient_free_sampler_on_a_model_without_reverse_mode():
    y = 1.0 + 0.5 * random.normal(random.key(0), (50,), "float32")
    with pytest.raises(ValueError, match="Reverse-mode differentiation does not work"):
        run(BlackJAXKernel(newton_model, blackjax.slice_sampling, width=0.5), y, samples=5)
    kernel = BlackJAXKernel(newton_model, blackjax.slice_sampling, width=0.5, validate_grad=False)
    theta = run(kernel, y, warmup=1_000, samples=10_000).get_samples()["theta"]
    assert abs(float(theta.mean()) - 2.197) < 0.05
    assert abs(float(theta.std()) - 0.302) < 0.03


def test_meads_adaptation_from_starts_near_the_posterior(data):
    chains = 32
    start = {
        name: value + 0.1 * random.normal(random.key(index), (chains,))
        for index, (name, value) in enumerate(NEAR_MODE.items())
    }
    meads = partial(blackjax.meads_adaptation, num_chains=chains)
    kernel = BlackJAXKernel(regression, blackjax.ghmc, meads, cross_chain=True)
    options = dict(warmup=1_000, samples=500, chains=chains, method="vectorized")
    mcmc = run(kernel, *data, init_params=start, **options)
    assert_matches_reference(mcmc.get_samples())
    assert not mcmc.get_extra_fields()["diverging"].any()


@pytest.mark.parametrize("chains", [1, 2])
def test_cross_chain_without_a_running_adaptation_needs_no_vectorized_chains(data, chains):
    kernel = BlackJAXKernel(regression, blackjax.mala, cross_chain=True, step_size=3e-4)
    mcmc = run(kernel, *data, warmup=0, samples=10, chains=chains)
    assert mcmc.get_samples()["a"].shape == (10 * chains,)


def test_cross_chain_with_a_running_adaptation_needs_vectorized_chains(data):
    kernel = BlackJAXKernel(regression, blackjax.nuts, WINDOW, cross_chain=True)
    with pytest.raises(ValueError, match="vectorized"):
        run(kernel, *data, warmup=50, samples=10)


def test_cross_chain_without_a_running_adaptation_is_per_chain(data):
    start = jax.tree.map(lambda v: jnp.stack([v, v + 0.02]), NEAR_MODE)
    options = dict(warmup=0, samples=50, chains=2, method="vectorized", init_params=start)
    draws = [
        run(
            BlackJAXKernel(regression, blackjax.mala, cross_chain=flag, step_size=3e-4),
            *data,
            **options,
        )
        for flag in (True, False)
    ]
    np.testing.assert_array_equal(draws[0].get_samples()["a"], draws[1].get_samples()["a"])


def test_a_saved_state_needs_the_kernel_that_made_it(data):
    kernel = nuts(regression, max_num_doublings=6)
    state = run(kernel, *data, samples=10).last_state
    same = MCMC(kernel, num_warmup=0, num_samples=2_000, progress_bar=False)
    same.post_warmup_state = state
    same.run(random.key(1), *data)
    assert_matches_reference(same.get_samples())
    fresh = MCMC(nuts(regression), num_warmup=0, num_samples=10, progress_bar=False)
    fresh.post_warmup_state = state
    with pytest.raises(TypeError, match="step_size"):
        fresh.run(random.key(1), *data)
