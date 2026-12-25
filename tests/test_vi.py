"""Tests of `blackro.vi`: the five entries and the public `VI` class."""

import inspect
from functools import cache

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import pytest
from blackjax.vi.meanfield_vi import RenyiAlpha
from conftest import REFERENCE, assert_matches_reference, regression
from jax import random
from jax.flatten_util import ravel_pytree
from numpyro.infer import Predictive
from numpyro.infer.util import initialize_model

from blackro.util import inference_adapter
from blackro.vi import VI, VIResult, fullrank_vi, meanfield_vi, multipathfinder, pathfinder, svgd

ENTRIES = ("meanfield_vi", "fullrank_vi", "pathfinder", "multipathfinder", "svgd")
WITH_GUIDE = ENTRIES[:4]
X_NEW = jnp.linspace(-1.0, 1.0, 7)


def local(x, y=None):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    with numpyro.plate("data", len(x)):
        z = numpyro.sample("z", dist.Normal(0.0, 0.3))
        numpyro.sample("obs", dist.Normal(a + z + 2.0 * x, 0.5), obs=y)


def build(name, model=regression, quick=False):
    if name == "meanfield_vi":
        num_steps = 200 if quick else 2_000
        return meanfield_vi(model, optimizer=optax.adam(1e-2), num_steps=num_steps, num_samples=20)
    if name == "fullrank_vi":
        if quick:
            return fullrank_vi(model, optimizer=optax.adam(1e-2), num_steps=200, num_samples=20)
        return fullrank_vi(model, optimizer=optax.adam(1e-2), num_steps=20_000)
    if name == "pathfinder":
        return pathfinder(model)
    if name == "multipathfinder":
        return multipathfinder(model, num_paths=2, num_samples=100 if quick else 5_000)
    num_steps, num_particles = (20, 20) if quick else (300, 200)
    optimizer = optax.adam(optax.cosine_decay_schedule(0.1, num_steps), b2=0.9)
    return svgd(model, optimizer=optimizer, num_steps=num_steps, num_particles=num_particles)


@pytest.fixture(scope="module")
def fitted(data):
    @cache
    def fit(name):
        vi = build(name)
        return vi, jax.jit(vi.run)(random.key(0), *data)

    return fit


def errors(samples):
    bias = max(abs(float(samples[k].mean()) - mean) / sd for k, (mean, sd) in REFERENCE.items())
    spread = max(abs(float(samples[k].std()) / sd - 1) for k, (_, sd) in REFERENCE.items())
    return bias, spread


@pytest.mark.parametrize("name", ["meanfield_vi", "fullrank_vi", "multipathfinder", "svgd"])
def test_entry_recovers_the_regression_posterior(name, fitted, data):
    _, result = fitted(name)
    assert_matches_reference(result.samples)
    np.testing.assert_allclose(
        result.samples["mu"],
        result.samples["a"][:, None] + result.samples["b"][:, None] * data[0],
        rtol=1e-5,
        atol=1e-5,
    )


def test_pathfinder_recovers_the_regression_posterior_for_the_median_key(data):
    """Over 10 sets of 10 keys the largest median was 0.28 for the bias and 0.13 for the spread."""
    vi = pathfinder(regression)
    samples = jax.vmap(lambda key: vi.run(key, *data).samples)(random.split(random.key(0), 10))
    found = np.array(
        [errors({site: draws[i] for site, draws in samples.items()}) for i in range(10)]
    )
    bias, spread = np.median(found, axis=0)
    assert bias < 0.5
    assert spread < 0.17


def test_multipathfinder_repeats_fewer_draws_from_a_larger_pool(data):
    """Over 40 keys: 468 to 580 distinct draws of 1,000 at the default, 822 to 962 at 2,500."""

    def distinct(**parameters):
        result = multipathfinder(regression, num_paths=4, **parameters).run(random.key(0), *data)
        return len(np.unique(np.asarray(result.samples["a"])))

    assert distinct() < 650
    assert distinct(num_samples=2_500) > 750


@pytest.mark.parametrize("name", ENTRIES)
def test_result_holds_arrays_only_and_run_batches_over_keys(name, data):
    vi = build(name, quick=True)
    results = jax.vmap(lambda key: vi.run(key, *data))(random.split(random.key(1), 3))
    assert isinstance(results, VIResult)
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(results))
    num_draws = 20 if name == "svgd" else 1_000
    assert results.samples["a"].shape == (3, num_draws)
    assert results.samples["mu"].shape == (3, num_draws, 100)
    assert len(np.unique(np.asarray(results.samples["a"].mean(axis=1)))) == 3
    assert set(results.params) == {
        jax.tree_util.keystr(path)
        for path, _ in jax.tree_util.tree_flatten_with_path(results.state)[0]
    }


@pytest.mark.parametrize("name", WITH_GUIDE)
def test_guide_works_after_a_compiled_run_and_a_run_with_data_of_another_size(name, data):
    x, y = data
    vi = build(name, model=local, quick=True)
    compiled = jax.jit(vi.run)
    first = compiled(random.key(0), x, y)
    compiled(random.key(0), x[:50], y[:50])
    posterior = Predictive(vi.guide, params=first.params, num_samples=1_000)(random.key(1), x, y)
    assert posterior["z"].shape == (1_000, 100)
    assert abs(posterior["a"].mean() - first.samples["a"].mean()) < 0.25 * first.samples["a"].std()
    np.testing.assert_allclose(posterior["a"].std(), first.samples["a"].std(), rtol=0.2)


def assert_same_approximation(samples, result):
    for site in REFERENCE:
        mean, sd = float(result.samples[site].mean()), float(result.samples[site].std())
        assert abs(float(samples[site].mean()) - mean) < 0.2 * sd, site
        assert abs(float(samples[site].std()) / sd - 1) < 0.15, site


@pytest.mark.parametrize("name", WITH_GUIDE)
def test_guide_draws_the_fitted_approximation_with_its_deterministic_sites(name, fitted, data):
    vi, result = fitted(name)
    posterior = Predictive(vi.guide, params=result.params, num_samples=2_000)(random.key(7), *data)
    assert set(posterior) == {"a", "b", "sigma", "mu"}
    assert_same_approximation(posterior, result)
    np.testing.assert_allclose(
        posterior["mu"],
        posterior["a"][:, None] + posterior["b"][:, None] * data[0],
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("name", WITH_GUIDE)
def test_guide_predicts_without_the_observations_at_new_inputs(name, fitted):
    vi, result = fitted(name)
    predictive = Predictive(regression, guide=vi.guide, params=result.params, num_samples=2_000)
    predictions = predictive(random.key(8), X_NEW)
    assert predictions["obs"].shape == (2_000, 7)
    line = result.samples["a"][:, None] + result.samples["b"][:, None] * X_NEW
    sd = jnp.sqrt((result.samples["sigma"] ** 2).mean() + line.var(axis=0))
    np.testing.assert_allclose(predictions["obs"].mean(axis=0), line.mean(axis=0), atol=0.06)
    np.testing.assert_allclose(predictions["obs"].std(axis=0), sd, rtol=0.1)


@pytest.mark.parametrize("name", WITH_GUIDE)
def test_guide_converts_with_from_numpyro_svi(name, fitted, data):
    az = pytest.importorskip("arviz")
    vi, result = fitted(name)
    idata = az.from_numpyro_svi(
        vi, svi_result=result, model_args=data, num_samples=2_000, log_likelihood=True
    )
    assert idata["posterior"]["a"].dims == ("sample",)
    assert idata["posterior"]["mu"].shape == (2_000, 100)
    assert idata["log_likelihood"]["obs"].shape == (2_000, 100)
    posterior = {site: idata["posterior"][site].to_numpy() for site in REFERENCE}
    assert_same_approximation(posterior, result)
    np.testing.assert_allclose(idata["observed_data"]["obs"], data[1])


@pytest.mark.parametrize("name", ENTRIES)
def test_draws_convert_with_the_inference_adapter(name, fitted, data):
    az = pytest.importorskip("arviz")
    _, result = fitted(name)
    adapter = inference_adapter(regression, result.samples, model_args=data)
    idata = az.from_numpyro(adapter, log_likelihood=True)
    num_draws = result.samples["a"].shape[0]
    np.testing.assert_allclose(idata["posterior"]["a"], result.samples["a"])
    assert idata["posterior"]["a"].dims == ("sample",)
    assert idata["log_likelihood"]["obs"].shape == (num_draws, 100)
    scale = result.samples["sigma"][0]
    expected = dist.Normal(result.samples["mu"][0], scale).log_prob(data[1])
    np.testing.assert_allclose(idata["log_likelihood"]["obs"][0], expected, rtol=1e-4, atol=1e-4)


def test_guide_takes_one_fit_selected_from_batched_params(data):
    x, y = data
    vi = build("meanfield_vi")
    results = jax.vmap(lambda key: vi.run(key, x, y))(random.split(random.key(1), 3))
    one = jax.tree.map(lambda leaf: leaf[2], results.params)
    posterior = Predictive(vi.guide, params=one, num_samples=2_000)(random.key(2), x, y)
    assert posterior["a"].shape == (2_000,)
    assert_matches_reference(posterior)


def test_guide_rejects_batched_params_that_broadcast_against_the_data(data):
    x, y = data
    vi = build("meanfield_vi", quick=True)
    results = jax.vmap(lambda key: vi.run(key, x, y))(random.split(random.key(1), 3))
    predictive = Predictive(regression, guide=vi.guide, params=results.params, num_samples=10)
    with pytest.raises(ValueError, match="params of one run"):
        predictive(random.key(2), x[:3])


def test_guide_rejects_params_of_another_approximation(fitted, data):
    vi, _ = fitted("meanfield_vi")
    _, other = fitted("pathfinder")
    predictive = Predictive(vi.guide, params=other.params, num_samples=10)
    with pytest.raises(ValueError, match="params has no"):
        predictive(random.key(2), *data)


def test_guide_raises_before_the_first_run():
    vi = build("pathfinder")
    with pytest.raises(RuntimeError, match="call run first"):
        vi.guide  # noqa: B018


def test_svgd_has_no_guide_and_names_the_route_for_predictions(fitted):
    vi, result = fitted("svgd")
    with pytest.raises(
        RuntimeError, match=r"Predictive\(model, posterior_samples=result.samples\)"
    ):
        vi.guide  # noqa: B018
    predictions = Predictive(regression, posterior_samples=result.samples)(random.key(3), X_NEW)
    assert predictions["obs"].shape == (200, 7)


def test_svgd_reports_the_mean_log_density_of_the_particles_at_every_step(fitted):
    _, result = fitted("svgd")
    assert result.info.shape == (300,)
    assert result.info[-1] > result.info[0] + 100.0
    assert abs(result.info[-1] - result.info[-50]) < 0.1
    assert result.samples["a"].shape == (200,)
    assert len(np.unique(np.asarray(result.samples["a"]))) == 200


def test_svgd_passes_its_own_kernel_parameters_to_init(data):
    def kernel(x, y, width):
        difference = ravel_pytree(jax.tree.map(jnp.subtract, x, y))[0]
        return jnp.exp(-(difference**2).sum() / width)

    kernel_parameters = {"width": 0.5}
    vi = svgd(
        regression,
        optimizer=optax.adam(0.1),
        num_steps=5,
        num_particles=10,
        kernel_parameters=kernel_parameters,
        kernel=kernel,
        update_kernel_parameters=lambda state: state,
    )
    result = jax.jit(vi.run)(random.key(0), *data)
    assert float(result.state.kernel_parameters["width"]) == 0.5


def test_svgd_gives_the_same_draws_in_a_second_run_after_a_compiled_one(data):
    vi = build("svgd", quick=True)
    first = jax.jit(vi.run)(random.key(0), *data)
    second = vi.run(random.key(0), *data)
    assert float(first.state.kernel_parameters["length_scale"]) != 1.0
    np.testing.assert_allclose(second.samples["a"], first.samples["a"], rtol=1e-3, atol=1e-3)


def test_arguments_reach_blackjax_where_it_takes_them(data):
    key = random.key(0)
    adam = optax.adam(1e-2)
    result = meanfield_vi(regression, optimizer=adam, num_steps=7, num_draws=11).run(key, *data)
    assert result.info.elbo.shape == (7,)
    assert result.samples["a"].shape == (11,)
    result = pathfinder(regression, maxiter=5, maxcor=3, num_draws=11).run(key, *data)
    assert result.info.path.elbo.shape == (6,)
    assert result.state.beta.shape == (3, 6)
    assert result.samples["a"].shape == (11,)
    vi = multipathfinder(regression, num_paths=3, num_samples=13, maxcor=4, num_draws=11)
    result = vi.run(key, *data)
    assert result.state.path_states.beta.shape == (3, 3, 8)
    assert result.state.logp.shape == (3, 13)
    assert result.samples["a"].shape == (11,)
    short = multipathfinder(regression, num_paths=3, num_samples=13, maxiter=1).run(key, *data)
    assert jnp.all(short.state.path_states.elbo < result.state.path_states.elbo)


def test_objective_and_stl_estimator_reach_the_constructor(data):
    renyi = {"objective": RenyiAlpha(0.5), "optimizer": optax.adam(1e-2), "num_steps": 3}
    with pytest.raises(ValueError, match="stl_estimator"):
        fullrank_vi(regression, **renyi).run(random.key(0), *data)
    result = fullrank_vi(regression, stl_estimator=False, **renyi).run(random.key(0), *data)
    assert jnp.isfinite(result.info.elbo).all()


def test_defaults_are_those_of_blackjax():
    approximate = inspect.signature(blackjax.vi.pathfinder.approximate).parameters
    for entry in (pathfinder, multipathfinder):
        own = inspect.signature(entry).parameters
        for name in ("num_samples", "maxiter", "maxcor", "maxls", "gtol", "ftol"):
            assert own[name].default == approximate[name].default
    for entry in (meanfield_vi, fullrank_vi):
        module = getattr(blackjax.vi, entry.__name__)
        upstream = inspect.signature(module.as_top_level_api).parameters
        assert inspect.signature(entry).parameters["num_samples"].default == (
            upstream["num_samples"].default
        )


def start_and_keys(key, data, num_starts=None):
    key_init, key_fit, key_draw = random.split(key, 3)
    if num_starts is not None:
        key_init = random.split(key_init, num_starts)
    info = initialize_model(key_init, regression, model_args=data)
    return info.param_info.z, lambda z: -info.potential_fn(z), key_fit, key_draw


@pytest.mark.parametrize("entry", [meanfield_vi, fullrank_vi])
def test_gaussian_entry_equals_blackjax_called_by_hand(entry, data):
    key, optimizer = random.key(42), optax.adam(1e-2)
    options = {"num_samples": 7, "stl_estimator": False}
    vi = entry(regression, optimizer=optimizer, num_steps=25, num_draws=13, **options)
    result = vi.run(key, *data)
    position, logdensity_fn, key_fit, key_draw = start_and_keys(key, data)
    algorithm = getattr(blackjax, entry.__name__)(logdensity_fn, optimizer, **options)
    state = algorithm.init(position)
    objective = []
    for step_key in random.split(key_fit, 25):
        state, info = algorithm.step(step_key, state)
        objective.append(info.elbo)
    draws = algorithm.sample(key_draw, state, 13)
    np.testing.assert_allclose(result.info.elbo, jnp.stack(objective), rtol=2e-4, atol=2e-3)
    np.testing.assert_allclose(result.samples["a"], draws["a"], rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(
        result.samples["sigma"], jnp.exp(draws["sigma"]), rtol=2e-4, atol=2e-4
    )


@pytest.mark.parametrize(
    "options", [{"maxiter": 7, "maxcor": 4, "gtol": 1e-3, "ftol": 1e-2}, {"maxls": 1}]
)
def test_pathfinder_entries_equal_blackjax_called_by_hand(options, data):
    key = random.key(42)
    result = pathfinder(regression, num_samples=17, num_draws=13, **options).run(key, *data)
    position, logdensity_fn, key_fit, key_draw = start_and_keys(key, data)
    algorithm = blackjax.pathfinder(logdensity_fn)
    state, _ = algorithm.init(key_fit, position, 17, **options)
    draws, _ = algorithm.sample(key_draw, state, 13)
    np.testing.assert_allclose(result.state.elbo, state.elbo, rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(result.samples["a"], draws["a"], rtol=5e-3, atol=5e-3)
    vi = multipathfinder(regression, num_paths=3, num_samples=17, num_draws=13, **options)
    result = vi.run(key, *data)
    positions, logdensity_fn, key_fit, key_draw = start_and_keys(key, data, num_starts=3)
    algorithm = blackjax.multipathfinder(logdensity_fn)
    state, _ = algorithm.init(key_fit, positions, 17, **options)
    draws = algorithm.sample(key_draw, state, 13)
    np.testing.assert_allclose(result.state.logp, state.logp, rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(result.samples["a"], draws["a"], rtol=5e-3, atol=5e-3)


def counts(x, y=None):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    with numpyro.plate("n", len(x)):
        numpyro.sample("obs", dist.Poisson(jnp.exp(a + 0.1 * x)), obs=y)


def test_guide_predicts_a_discrete_likelihood(data):
    x = data[0]
    y = random.poisson(random.key(3), jnp.exp(1.0 + 0.1 * x))
    vi = meanfield_vi(counts, optimizer=optax.adam(1e-2), num_steps=500)
    result = jax.jit(vi.run)(random.key(0), x, y)
    predictive = Predictive(counts, guide=vi.guide, params=result.params, num_samples=50)
    predictions = predictive(random.key(1), X_NEW)["obs"]
    assert predictions.shape == (50, 7)
    assert jnp.issubdtype(predictions.dtype, jnp.integer)
    assert abs(float(predictions.mean()) - float(y.mean())) < 0.5


def with_param(x, y=None):
    w = numpyro.param("w", lambda key: random.normal(key))
    a = numpyro.sample("a", dist.Normal(w, 2.0))
    numpyro.deterministic("shifted", a + w)
    numpyro.sample("obs", dist.Normal(a + 2.0 * x, 0.5), obs=y)


def test_param_site_keeps_the_value_of_the_fit_in_the_draws_and_in_the_guide(data):
    vi = meanfield_vi(with_param, optimizer=optax.adam(1e-2), num_steps=300)
    result = jax.jit(vi.run)(random.key(0), *data)
    w = result.params["w"]
    np.testing.assert_allclose(result.samples["shifted"], result.samples["a"] + w, rtol=1e-6)
    draws = Predictive(vi.guide, params=result.params, num_samples=20)(random.key(1), X_NEW)
    np.testing.assert_allclose(draws["shifted"], draws["a"] + w, rtol=1e-6)


def outside_support(y=None):
    a = numpyro.sample("a", dist.Normal(0.0, 1.0))
    numpyro.sample("obs", dist.Beta(jnp.exp(a), 2.0), obs=y)


@pytest.mark.filterwarnings("ignore:.*Out-of-support values")
def test_model_without_a_valid_start_raises_and_gives_nan_draws_when_compiled():
    vi = meanfield_vi(outside_support, optimizer=optax.adam(1e-2), num_steps=5)
    y = jnp.array([0.2, 0.5, 1.5])
    with pytest.raises(RuntimeError, match="Cannot find valid initial parameters"):
        vi.run(random.key(0), y)
    result = jax.jit(vi.run)(random.key(0), y)
    assert jnp.isnan(result.samples["a"]).all()
    draws = Predictive(vi.guide, params=result.params, num_samples=5)(random.key(1))
    assert jnp.isnan(draws["a"]).all()


def with_forecast(x, y=None, x_new=None):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    numpyro.sample("obs", dist.Normal(a + 2.0 * x, 0.5), obs=y)
    if x_new is not None:
        numpyro.sample("y_new", dist.Normal(a + 2.0 * x_new, 0.5))


def test_site_that_the_model_samples_for_predictions_only_is_drawn_from_the_model(data):
    vi = meanfield_vi(with_forecast, optimizer=optax.adam(1e-2), num_steps=500)
    result = vi.run(random.key(0), *data)
    predictive = Predictive(with_forecast, guide=vi.guide, params=result.params, num_samples=200)
    forecast = predictive(random.key(1), *data, x_new=X_NEW)["y_new"]
    assert forecast.shape == (200, 7)
    np.testing.assert_allclose(forecast.mean(0), 1.0 + 2.0 * X_NEW, atol=0.3)


def test_run_raises_when_draw_returns_other_shapes_than_the_sites(data):
    def draw(rng_key, state, num_draws):
        return {"a": jnp.zeros(num_draws)}

    vi = VI(regression, lambda rng_key, logdensity_fn, position: (position, None), draw)
    with pytest.raises(ValueError, match="draw must return every site"):
        vi.run(random.key(0), *data)


def laplace_fit(rng_key, logdensity_fn, position):
    flat, unravel = ravel_pytree(position)
    optimizer = optax.adam(0.05)

    def negative(z):
        return -logdensity_fn(unravel(z))

    def descend(carry, _):
        z, opt_state = carry
        updates, opt_state = optimizer.update(jax.grad(negative)(z), opt_state)
        return (z + updates, opt_state), None

    def newton(z, _):
        return z - jnp.linalg.solve(jax.hessian(negative)(z), jax.grad(negative)(z)), None

    (near, _), _ = jax.lax.scan(descend, (flat, optimizer.init(flat)), None, 3_000)
    mode, _ = jax.lax.scan(newton, near, None, 5)
    covariance = jnp.linalg.inv(jax.hessian(negative)(mode))
    return {"mode": unravel(mode), "covariance": covariance}, jnp.linalg.norm(
        jax.grad(negative)(mode)
    )


def laplace_draw(rng_key, state, num_draws):
    flat, unravel = ravel_pytree(state["mode"])
    return jax.vmap(unravel)(
        random.multivariate_normal(rng_key, flat, state["covariance"], (num_draws,))
    )


def exact_moments(state):
    sd = np.sqrt(np.diag(np.asarray(state["covariance"], float)))
    mode = {site: float(value) for site, value in state["mode"].items()}
    exact = {"a": (mode["a"], sd[0])}
    for index, site in ((1, "b"), (2, "sigma")):
        mean = np.exp(mode[site] + sd[index] ** 2 / 2)
        exact[site] = (mean, mean * np.sqrt(np.expm1(sd[index] ** 2)))
    return exact


def assert_matches(samples, exact):
    for site, (mean, sd) in exact.items():
        assert abs(float(samples[site].mean()) - mean) < 0.1 * sd, site
        assert abs(float(samples[site].std()) / sd - 1) < 0.08, site


def test_public_constructor_runs_an_approximation_written_by_the_user(data):
    x, y = data
    vi = VI(regression, laplace_fit, laplace_draw, num_draws=4_000)
    result = jax.jit(vi.run)(random.key(0), x, y)
    exact = exact_moments(result.state)
    assert float(result.info) < 1e-2
    assert result.samples["a"].shape == (4_000,)
    assert_matches(result.samples, exact)
    np.testing.assert_allclose(
        result.samples["mu"],
        result.samples["a"][:, None] + result.samples["b"][:, None] * x,
        rtol=1e-5,
        atol=1e-5,
    )
    assert set(result.params) == {"['covariance']"} | {f"['mode']['{s}']" for s in REFERENCE}
    posterior = Predictive(vi.guide, params=result.params, num_samples=4_000)(random.key(1), x, y)
    assert_matches(posterior, exact)
    results = jax.vmap(lambda key: vi.run(key, x, y))(random.split(random.key(2), 2))
    assert results.samples["a"].shape == (2, 4_000)
    for index in range(2):
        assert_matches(jax.tree.map(lambda leaf, i=index: leaf[i], results.samples), exact)
    assert not np.array_equal(results.samples["a"][0], results.samples["a"][1])


def test_num_starts_gives_fit_that_many_distinct_starts(data):
    def fit(rng_key, logdensity_fn, position):
        return position, jax.vmap(logdensity_fn)(position)

    def draw(rng_key, state, num_draws):
        return jax.tree.map(lambda leaf: leaf[random.choice(rng_key, 5, (num_draws,))], state)

    vi = VI(regression, fit, draw, num_draws=50, num_starts=5)
    result = vi.run(random.key(0), *data)
    assert result.state["a"].shape == (5,)
    assert result.info.shape == (5,)
    assert len(np.unique(np.asarray(result.state["a"]))) == 5
    assert np.all(np.abs(np.asarray(result.state["a"])) <= 2.0)
    assert set(np.asarray(result.samples["a"]).tolist()) <= set(
        np.asarray(result.state["a"]).tolist()
    )
    np.testing.assert_allclose(result.samples["sigma"].min(), jnp.exp(result.state["sigma"]).min())


ADAM = optax.adam(1e-2)
WRONG_CALLS = {
    "misspelled BlackJAX keyword": (
        meanfield_vi,
        (),
        {"optimizer": ADAM, "num_steps": 10, "stl_estimater": False},
    ),
    "NumPyro name of the optimizer": (fullrank_vi, (), {"optim": ADAM, "num_steps": 10}),
    "NumPyro name of the guide": (
        meanfield_vi,
        (),
        {"optimizer": ADAM, "num_steps": 10, "guide": None},
    ),
    "missing optimizer": (meanfield_vi, (), {"num_steps": 10}),
    "missing num_steps": (fullrank_vi, (), {"optimizer": ADAM}),
    "positional optimizer": (meanfield_vi, (ADAM,), {"num_steps": 10}),
    "misspelled pathfinder option": (pathfinder, (), {"maxitr": 10}),
    "option that the L-BFGS of BlackJAX does not take": (pathfinder, (), {"history_size": 5}),
    "missing num_paths": (multipathfinder, (), {}),
    "misspelled multipathfinder option": (multipathfinder, (), {"num_paths": 4, "max_iter": 5}),
    "misspelled svgd keyword": (
        svgd,
        (),
        {"optimizer": ADAM, "num_steps": 10, "kernel_params": {"length_scale": 1.0}},
    ),
    "missing svgd optimizer": (svgd, (), {"num_steps": 10}),
    "misspelled keyword of the class": (VI, (laplace_fit, laplace_draw), {"num_draw": 10}),
}


@pytest.mark.parametrize(("entry", "args", "kwargs"), WRONG_CALLS.values(), ids=WRONG_CALLS.keys())
def test_wrong_call_raises_when_the_entry_is_built(entry, args, kwargs):
    with pytest.raises(TypeError):
        entry(regression, *args, **kwargs)
