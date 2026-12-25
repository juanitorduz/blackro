"""Tests of `blackro.vi`: the five entries and the public `VI` class."""

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import pytest
from conftest import REFERENCE, assert_matches_reference, regression
from jax import random
from jax.flatten_util import ravel_pytree
from numpyro.infer import Predictive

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
        return multipathfinder(model, num_paths=2, num_samples=100 if quick else None)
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
    assert spread < 0.25


def test_multipathfinder_sizes_its_pool_so_that_most_draws_are_distinct(data):
    """BlackJAX's 200 draws per path give 463 to 571 distinct draws of 1,000 with 4 paths."""
    result = multipathfinder(regression, num_paths=4).run(random.key(0), *data)
    assert result.state.logp.shape == (4, 2_500)
    assert len(np.unique(np.asarray(result.samples["a"]))) > 700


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
    assert kernel_parameters == {"width": 0.5}


def test_svgd_default_kernel_parameters_are_new_for_every_run(data):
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
    floor = multipathfinder(regression, num_paths=4, num_draws=10).run(key, *data)
    assert floor.state.logp.shape == (4, 200)


def test_stl_estimator_is_passed_to_the_constructor(data):
    def last_objective(**parameters):
        vi = fullrank_vi(regression, optimizer=optax.adam(1e-2), num_steps=3, **parameters)
        return float(vi.run(random.key(0), *data).info.elbo[-1])

    assert last_objective(stl_estimator=False) != last_objective(stl_estimator=True)
    assert last_objective(num_samples=5) != last_objective(num_samples=100)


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
