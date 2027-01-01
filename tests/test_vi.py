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
import inspect
import sys
from functools import cache, partial

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import pytest
from conftest import REFERENCE, assert_matches, moments, regression
from jax import random
from numpyro.infer import Predictive, init_to_value
from numpyro.infer.util import initialize_model

from blackro.vi import VI, fullrank_vi, meanfield_vi, multipathfinder, pathfinder, svgd

ADAM = optax.adam(1e-2)
X_NEW = jnp.linspace(-1.0, 1.0, 7)
SVGD_STEPS = 300
ENTRIES = {
    "meanfield_vi": meanfield_vi(regression, optimizer=ADAM, num_steps=2_000, num_samples=20),
    "fullrank_vi": fullrank_vi(regression, optimizer=ADAM, num_steps=20_000),
    "pathfinder": pathfinder(regression),
    "multipathfinder": multipathfinder(regression, num_paths=2, num_samples=5_000),
    "svgd": svgd(
        regression,
        optimizer=optax.adam(optax.cosine_decay_schedule(0.1, SVGD_STEPS), b2=0.9),
        num_steps=SVGD_STEPS,
    ),
}


def quick(model, num_steps=500):
    return meanfield_vi(model, optimizer=ADAM, num_steps=num_steps)


@pytest.fixture(scope="module")
def fitted(data):
    @cache
    def fit(name):
        x, y = data
        return ENTRIES[name], jax.jit(ENTRIES[name].run)(random.key(0), x, y=y)

    return fit


# One path of Pathfinder depends on its start, so it has its own test.
@pytest.mark.parametrize("name", ["meanfield_vi", "fullrank_vi", "multipathfinder", "svgd"])
def test_entry_recovers_the_posterior(name, fitted):
    assert_matches(fitted(name)[1].samples)


def test_pathfinder_recovers_the_posterior_for_the_median_key(data):
    """Over 10 sets of 10 keys the largest median was 0.28 for the bias and 0.13 for the spread."""
    keys = random.split(random.key(0), 10)
    samples = jax.vmap(lambda key: ENTRIES["pathfinder"].run(key, *data).samples)(keys)
    bias = [jnp.abs(samples[k].mean(1) - mean) / sd for k, (mean, sd) in REFERENCE.items()]
    spread = [jnp.abs(samples[k].std(1) / sd - 1) for k, (_, sd) in REFERENCE.items()]
    assert jnp.median(jnp.max(jnp.stack(bias), axis=0)) < 0.5
    assert jnp.median(jnp.max(jnp.stack(spread), axis=0)) < 0.17


def start_and_keys(key, data, num_starts=None):
    key_init, key_fit, key_draw = random.split(key, 3)
    if num_starts is not None:
        key_init = random.split(key_init, num_starts)
    info = initialize_model(key_init, regression, model_args=data)
    return info.param_info.z, lambda z: -info.potential_fn(z), key_fit, key_draw


@pytest.mark.parametrize("entry", [meanfield_vi, fullrank_vi])
def test_gaussian_entry_equals_blackjax_called_by_hand(entry, data):
    key, options = random.key(42), {"num_samples": 7, "stl_estimator": False}
    vi = entry(regression, optimizer=ADAM, num_steps=25, num_draws=13, **options)
    result = vi.run(key, *data)
    position, logdensity_fn, key_fit, key_draw = start_and_keys(key, data)
    algorithm = getattr(blackjax, entry.__name__)(logdensity_fn, ADAM, **options)
    state = algorithm.init(position)
    for step_key in random.split(key_fit, 25):
        state, info = algorithm.step(step_key, state)
    draws = algorithm.sample(key_draw, state, 13)
    np.testing.assert_allclose(result.info.elbo[-1], info.elbo, rtol=2e-4, atol=2e-3)
    np.testing.assert_allclose(result.samples["a"], draws["a"], rtol=2e-4, atol=2e-4)


def test_pathfinder_entries_equal_blackjax_called_by_hand(data):
    key, options = random.key(42), {"maxiter": 7, "maxcor": 4}
    result = pathfinder(regression, num_samples=17, num_draws=13, **options).run(key, *data)
    position, logdensity_fn, key_fit, key_draw = start_and_keys(key, data)
    algorithm = blackjax.pathfinder(logdensity_fn)
    state, _ = algorithm.init(key_fit, position, 17, **options)
    draws, _ = algorithm.sample(key_draw, state, 13)
    np.testing.assert_allclose(result.samples["a"], draws["a"], rtol=5e-3, atol=5e-3)
    vi = multipathfinder(regression, num_paths=3, num_samples=17, num_draws=13, **options)
    result = vi.run(key, *data)
    positions, logdensity_fn, key_fit, key_draw = start_and_keys(key, data, num_starts=3)
    algorithm = blackjax.multipathfinder(logdensity_fn)
    state, _ = algorithm.init(key_fit, positions, 17, **options)
    draws = algorithm.sample(key_draw, state, 13)
    np.testing.assert_allclose(result.samples["a"], draws["a"], rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize(
    ("entry", "module"),
    [
        (pathfinder, "blackjax.vi.pathfinder"),
        (partial(multipathfinder, num_paths=2), "blackjax.vi.multipathfinder"),
    ],
)
def test_every_option_of_pathfinder_reaches_blackjax(entry, module, monkeypatch, data):
    seen = {}

    def spy(rng_key, logdensity_fn, position, num_samples, **options):
        seen.update(options, num_samples=num_samples)
        raise InterruptedError

    monkeypatch.setattr(sys.modules[module], "approximate", spy)
    options = dict(num_samples=17, maxiter=7, maxcor=4, maxls=2, gtol=1e-3, ftol=1e-2)
    with pytest.raises(InterruptedError):
        entry(regression, **options).run(random.key(0), *data)
    assert seen == options


def test_init_strategy_sets_the_start(data):
    values = {"a": 0.5, "b": 1.0, "sigma": 1.0}
    vi = VI(
        regression,
        fit=lambda rng_key, logdensity_fn, position: (position, None),
        draw=lambda rng_key, state, num_draws: jax.tree.map(lambda v: jnp.asarray(v)[None], state),
        num_draws=1,
        init_strategy=init_to_value(values=values),
    )
    samples = vi.run(random.key(0), *data).samples
    assert {name: float(samples[name][0]) for name in values} == pytest.approx(values)


def test_defaults_are_those_of_blackjax():
    upstream = inspect.signature(blackjax.vi.pathfinder.approximate).parameters
    for entry in (pathfinder, multipathfinder):
        own = inspect.signature(entry).parameters
        for name in ("num_samples", "maxiter", "maxcor", "maxls", "gtol", "ftol"):
            assert own[name].default == upstream[name].default
    for entry in (meanfield_vi, fullrank_vi):
        module = getattr(blackjax.vi, entry.__name__)
        upstream = inspect.signature(module.as_top_level_api).parameters["num_samples"]
        assert inspect.signature(entry).parameters["num_samples"].default == upstream.default


def test_svgd_kernel_parameters_reach_the_first_state(data):
    vi = svgd(
        regression,
        optimizer=ADAM,
        num_steps=5,
        num_particles=10,
        kernel_parameters={"length_scale": 0.5},
        update_kernel_parameters=lambda state: state,
    )
    result = vi.run(random.key(0), *data)
    assert float(result.state.kernel_parameters["length_scale"]) == 0.5


def test_svgd_reports_the_mean_log_density_of_the_particles(fitted, data):
    result = fitted("svgd")[1]
    _, logdensity_fn, _, _ = start_and_keys(random.key(0), data)
    expected = jax.vmap(logdensity_fn)(result.state.particles).mean()
    assert result.info.shape == (SVGD_STEPS,)
    assert float(result.info[-1]) == pytest.approx(float(expected), rel=1e-5)


# The guide


@pytest.mark.parametrize("name", ["meanfield_vi", "fullrank_vi", "pathfinder", "multipathfinder"])
def test_guide_draws_the_fitted_approximation(name, fitted, data):
    vi, result = fitted(name)
    posterior = Predictive(vi.guide, params=result.params, num_samples=2_000)(random.key(7), *data)
    assert set(posterior) == {"a", "b", "sigma", "mu"}
    assert_matches(posterior, moments(result.samples))


def test_guide_predicts_at_new_inputs(fitted):
    vi, result = fitted("meanfield_vi")
    predictive = Predictive(regression, guide=vi.guide, params=result.params, num_samples=2_000)
    predictions = predictive(random.key(8), X_NEW)["obs"]
    line = result.samples["a"][:, None] + result.samples["b"][:, None] * X_NEW
    sd = jnp.sqrt((result.samples["sigma"] ** 2).mean() + line.var(axis=0))
    np.testing.assert_allclose(predictions.mean(axis=0), line.mean(axis=0), atol=0.06)
    np.testing.assert_allclose(predictions.std(axis=0), sd, rtol=0.1)


def test_guide_converts_with_from_numpyro_svi(fitted, data):
    az = pytest.importorskip("arviz")
    vi, result = fitted("meanfield_vi")
    idata = az.from_numpyro_svi(
        vi, svi_result=result, model_args=data, num_samples=2_000, log_likelihood=True
    )
    posterior = {site: idata["posterior"][site].to_numpy() for site in REFERENCE}
    assert_matches(posterior, moments({site: result.samples[site] for site in REFERENCE}))
    assert idata["log_likelihood"]["obs"].shape == (2_000, 100)


def test_guide_works_after_a_compiled_run_with_data_of_another_size(data):
    def local(x, y=None):
        a = numpyro.sample("a", dist.Normal(0.0, 2.0))
        with numpyro.plate("data", len(x)):
            z = numpyro.sample("z", dist.Normal(0.0, 0.3))
            numpyro.sample("obs", dist.Normal(a + z + 2.0 * x, 0.5), obs=y)

    x, y = data
    vi = quick(local)
    run = jax.jit(vi.run)
    first = run(random.key(0), x, y)
    run(random.key(0), x[:50], y[:50])
    posterior = Predictive(vi.guide, params=first.params, num_samples=1_000)(random.key(1), x, y)
    assert posterior["z"].shape == (1_000, 100)
    assert_matches(posterior, moments({"a": first.samples["a"]}))


def test_guide_takes_one_fit_of_a_batch_and_rejects_the_batch(data):
    x, y = data
    vi = ENTRIES["meanfield_vi"]
    results = jax.vmap(lambda key: vi.run(key, x, y))(random.split(random.key(1), 3))
    one = jax.tree.map(lambda leaf: leaf[2], results.params)
    assert_matches(Predictive(vi.guide, params=one, num_samples=2_000)(random.key(2), x, y))
    # Three fits broadcast against three rows, so nothing else would fail here.
    batch = Predictive(regression, guide=vi.guide, params=results.params, num_samples=10)
    with pytest.raises(ValueError, match="params of one run"):
        batch(random.key(2), x[:3])


def test_guide_rejects_params_of_another_approximation(fitted, data):
    vi, _ = fitted("meanfield_vi")
    _, other = fitted("pathfinder")
    with pytest.raises(ValueError, match="params has no"):
        Predictive(vi.guide, params=other.params, num_samples=10)(random.key(2), *data)


@pytest.mark.parametrize(
    ("vi", "message"), [(quick(regression), "call run first"), (ENTRIES["svgd"], "has no guide")]
)
def test_guide_raises_when_there_is_none(vi, message):
    with pytest.raises(RuntimeError, match=message):
        vi.guide  # noqa: B018


def test_guide_predicts_a_discrete_likelihood(data):
    def counts(x, y=None):
        a = numpyro.sample("a", dist.Normal(0.0, 2.0))
        with numpyro.plate("n", len(x)):
            numpyro.sample("obs", dist.Poisson(jnp.exp(a + 0.1 * x)), obs=y)

    x = data[0]
    y = random.poisson(random.key(3), jnp.exp(1.0 + 0.1 * x))
    vi = quick(counts)
    result = vi.run(random.key(0), x, y)
    predictive = Predictive(counts, guide=vi.guide, params=result.params, num_samples=50)
    predictions = predictive(random.key(1), X_NEW)["obs"]
    assert jnp.issubdtype(predictions.dtype, jnp.integer)
    assert abs(float(predictions.mean()) - float(y.mean())) < 0.5


def test_param_site_keeps_the_value_of_the_fit_in_the_draws_and_in_the_guide(data):
    def with_param(x, y=None):
        w = numpyro.param("w", lambda key: random.normal(key))
        a = numpyro.sample("a", dist.Normal(w, 2.0))
        numpyro.deterministic("shifted", a + w)
        numpyro.sample("obs", dist.Normal(a + 2.0 * x, 0.5), obs=y)

    vi = quick(with_param)
    result = jax.jit(vi.run)(random.key(0), *data)
    w = result.params["w"]
    np.testing.assert_allclose(result.samples["shifted"], result.samples["a"] + w, rtol=1e-6)
    draws = Predictive(vi.guide, params=result.params, num_samples=20)(random.key(1), X_NEW)
    np.testing.assert_allclose(draws["shifted"], draws["a"] + w, rtol=1e-6)


def test_guide_draws_a_site_for_predictions_only_from_the_model(data):
    def with_forecast(x, y=None, x_new=None):
        a = numpyro.sample("a", dist.Normal(0.0, 2.0))
        numpyro.sample("obs", dist.Normal(a + 2.0 * x, 0.5), obs=y)
        if x_new is not None:
            numpyro.sample("y_new", dist.Normal(a + 2.0 * x_new, 0.5))

    vi = quick(with_forecast)
    result = vi.run(random.key(0), *data)
    predictive = Predictive(with_forecast, guide=vi.guide, params=result.params, num_samples=200)
    forecast = predictive(random.key(1), *data, x_new=X_NEW)["y_new"]
    np.testing.assert_allclose(forecast.mean(0), 1.0 + 2.0 * X_NEW, atol=0.3)


# Failures


@pytest.mark.filterwarnings("ignore:.*Out-of-support values")
def test_model_without_a_valid_start_raises_and_gives_nan_draws_when_compiled():
    def outside_support(y=None):
        a = numpyro.sample("a", dist.Normal(0.0, 1.0))
        numpyro.sample("obs", dist.Beta(jnp.exp(a), 2.0), obs=y)

    vi, y = quick(outside_support, num_steps=5), jnp.array([0.2, 0.5, 1.5])
    with pytest.raises(RuntimeError, match="Cannot find valid initial parameters"):
        vi.run(random.key(0), y)
    result = jax.jit(vi.run)(random.key(0), y)
    assert jnp.isnan(result.samples["a"]).all()
    draws = Predictive(vi.guide, params=result.params, num_samples=5)(random.key(1))
    assert jnp.isnan(draws["a"]).all()


def test_run_raises_when_draw_returns_other_shapes_than_the_sites(data):
    def draw(rng_key, state, num_draws):
        return {"a": jnp.zeros(num_draws)}

    vi = VI(regression, lambda rng_key, logdensity_fn, position: (position, None), draw)
    with pytest.raises(ValueError, match="draw must return every site"):
        vi.run(random.key(0), *data)


@pytest.mark.parametrize("entry", [meanfield_vi, svgd])
def test_keyword_that_blackjax_does_not_take_raises_when_the_entry_is_built(entry):
    with pytest.raises(TypeError, match=rf"{entry.__name__}\(\) got .*misspelled"):
        entry(regression, optimizer=ADAM, num_steps=10, misspelled=1)
