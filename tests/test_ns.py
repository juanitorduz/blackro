"""Tests of `blackro.ns`: the two entries against a known posterior and a known evidence."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from blackjax.mcmc.slice import random_order
from blackjax.ns import utils
from blackjax.ns.base import NSInfo
from blackjax.ns.nss import live_widths
from conftest import assert_matches_reference, normal_with_batch, regression
from jax import random
from jax.scipy.special import logsumexp

from blackro.ns import NS, NSResult, _log_weights, nss, nsswig
from blackro.util import inference_adapter

ENTRIES = (nss, nsswig)
NUM_KEYS = 8
MEAN_ERROR = 0.1
LARGEST_ERROR = 0.3
REPORTED_SD = (0.035, 0.09)


def exact_log_evidence(rows):
    """Log evidence of `normal_with_batch`: `mu` in closed form, `tau` by quadrature."""
    rows, n = np.asarray(rows, np.float64), len(rows)
    log_tau = np.linspace(-12.0, 6.0, 20_001)
    variance = np.exp(2 * log_tau)
    spread = variance + 4.0 * n
    logdet = (n - 1) * np.log(variance) + np.log(spread)
    quadratic = (rows @ rows) / variance - 4.0 * rows.sum() ** 2 / (variance * spread)
    integrand = -0.5 * (n * np.log(2 * np.pi) + logdet + quadratic) - np.exp(log_tau) + log_tau
    peak = integrand.max()
    return float(peak + np.log(np.trapezoid(np.exp(integrand - peak), log_tau)))


def counts(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
    numpyro.deterministic("rounded", jnp.round(mu).astype("int32"))
    numpyro.deterministic("positive", mu > 0)
    numpyro.sample("obs", dist.Normal(mu, 1.0), obs=y)


def without_unused_rows(result):
    keep = ~jnp.isnan(result.info.particles.loglikelihood)
    return keep, NSInfo(jax.tree.map(lambda leaf: leaf[keep], result.info.particles), None)


@pytest.fixture(scope="module")
def padded(few_rows):
    return jax.jit(nss(normal_with_batch, max_iterations=400).run)(random.key(0), few_rows)


@pytest.mark.parametrize("entry", ENTRIES)
def test_entry_recovers_the_regression_posterior(entry, data):
    result = jax.jit(entry(regression).run)(random.key(0), *data)
    assert bool(result.converged)
    assert result.samples["a"].shape == (4_000,)
    assert result.samples["mu"].shape == (4_000, 100)
    assert_matches_reference(result.samples)


@pytest.mark.parametrize("entry", ENTRIES)
def test_entry_recovers_the_log_evidence(entry, few_rows):
    exact = exact_log_evidence(few_rows)
    assert exact == pytest.approx(-29.5415, abs=1e-4)
    run = jax.jit(entry(normal_with_batch).run)
    results = [run(random.key(seed), obs=few_rows) for seed in range(NUM_KEYS)]
    errors = np.array([float(result.log_evidence) for result in results]) - exact
    reported = np.array([float(result.log_evidence_sd) for result in results])
    assert all(bool(result.converged) for result in results)
    assert abs(errors.mean()) < MEAN_ERROR
    assert np.abs(errors).max() < LARGEST_ERROR
    assert REPORTED_SD[0] < reported.min()
    assert reported.max() < REPORTED_SD[1]


@pytest.mark.parametrize("entry", ENTRIES)
def test_run_that_max_iterations_stopped_is_not_converged_and_has_nan_draws(entry, data):
    result = jax.jit(entry(regression, max_iterations=20).run)(random.key(0), *data)
    assert not bool(result.converged)
    assert int(result.num_iterations) == 20
    assert all(bool(jnp.isnan(site).all()) for site in result.samples.values())
    assert result.samples["mu"].shape == (4_000, 100)
    assert bool(jnp.isfinite(result.log_evidence))
    assert bool(jnp.isfinite(result.log_evidence_sd))
    assert 0 < float(result.ess) < 1_000


def test_run_that_meets_the_stopping_test_in_its_last_iteration_is_converged(data):
    tolerance = float(jnp.finfo("float32").max)
    ns = nss(regression, tolerance=tolerance, max_iterations=1, num_draws=100)
    result = jax.jit(ns.run)(random.key(0), *data)
    assert int(result.num_iterations) == 1
    assert bool(result.converged)
    assert all(bool(jnp.isfinite(site).all()) for site in result.samples.values())


def test_site_that_is_not_floating_point_keeps_its_type_in_both_outcomes():
    y = jnp.array([1.0, 2.0, 1.5], "float32")
    settings = {"num_live": 200, "num_draws": 50}
    done = jax.jit(nss(counts, **settings).run)(random.key(0), y)
    stopped = jax.jit(nss(counts, max_iterations=3, **settings).run)(random.key(0), y)
    assert bool(done.converged)
    assert not bool(stopped.converged)
    for result in (done, stopped):
        assert result.samples["rounded"].dtype == jnp.int32
        assert result.samples["positive"].dtype == jnp.bool_
    assert bool(jnp.all(done.samples["rounded"] == jnp.round(done.samples["mu"])))
    assert bool(jnp.all(stopped.samples["rounded"] == jnp.iinfo(jnp.int32).min))
    assert not bool(stopped.samples["positive"].any())
    assert bool(jnp.isnan(stopped.samples["mu"]).all())


def test_result_of_a_plain_call_holds_arrays_only(few_rows):
    ns = nss(normal_with_batch, num_live=200, max_iterations=300, num_draws=100)
    result = ns.run(random.key(0), few_rows)
    assert isinstance(ns, NS)
    assert isinstance(result, NSResult)
    assert all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(result))
    assert {"mu", "tau", "tau_squared"} == set(result.samples)
    assert bool(result.converged)


def test_run_batches_over_keys(few_rows):
    ns = nss(normal_with_batch, num_live=500, max_iterations=400, num_draws=200)
    batch = jax.jit(jax.vmap(lambda rng_key: ns.run(rng_key, few_rows)))
    result = batch(random.split(random.key(0), 4))
    assert result.samples["mu"].shape == (4, 200)
    assert result.info.log_weights.shape == (4, 400 * 25 + 500)
    assert bool(result.converged.all())
    assert len(set(result.log_evidence.tolist())) == 4
    assert np.allclose(result.log_evidence, exact_log_evidence(few_rows), atol=0.5)
    assert np.allclose(result.samples["mu"].mean(axis=1), 1.247, atol=0.1)


def test_compiled_run_takes_the_data_as_an_argument(few_rows):
    run = jax.jit(nss(normal_with_batch, max_iterations=400).run)
    other_rows = 2.0 * few_rows
    first, second = run(random.key(0), few_rows), run(random.key(0), other_rows)
    assert float(first.log_evidence) == pytest.approx(exact_log_evidence(few_rows), abs=0.3)
    assert float(second.log_evidence) == pytest.approx(exact_log_evidence(other_rows), abs=0.3)
    assert float(first.log_evidence) - float(second.log_evidence) > 5.0


def test_draws_convert_to_arviz_with_the_log_likelihood(data):
    az = pytest.importorskip("arviz")
    x, y = data
    samples = jax.jit(nss(regression, num_draws=500).run)(random.key(0), x, y).samples
    adapter = inference_adapter(regression, samples, model_args=(x, y))
    idata = az.from_numpyro(adapter, log_likelihood=True)
    expected = dist.Normal(samples["mu"], samples["sigma"][:, None]).log_prob(y)
    assert dict(idata["posterior"].sizes) == {"sample": 500, "mu_dim_0": len(x)}
    assert np.allclose(idata["posterior"]["a"].values, samples["a"])
    assert idata["log_likelihood"]["obs"].shape == (500, len(x))
    assert np.allclose(idata["log_likelihood"]["obs"].values, expected, atol=1e-4)


def test_info_holds_the_points_of_the_run_and_marks_the_unused_rows(padded):
    keep, run = without_unused_rows(padded)
    dead = int(padded.num_iterations) * 50
    assert padded.info.log_weights.shape == (400 * 50 + 1_000,)
    assert 0 < dead < 400 * 50
    assert bool(keep[:dead].all())
    assert not bool(keep[dead:-1_000].any())
    assert bool(keep[-1_000:].all())
    assert bool(jnp.isneginf(padded.info.log_weights[~keep]).all())
    assert bool(jnp.isfinite(padded.info.log_weights[keep]).all())
    assert bool(jnp.all(jnp.diff(run.particles.loglikelihood[:dead]) >= 0))
    assert np.allclose(run.particles.loglikelihood[-1_000:], padded.state.particles.loglikelihood)


def test_weights_equal_those_of_blackjax_on_the_run_without_unused_rows(padded, monkeypatch):
    keep, run = without_unused_rows(padded)
    volumes = random.uniform(random.key(1), (len(keep), 100))
    monkeypatch.setattr(jax.random, "uniform", lambda rng_key, shape: volumes[: shape[0]])
    expected = utils.log_weights(random.key(2), run)
    weights = _log_weights(random.key(2), padded.info.particles, keep)
    assert weights.shape == (len(keep), 100)
    assert expected.shape == (int(keep.sum()), 100)
    assert np.allclose(weights[keep], expected, rtol=1e-5, atol=1e-5)
    assert bool(jnp.isneginf(weights[~keep]).all())


def test_evidence_and_ess_match_blackjax_utilities_on_the_run_without_unused_rows(padded):
    _, run = without_unused_rows(padded)
    log_evidence = logsumexp(utils.log_weights(random.key(1), run), axis=0)
    integrator = padded.state.integrator
    assert float(padded.ess) == pytest.approx(float(utils.ess(random.key(1), run)), rel=0.02)
    assert float(padded.log_evidence) == pytest.approx(float(log_evidence.mean()), abs=0.03)
    assert float(padded.log_evidence_sd) == pytest.approx(float(log_evidence.std()), rel=0.25)
    assert float(padded.log_evidence) == pytest.approx(
        float(jnp.logaddexp(integrator.logZ, integrator.logZ_live)), abs=0.1
    )


def test_blackjax_arguments_reach_blackjax_and_max_steps_does_not_cap_the_run(few_rows):
    keys = []

    def widths(rng_key, state, info, params=None):
        keys.append(rng_key)
        return live_widths(rng_key, state, info, params)

    ns = nsswig(
        normal_with_batch,
        num_live=200,
        num_delete=4,
        max_iterations=1_000,
        inner_kernel_params=widths,
        max_steps=2,
    )
    result = jax.jit(ns.run)(random.key(0), few_rows)
    assert len(keys) >= 2
    assert all(key is not None for key in keys)
    assert result.info.log_weights.shape == (1_000 * 4 + 200,)
    assert int(result.num_iterations) > 2
    assert bool(result.converged)


@pytest.mark.parametrize("entry", ENTRIES)
def test_max_steps_reaches_the_slice_sampler_of_blackjax(entry, few_rows):
    def draws(**parameters):
        ns = entry(normal_with_batch, num_live=100, max_iterations=20, **parameters)
        return ns.run(random.key(0), few_rows).state.particles.position["mu"]

    assert not jnp.array_equal(draws(max_steps=1), draws())


def test_run_that_a_loose_tolerance_stops_gets_the_rest_from_the_live_points(few_rows, data):
    exact = exact_log_evidence(few_rows)
    loose = jax.jit(nss(normal_with_batch, tolerance=3.0).run)(random.key(0), few_rows)
    default = jax.jit(nss(normal_with_batch).run)(random.key(0), few_rows)
    assert int(loose.num_iterations) < int(default.num_iterations) - 20
    assert bool(loose.converged)
    assert abs(float(loose.log_evidence) - exact) < LARGEST_ERROR
    regression_fit = jax.jit(nss(regression, tolerance=3.0).run)(random.key(0), *data)
    assert_matches_reference(regression_fit.samples)


def with_param(obs):
    scale = numpyro.param("scale", lambda key: 1.0 + random.uniform(key))
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    numpyro.deterministic("scaled", scale * mu)
    numpyro.sample("obs", dist.Normal(mu, scale), obs=obs)


def test_param_site_that_starts_from_a_function_has_one_value_in_the_run(few_rows):
    result = nss(with_param, num_live=200).run(random.key(0), few_rows)
    ratio = result.samples["scaled"] / result.samples["mu"]
    assert bool(result.converged)
    assert 1.0 < float(ratio[0]) < 2.0
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-5)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("sizes", "error"),
    [
        ({"num_live": 200.0}, TypeError),
        ({"num_live": 0}, ValueError),
        ({"max_iterations": 0}, ValueError),
        ({"num_draws": 0}, ValueError),
        ({"num_delete": 10.0}, TypeError),
    ],
)
def test_size_that_would_fail_in_the_run_raises_when_the_entry_is_built(entry, sizes, error):
    with pytest.raises(error):
        entry(regression, **sizes)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("keyword", ["num_inner_stps", "num_warmup", "logprior_fn"])
def test_keyword_that_blackjax_does_not_take_raises_when_the_entry_is_built(entry, keyword):
    with pytest.raises(TypeError, match=keyword):
        entry(regression, **{keyword: 5})


@pytest.mark.parametrize("entry", ENTRIES)
def test_arguments_after_the_model_are_keyword_only(entry):
    with pytest.raises(TypeError, match="positional"):
        entry(regression, 1_000)


def test_entry_takes_the_keywords_of_its_own_algorithm_only():
    assert isinstance(nsswig(regression, coordinate_order=random_order), NS)
    with pytest.raises(TypeError, match="coordinate_order"):
        nss(regression, coordinate_order=random_order)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("num_delete", [0, 100])
def test_num_delete_that_leaves_no_live_point_raises_when_the_entry_is_built(entry, num_delete):
    with pytest.raises(ValueError, match="num_delete"):
        entry(regression, num_live=100, num_delete=num_delete)
