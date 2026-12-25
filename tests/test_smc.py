"""Tests of `blackro.smc`: the six entries against a known posterior and a known evidence."""

from typing import Any

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from blackjax.smc import resampling
from blackjax.smc.pretuning import build_pretune
from blackjax.smc.tempered import TemperedSMCState
from conftest import REFERENCE, assert_matches_reference, normal_with_batch, regression
from jax import random
from jax.core import Tracer
from jax.flatten_util import ravel_pytree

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
from blackro.util import inference_adapter

NUM_PARTICLES = 1_000
NUM_KEYS = 4
EVIDENCE_TOLERANCE = 0.08
SCHEDULE = jnp.geomspace(1e-3, 1.0, 25)
STEP, INIT = blackjax.hmc.build_kernel(), blackjax.hmc.init


def hmc_parameters(dimension):
    return {
        "step_size": jnp.array([0.1]),
        "inverse_mass_matrix": jnp.full((1, dimension), 0.1),
        "num_integration_steps": jnp.array([10]),
    }


def scaled_hmc(rng_key, state, info):
    rows = jax.vmap(lambda particle: ravel_pytree(particle)[0])(state.particles)
    return {
        "step_size": jnp.array([0.5]),
        "inverse_mass_matrix": rows.var(axis=0)[None],
        "num_integration_steps": jnp.array([3]),
    }


def tuned(model, dimension):
    return inner_kernel_tuning(
        model,
        smc_algorithm=blackjax.tempered_smc,
        schedule=SCHEDULE,
        num_particles=NUM_PARTICLES,
        mcmc_step_fn=STEP,
        mcmc_init_fn=INIT,
        mcmc_parameter_update_fn=scaled_hmc,
        initial_parameter_value={
            "step_size": jnp.array([0.5]),
            "inverse_mass_matrix": jnp.ones((1, dimension)),
            "num_integration_steps": jnp.array([3]),
        },
    )


def pretuned(model, dimension, **stopping):
    pretune_fn = build_pretune(
        INIT,
        STEP,
        alpha=1e-4,
        sigma_parameters={"step_size": 0.05},
        n_particles=NUM_PARTICLES,
        positive_parameters=["step_size"],
    )
    return pretuning(
        model,
        num_particles=NUM_PARTICLES,
        mcmc_step_fn=STEP,
        mcmc_init_fn=INIT,
        num_mcmc_steps=10,
        initial_parameter_value={
            "step_size": jnp.geomspace(0.01, 1.0, NUM_PARTICLES),
            "inverse_mass_matrix": 0.1 * jnp.eye(dimension)[None],
            "num_integration_steps": jnp.array([10]),
        },
        pretune_fn=pretune_fn,
        **stopping,
    )


ENTRIES = {
    "tempered_smc": lambda model, dimension: tempered_smc(
        model, schedule=SCHEDULE, num_particles=NUM_PARTICLES
    ),
    "adaptive_tempered_smc": lambda model, dimension: adaptive_tempered_smc(
        model, num_particles=NUM_PARTICLES
    ),
    "persistent_sampling_smc": lambda model, dimension: persistent_sampling_smc(
        model, schedule=SCHEDULE, num_particles=NUM_PARTICLES
    ),
    "adaptive_persistent_sampling_smc": lambda model, dimension: adaptive_persistent_sampling_smc(
        model, num_particles=NUM_PARTICLES, max_iterations=60
    ),
    "inner_kernel_tuning": tuned,
    "pretuning": lambda model, dimension: pretuned(
        model,
        dimension,
        smc_algorithm=blackjax.adaptive_tempered_smc,
        max_iterations=200,
        target_ess=0.5,
    ),
    "pretuning_of_a_fixed_schedule": lambda model, dimension: pretuned(
        model, dimension, smc_algorithm=blackjax.tempered_smc, schedule=SCHEDULE
    ),
}

VALID_CALLS: dict[str, tuple[Any, dict[str, Any]]] = {
    "tempered_smc": (tempered_smc, {"schedule": SCHEDULE, "num_particles": 10}),
    "adaptive_tempered_smc": (adaptive_tempered_smc, {"num_particles": 10}),
    "persistent_sampling_smc": (
        persistent_sampling_smc,
        {"schedule": SCHEDULE, "num_particles": 10},
    ),
    "adaptive_persistent_sampling_smc": (
        adaptive_persistent_sampling_smc,
        {"num_particles": 10, "max_iterations": 5},
    ),
    "inner_kernel_tuning": (
        inner_kernel_tuning,
        {
            "smc_algorithm": blackjax.adaptive_tempered_smc,
            "num_particles": 10,
            "max_iterations": 5,
            "target_ess": 0.5,
        },
    ),
    "pretuning": (
        pretuning,
        {
            "smc_algorithm": blackjax.adaptive_tempered_smc,
            "num_particles": 10,
            "max_iterations": 5,
            "target_ess": 0.5,
            "mcmc_step_fn": STEP,
            "mcmc_init_fn": INIT,
            "num_mcmc_steps": 5,
            "initial_parameter_value": hmc_parameters(3),
            "pretune_fn": lambda rng_key, state, logposterior: state.parameter_override,
        },
    ),
}
REQUIRED = {
    "tempered_smc": "schedule",
    "adaptive_tempered_smc": "num_particles",
    "persistent_sampling_smc": "schedule",
    "adaptive_persistent_sampling_smc": "max_iterations",
    "inner_kernel_tuning": "target_ess",
    "pretuning": "pretune_fn",
}


def discrete_sites(obs):
    mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
    tau = numpyro.sample("tau", dist.Exponential(1.0))
    numpyro.deterministic("bucket", jnp.floor(mu).astype(int))
    numpyro.deterministic("positive", mu > 0)
    with numpyro.plate("n", len(obs)):
        numpyro.sample("obs", dist.Normal(mu, tau), obs=obs)


@pytest.fixture(scope="module")
def exact_log_evidence(few_rows):
    """Log evidence of `normal_with_batch`: `mu` integrated in closed form, `tau` on a grid."""
    obs = np.asarray(few_rows, "float64")
    size, total, squares = len(obs), obs.sum(), (obs**2).sum()
    log_tau = np.linspace(-8.0, 5.0, 200_001)
    variance = np.exp(2 * log_tau)
    quadratic = (squares - 4.0 * total**2 / (variance + 4.0 * size)) / variance
    log_integrand = (
        -0.5 * size * np.log(2 * np.pi)
        - (size - 1) * log_tau
        - 0.5 * np.log(variance + 4.0 * size)
        - 0.5 * quadratic
        - np.exp(log_tau)
        + log_tau
    )
    peak = log_integrand.max()
    return peak + np.log(np.trapezoid(np.exp(log_integrand - peak), log_tau))


@pytest.fixture(scope="module")
def adaptive_fit(few_rows):
    smc = adaptive_tempered_smc(normal_with_batch, num_particles=NUM_PARTICLES)
    return jax.jit(smc.run)(random.key(0), few_rows)


def test_reference_evidence_is_the_value_of_the_quadrature(exact_log_evidence):
    assert exact_log_evidence == pytest.approx(-29.5415, abs=1e-4)


@pytest.mark.parametrize("name", ENTRIES)
def test_entry_recovers_the_regression_posterior_and_its_spread(name, data):
    x, y = data
    result = jax.jit(ENTRIES[name](regression, 3).run)(random.key(0), x, y=y)
    assert bool(result.converged)
    assert result.samples["mu"].shape == (NUM_PARTICLES, len(x))
    assert_matches_reference(result.samples)


@pytest.mark.parametrize("name", ENTRIES)
def test_entry_recovers_the_log_evidence_over_a_batch_of_keys(name, few_rows, exact_log_evidence):
    smc = ENTRIES[name](normal_with_batch, 2)
    keys = random.split(random.key(0), NUM_KEYS)
    result = jax.jit(jax.vmap(smc.run, in_axes=(0, None)))(keys, few_rows)
    assert result.converged.shape == (NUM_KEYS,)
    assert bool(result.converged.all())
    assert result.samples["mu"].shape == (NUM_KEYS, NUM_PARTICLES)
    assert len(set(np.asarray(result.log_evidence).tolist())) == NUM_KEYS
    assert abs(float(result.log_evidence.mean()) - exact_log_evidence) < EVIDENCE_TOLERANCE


def test_tempered_draws_carry_the_weights_of_the_last_iteration(data):
    schedule = jnp.append(jnp.geomspace(1e-3, 0.5, 24), 1.0)
    smc = tempered_smc(regression, schedule=schedule, num_particles=NUM_PARTICLES)
    result = jax.jit(smc.run)(random.key(0), *data)
    assert float(result.state.particles["a"].std()) / REFERENCE["a"][1] > 1.25
    assert float(result.state.weights.max()) > 2 / NUM_PARTICLES
    assert_matches_reference(result.samples)


def test_callers_resampling_fn_is_used_by_blackjax_and_for_the_final_draws(few_rows):
    traced = []

    def resample(rng_key, weights, num_samples):
        traced.append(isinstance(weights, Tracer))
        return resampling.multinomial(rng_key, weights, num_samples)

    smc = tempered_smc(
        normal_with_batch, schedule=SCHEDULE, num_particles=50, resampling_fn=resample
    )
    smc.run(random.key(0), few_rows)
    assert set(traced) == {True, False}


@pytest.mark.parametrize(
    "kernel",
    [{}, {"mcmc_step_fn": STEP, "mcmc_init_fn": INIT, "mcmc_parameters": None}],
    ids=["default_kernel", "callers_kernel"],
)
def test_num_mcmc_steps_reaches_blackjax(kernel, few_rows):
    """Without inner steps the draws are resampled particles: 64 distinct of 1,000, not 837."""
    if kernel:
        kernel = dict(kernel, mcmc_parameters=hmc_parameters(2))

    def distinct(**parameters):
        smc = adaptive_tempered_smc(normal_with_batch, num_particles=NUM_PARTICLES, **parameters)
        return len(np.unique(np.asarray(jax.jit(smc.run)(random.key(0), few_rows).samples["mu"])))

    assert distinct(num_mcmc_steps=0, **kernel) < 200
    assert distinct(**kernel) > 600


def with_param(obs):
    scale = numpyro.param("scale", lambda key: 1.0 + random.uniform(key))
    mu = numpyro.sample("mu", dist.Normal(0.0, 3.0))
    numpyro.deterministic("scaled", scale * mu)
    numpyro.sample("obs", dist.Normal(mu, scale), obs=obs)


@pytest.mark.parametrize("name", ["adaptive_tempered_smc", "adaptive_persistent_sampling_smc"])
def test_param_site_that_starts_from_a_function_has_one_value_in_the_run(name, few_rows):
    result = ENTRIES[name](with_param, 1).run(random.key(0), few_rows)
    ratio = result.samples["scaled"] / result.samples["mu"]
    assert bool(result.converged)
    assert 1.0 < float(ratio[0]) < 2.0
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-5)


def test_callers_inner_kernel_moves_the_particles(few_rows, exact_log_evidence):
    seen = []

    def step(rng_key, state, logdensity_fn, **parameters):
        seen.append(sorted(parameters))
        return STEP(rng_key, state, logdensity_fn, **parameters)

    parameters = hmc_parameters(2)
    smc = adaptive_tempered_smc(
        normal_with_batch,
        num_particles=NUM_PARTICLES,
        mcmc_step_fn=step,
        mcmc_init_fn=INIT,
        mcmc_parameters=parameters,
    )
    keys = random.split(random.key(0), NUM_KEYS)
    result = jax.jit(jax.vmap(smc.run, in_axes=(0, None)))(keys, few_rows)
    assert seen
    assert all(names == sorted(parameters) for names in seen)
    assert result.parameters["inverse_mass_matrix"].shape == (NUM_KEYS, 1, 2)
    assert jnp.array_equal(result.parameters["step_size"][0], parameters["step_size"])
    assert abs(float(result.log_evidence.mean()) - exact_log_evidence) < EVIDENCE_TOLERANCE


def test_inner_kernel_without_acceptance_rate_is_recorded_as_nan(few_rows):
    def stay(rng_key, state, logdensity_fn):
        return state, {"moved": jnp.zeros((), bool)}

    schedule = jnp.linspace(0.0, 1.0, 5)[1:]
    smc = tempered_smc(
        normal_with_batch,
        schedule=schedule,
        num_particles=NUM_PARTICLES,
        mcmc_step_fn=stay,
        mcmc_init_fn=INIT,
        mcmc_parameters={},
    )
    result = jax.jit(smc.run)(random.key(0), few_rows)
    assert bool(jnp.isnan(result.info["acceptance_rate"]).all())
    assert jnp.array_equal(result.info["tempering_param"], schedule)
    assert len(np.unique(np.asarray(result.samples["mu"]))) < NUM_PARTICLES / 2


@pytest.mark.parametrize(
    ("entry", "max_iterations"),
    [(adaptive_tempered_smc, 2), (adaptive_persistent_sampling_smc, 3)],
)
def test_run_that_stops_below_one_is_marked_in_every_site(entry, max_iterations, few_rows):
    smc = entry(discrete_sites, num_particles=200, max_iterations=max_iterations)
    result = jax.jit(smc.run)(random.key(0), few_rows)
    integer = jnp.zeros((), int).dtype
    assert not bool(result.converged)
    assert float(result.tempering_param) < 1
    assert int(result.num_iterations) == max_iterations
    assert bool(jnp.isnan(result.log_evidence))
    assert bool(jnp.isnan(result.samples["mu"]).all())
    assert bool(jnp.isnan(result.samples["tau"]).all())
    assert result.samples["bucket"].dtype == integer
    assert bool((result.samples["bucket"] == jnp.iinfo(integer).min).all())
    assert result.samples["positive"].dtype == bool
    assert not bool(result.samples["positive"].any())


def test_converged_run_keeps_the_values_and_types_of_the_sites(few_rows):
    smc = adaptive_tempered_smc(discrete_sites, num_particles=200)
    samples = jax.jit(smc.run)(random.key(0), few_rows).samples
    assert samples["bucket"].dtype == jnp.zeros((), int).dtype
    assert jnp.array_equal(samples["bucket"], jnp.floor(samples["mu"]).astype(int))
    assert samples["positive"].dtype == bool
    assert jnp.array_equal(samples["positive"], samples["mu"] > 0)


def test_result_holds_arrays_only(few_rows):
    parameters = {name: np.asarray(value) for name, value in hmc_parameters(2).items()}
    smc = adaptive_tempered_smc(
        normal_with_batch,
        num_particles=100,
        mcmc_step_fn=STEP,
        mcmc_init_fn=INIT,
        mcmc_parameters=parameters,
    )
    result = smc.run(random.key(0), few_rows)
    leaves = jax.tree.leaves(result)
    assert isinstance(result, SMCResult)
    assert set(result.parameters) == set(parameters)
    assert all(isinstance(leaf, jax.Array) for leaf in leaves)


def test_info_has_one_record_per_iteration_and_nan_after_the_last(adaptive_fit):
    count = int(adaptive_fit.num_iterations)
    rate = adaptive_fit.info["acceptance_rate"]
    tempering = adaptive_fit.info["tempering_param"]
    assert rate.shape == tempering.shape == (200,)
    assert 0 < count < 200
    assert bool(((rate[:count] > 0) & (rate[:count] <= 1)).all())
    assert bool((jnp.diff(tempering[:count]) > 0).all())
    assert float(tempering[count - 1]) == float(adaptive_fit.tempering_param) == 1.0
    assert bool(jnp.isnan(rate[count:]).all())
    assert bool(jnp.isnan(tempering[count:]).all())


def test_default_kernel_returns_the_tempering_state_and_the_tuned_parameters(adaptive_fit):
    particles = adaptive_fit.state.particles
    variance = jnp.stack([particles["mu"], particles["tau"]], axis=1).var(axis=0)
    assert isinstance(adaptive_fit.state, TemperedSMCState)
    assert adaptive_fit.state.weights.shape == (NUM_PARTICLES,)
    assert adaptive_fit.parameters["step_size"].tolist() == [0.25]
    assert adaptive_fit.parameters["num_integration_steps"].tolist() == [4]
    assert jnp.allclose(adaptive_fit.parameters["inverse_mass_matrix"][0], jnp.diag(variance))


def test_draws_convert_to_arviz_with_the_log_likelihood(data):
    az = pytest.importorskip("arviz")
    x, y = data
    smc = adaptive_tempered_smc(regression, num_particles=NUM_PARTICLES)
    samples = jax.jit(smc.run)(random.key(0), x, y).samples
    adapter = inference_adapter(regression, samples, model_args=(x, y))
    idata = az.from_numpyro(adapter, log_likelihood=True)
    expected = dist.Normal(samples["mu"], samples["sigma"][:, None]).log_prob(y)
    assert dict(idata["posterior"].sizes) == {"sample": NUM_PARTICLES, "mu_dim_0": len(x)}
    assert np.allclose(idata["posterior"]["a"].values, samples["a"])
    assert idata["log_likelihood"]["obs"].shape == (NUM_PARTICLES, len(x))
    assert np.allclose(idata["log_likelihood"]["obs"].values, expected, atol=1e-4)


@pytest.mark.parametrize("keyword", ["num_mcmc_stpes", "num_samples"])
@pytest.mark.parametrize("name", VALID_CALLS)
def test_keyword_that_blackjax_does_not_take_raises_at_construction(name, keyword):
    entry, arguments = VALID_CALLS[name]
    assert isinstance(entry(regression, **arguments), SMC)
    with pytest.raises(TypeError, match=keyword):
        entry(regression, **arguments, **{keyword: 5})


@pytest.mark.parametrize("name", VALID_CALLS)
def test_missing_required_argument_raises_at_construction(name):
    entry, arguments = VALID_CALLS[name]
    arguments = {key: value for key, value in arguments.items() if key != REQUIRED[name]}
    with pytest.raises(TypeError, match=REQUIRED[name]):
        entry(regression, **arguments)


@pytest.mark.parametrize("name", VALID_CALLS)
def test_everything_after_the_model_is_keyword_only(name):
    entry, arguments = VALID_CALLS[name]
    with pytest.raises(TypeError, match="positional"):
        entry(regression, *arguments.values())


@pytest.mark.parametrize(
    "schedule",
    [
        [0.1, 0.5, float(np.nextafter(np.float32(1.0), np.float32(0.0)))],
        [0.1, 0.5, 1.5],
        [-0.5, 0.5, 1.0],
        [0.2, float("nan"), 1.0],
        [0.5, 0.2, 1.0],
        [[0.5, 1.0]],
        [],
        1.0,
    ],
    ids=["below", "above", "negative", "nan", "decreasing", "two_axes", "empty", "scalar"],
)
@pytest.mark.parametrize(
    ("entry", "arguments"),
    [
        (tempered_smc, {}),
        (persistent_sampling_smc, {}),
        (inner_kernel_tuning, {"smc_algorithm": blackjax.persistent_sampling_smc}),
    ],
    ids=["tempered_smc", "persistent_sampling_smc", "inner_kernel_tuning"],
)
def test_schedule_that_would_give_a_wrong_evidence_raises_at_construction(
    entry, arguments, schedule
):
    with pytest.raises(ValueError, match="to exactly 1"):
        entry(regression, schedule=schedule, num_particles=10, **arguments)


def test_schedule_message_shows_a_last_value_that_prints_as_one():
    with pytest.raises(ValueError, match=r"0\.9999999999999999"):
        tempered_smc(regression, schedule=np.cumsum(np.full(10, 0.1)), num_particles=10)


@pytest.mark.parametrize(
    ("sizes", "error"),
    [
        ({"num_particles": 1}, ValueError),
        ({"num_particles": 0}, ValueError),
        ({"num_particles": 500.0}, TypeError),
        ({"num_particles": 10, "max_iterations": 0}, ValueError),
        ({"num_particles": 10, "max_iterations": 2.5}, TypeError),
    ],
)
@pytest.mark.parametrize(
    "build",
    [
        adaptive_tempered_smc,
        lambda model, **sizes: inner_kernel_tuning(
            model, smc_algorithm=blackjax.adaptive_tempered_smc, target_ess=0.5, **sizes
        ),
    ],
    ids=["adaptive_tempered_smc", "inner_kernel_tuning"],
)
def test_size_that_would_fail_in_the_run_raises_at_construction(build, sizes, error):
    with pytest.raises(error):
        build(regression, **sizes)


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (
            lambda: adaptive_tempered_smc(regression, num_particles=10, mcmc_step_fn=STEP),
            TypeError,
            "mcmc_init_fn",
        ),
        (
            lambda: persistent_sampling_smc(
                regression, schedule=SCHEDULE, num_particles=10, n_schedule=25
            ),
            TypeError,
            "n_schedule",
        ),
        (
            lambda: inner_kernel_tuning(
                regression, smc_algorithm=blackjax.tempered_smc, num_particles=10
            ),
            TypeError,
            "needs schedule",
        ),
        (
            lambda: inner_kernel_tuning(
                regression,
                smc_algorithm=blackjax.adaptive_tempered_smc,
                num_particles=10,
                schedule=SCHEDULE,
                target_ess=0.5,
            ),
            TypeError,
            "needs max_iterations",
        ),
        (
            lambda: inner_kernel_tuning(
                regression,
                smc_algorithm=blackjax.adaptive_tempered_smc,
                num_particles=10,
                max_iterations=5,
                target_ess=0.5,
                smc_returns_state_with_parameter_override=True,
            ),
            TypeError,
            "smc_returns_state_with_parameter_override",
        ),
        (
            lambda: inner_kernel_tuning(regression, smc_algorithm=blackjax.nuts, num_particles=10),
            ValueError,
            "wraps",
        ),
        (
            lambda: pretuning(
                regression,
                smc_algorithm=blackjax.persistent_sampling_smc,
                num_particles=10,
                schedule=SCHEDULE,
            ),
            ValueError,
            "wraps",
        ),
        (
            lambda: pretuning(
                regression, **VALID_CALLS["pretuning"][1], update_particles_fn=lambda *args: args
            ),
            TypeError,
            "update_particles_fn",
        ),
    ],
    ids=[
        "inner_kernel_in_part",
        "n_schedule_is_the_length_of_the_schedule",
        "fixed_schedule_without_schedule",
        "adaptive_with_schedule",
        "nested_wrapper",
        "algorithm_without_a_row",
        "pretuning_of_a_persistent_sampler",
        "argument_that_pretuning_sets",
    ],
)
def test_call_that_blackjax_would_reject_in_the_run_raises_at_construction(build, error, message):
    with pytest.raises(error, match=message):
        build()
