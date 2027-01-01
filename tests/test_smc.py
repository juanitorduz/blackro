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
import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.smc import resampling
from blackjax.smc.pretuning import build_pretune
from conftest import LOG_EVIDENCE, REFERENCE, assert_matches, normal_with_batch, regression
from jax import random
from jax.core import Tracer
from jax.flatten_util import ravel_pytree

from blackro.smc import (
    adaptive_persistent_sampling_smc,
    adaptive_tempered_smc,
    inner_kernel_tuning,
    persistent_sampling_smc,
    pretuning,
    tempered_smc,
)

NUM_PARTICLES = 1_000
SCHEDULE = jnp.geomspace(1e-3, 1.0, 25)
STEP, INIT = blackjax.hmc.build_kernel(), blackjax.hmc.init


def hmc_parameters(dimension):
    return {
        "step_size": jnp.array([0.1]),
        "inverse_mass_matrix": jnp.full((1, dimension), 0.1),
        "num_integration_steps": jnp.array([10]),
    }


def tuned(model, dimension):
    def update(rng_key, state, info):
        rows = jax.vmap(lambda particle: ravel_pytree(particle)[0])(state.particles)
        return hmc_parameters(dimension) | {"inverse_mass_matrix": rows.var(axis=0)[None]}

    return inner_kernel_tuning(
        model,
        smc_algorithm=blackjax.tempered_smc,
        schedule=SCHEDULE,
        num_particles=NUM_PARTICLES,
        mcmc_step_fn=STEP,
        mcmc_init_fn=INIT,
        mcmc_parameter_update_fn=update,
        initial_parameter_value=hmc_parameters(dimension),
    )


def pretuned(model, dimension):
    return pretuning(
        model,
        smc_algorithm=blackjax.adaptive_tempered_smc,
        num_particles=NUM_PARTICLES,
        max_iterations=200,
        target_ess=0.5,
        mcmc_step_fn=STEP,
        mcmc_init_fn=INIT,
        num_mcmc_steps=10,
        initial_parameter_value={
            "step_size": jnp.geomspace(0.01, 1.0, NUM_PARTICLES),
            "inverse_mass_matrix": 0.1 * jnp.eye(dimension)[None],
            "num_integration_steps": jnp.array([10]),
        },
        pretune_fn=build_pretune(
            INIT,
            STEP,
            alpha=1e-4,
            sigma_parameters={"step_size": 0.05},
            n_particles=NUM_PARTICLES,
            positive_parameters=["step_size"],
        ),
    )


# Called with a model and its number of unconstrained parameters.
ENTRIES = {
    "tempered_smc": lambda model, _: tempered_smc(
        model, schedule=SCHEDULE, num_particles=NUM_PARTICLES
    ),
    "adaptive_tempered_smc": lambda model, _: adaptive_tempered_smc(
        model, num_particles=NUM_PARTICLES
    ),
    "adaptive_tempered_smc_with_a_kernel_of_the_caller": (
        lambda model, dimension: adaptive_tempered_smc(
            model,
            num_particles=NUM_PARTICLES,
            mcmc_step_fn=STEP,
            mcmc_init_fn=INIT,
            mcmc_parameters=hmc_parameters(dimension),
        )
    ),
    "persistent_sampling_smc": lambda model, _: persistent_sampling_smc(
        model, schedule=SCHEDULE, num_particles=NUM_PARTICLES
    ),
    "adaptive_persistent_sampling_smc": lambda model, _: adaptive_persistent_sampling_smc(
        model, num_particles=NUM_PARTICLES, max_iterations=60
    ),
    "inner_kernel_tuning": tuned,
    "pretuning": pretuned,
}


@pytest.mark.parametrize("name", ENTRIES)
def test_entry_recovers_the_posterior(name, data):
    x, y = data
    result = jax.jit(ENTRIES[name](regression, 3).run)(random.key(0), x, y=y)
    assert bool(result.converged)
    assert_matches(result.samples)


@pytest.mark.parametrize("name", ENTRIES)
def test_entry_recovers_the_log_evidence_over_a_batch_of_keys(name, few_rows):
    smc = ENTRIES[name](normal_with_batch, 2)
    result = jax.vmap(smc.run, (0, None))(random.split(random.key(0), 4), few_rows)
    assert bool(result.converged.all())
    assert abs(float(result.log_evidence.mean()) - LOG_EVIDENCE) < 0.08


def test_tempered_draws_carry_the_weights_of_the_last_iteration(data):
    schedule = jnp.append(jnp.geomspace(1e-3, 0.5, 24), 1.0)
    smc = tempered_smc(regression, schedule=schedule, num_particles=NUM_PARTICLES)
    result = jax.jit(smc.run)(random.key(0), *data)
    # Without the last weights the particles are the wider posterior of tempering parameter 0.5.
    assert float(result.state.particles["a"].std()) / REFERENCE["a"][1] > 1.25
    assert_matches(result.samples)


def test_resampling_fn_is_used_inside_blackjax_and_for_the_final_draws(few_rows):
    traced = set()

    def resample(rng_key, weights, num_samples):
        traced.add(isinstance(weights, Tracer))
        return resampling.multinomial(rng_key, weights, num_samples)

    smc = adaptive_tempered_smc(normal_with_batch, num_particles=50, resampling_fn=resample)
    smc.run(random.key(0), few_rows)
    # Only the loop of BlackJAX is traced in a plain call.
    assert traced == {True, False}


def test_num_mcmc_steps_reaches_blackjax(few_rows):
    def distinct(**parameters):
        smc = adaptive_tempered_smc(normal_with_batch, num_particles=NUM_PARTICLES, **parameters)
        return len(np.unique(smc.run(random.key(0), few_rows).samples["mu"]))

    # Without inner steps the draws are resampled copies of prior draws.
    assert distinct(num_mcmc_steps=0) < 200
    assert distinct() > 600


@pytest.mark.parametrize(
    ("entry", "max_iterations"),
    [(adaptive_tempered_smc, 2), (adaptive_persistent_sampling_smc, 3)],
)
def test_run_that_stops_below_one_is_marked(entry, max_iterations, few_rows):
    smc = entry(normal_with_batch, num_particles=200, max_iterations=max_iterations)
    result = smc.run(random.key(0), few_rows)
    assert not bool(result.converged)
    assert float(result.tempering_param) < 1
    assert int(result.num_iterations) == max_iterations
    assert bool(jnp.isnan(result.log_evidence))
    assert bool(jnp.isnan(result.samples["mu"]).all())


def test_result_has_one_record_per_iteration_and_the_last_parameters(few_rows):
    smc = adaptive_tempered_smc(normal_with_batch, num_particles=NUM_PARTICLES)
    result = smc.run(random.key(0), few_rows)
    count = int(result.num_iterations)
    rate, tempering = result.info["acceptance_rate"], result.info["tempering_param"]
    assert bool(((rate[:count] > 0) & (rate[:count] <= 1)).all())
    assert bool((jnp.diff(tempering[:count]) > 0).all())
    assert float(tempering[count - 1]) == 1.0
    assert bool(jnp.isnan(rate[count:]).all() & jnp.isnan(tempering[count:]).all())
    variances = [particles.var() for particles in result.state.particles.values()]
    np.testing.assert_allclose(
        result.parameters["inverse_mass_matrix"], [jnp.diag(jnp.stack(variances))], rtol=1e-4
    )


def test_acceptance_rate_of_a_kernel_that_reports_none_is_nan(few_rows):
    def stay(rng_key, state, logdensity_fn):
        return state, {"moved": jnp.zeros((), bool)}

    smc = tempered_smc(
        normal_with_batch,
        schedule=SCHEDULE,
        num_particles=100,
        mcmc_step_fn=stay,
        mcmc_init_fn=INIT,
        mcmc_parameters={},
    )
    assert bool(jnp.isnan(smc.run(random.key(0), few_rows).info["acceptance_rate"]).all())


@pytest.mark.parametrize(
    "schedule",
    [
        jnp.array([0.1, 0.5, 1.0 - 1e-7], "float32"),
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
def test_schedule_that_would_give_a_wrong_evidence_raises(schedule):
    with pytest.raises(ValueError, match="to exactly 1"):
        tempered_smc(regression, schedule=schedule, num_particles=10)


WRONG_CALLS = {
    "misspelled keyword": (adaptive_tempered_smc, dict(num_mcmc_stpes=5), TypeError, "stpes"),
    "misspelled keyword of a wrapper": (
        inner_kernel_tuning,
        dict(
            smc_algorithm=blackjax.adaptive_tempered_smc,
            max_iterations=5,
            target_ess=0.5,
            num_mcmc_stpes=5,
        ),
        TypeError,
        "stpes",
    ),
    "missing argument of the wrapped algorithm": (
        inner_kernel_tuning,
        dict(smc_algorithm=blackjax.adaptive_tempered_smc, max_iterations=5),
        TypeError,
        "target_ess",
    ),
    "one particle": (adaptive_tempered_smc, dict(num_particles=1), ValueError, "2 particles"),
    "particles that are not whole": (
        adaptive_tempered_smc,
        dict(num_particles=500.0),
        TypeError,
        "integer",
    ),
    "no iterations": (adaptive_tempered_smc, dict(max_iterations=0), ValueError, "at least 1"),
    "inner kernel in part": (
        adaptive_tempered_smc,
        dict(mcmc_step_fn=STEP),
        TypeError,
        "mcmc_init_fn",
    ),
    "argument that the entry sets": (
        persistent_sampling_smc,
        dict(schedule=SCHEDULE, n_schedule=25),
        TypeError,
        "n_schedule",
    ),
    "fixed schedule without a schedule": (
        inner_kernel_tuning,
        dict(smc_algorithm=blackjax.tempered_smc),
        TypeError,
        "needs schedule",
    ),
    "adaptive algorithm with a schedule": (
        inner_kernel_tuning,
        dict(smc_algorithm=blackjax.adaptive_tempered_smc, schedule=SCHEDULE),
        TypeError,
        "needs max_iterations",
    ),
    "wrapped algorithm that is not SMC": (
        inner_kernel_tuning,
        dict(smc_algorithm=blackjax.nuts),
        ValueError,
        "wraps",
    ),
    "pretuning of a persistent sampler": (
        pretuning,
        dict(smc_algorithm=blackjax.persistent_sampling_smc, schedule=SCHEDULE),
        ValueError,
        "wraps",
    ),
}


@pytest.mark.parametrize(
    ("entry", "options", "error", "message"), WRONG_CALLS.values(), ids=WRONG_CALLS
)
def test_a_wrong_call_fails_when_the_entry_is_built(entry, options, error, message):
    with pytest.raises(error, match=message):
        entry(regression, **{"num_particles": 10, **options})
