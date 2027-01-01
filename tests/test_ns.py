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
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc.slice import random_order
from blackjax.ns import utils
from blackjax.ns.base import NSInfo
from conftest import LOG_EVIDENCE, assert_matches, normal_with_batch, regression
from jax import random

from blackro.ns import _log_weights, nss, nsswig

# `coordinate_order` is an argument of `blackjax.nsswig` only.
ENTRIES = (nss, partial(nsswig, coordinate_order=random_order))
# Enough iterations for `normal_with_batch`, and a smaller buffer than the default.
MAX_ITERATIONS = 400
NUM_LIVE, NUM_DELETE = 1_000, 50


@pytest.fixture(scope="module")
def padded(few_rows):
    ns = nss(normal_with_batch, max_iterations=MAX_ITERATIONS)
    return jax.jit(ns.run)(random.key(0), few_rows)


@pytest.mark.parametrize("entry", ENTRIES)
def test_entry_recovers_the_posterior(entry, data):
    x, y = data
    result = jax.jit(entry(regression).run)(random.key(0), x, y=y)
    assert bool(result.converged)
    assert_matches(result.samples)


@pytest.mark.parametrize("entry", ENTRIES)
def test_entry_recovers_the_log_evidence_over_a_batch_of_keys(entry, few_rows):
    ns = entry(normal_with_batch, max_iterations=MAX_ITERATIONS)
    result = jax.vmap(ns.run, (0, None))(random.split(random.key(0), 8), few_rows)
    errors = result.log_evidence - LOG_EVIDENCE
    assert bool(result.converged.all())
    assert abs(float(errors.mean())) < 0.1
    # The reported deviation is the size of the errors over the keys.
    assert 0.4 < float(errors.std() / result.log_evidence_sd.mean()) < 2.0


def test_run_that_max_iterations_stopped_is_not_converged_and_has_nan_draws(data):
    result = nss(regression, max_iterations=20).run(random.key(0), *data)
    assert not bool(result.converged)
    assert int(result.num_iterations) == 20
    assert all(bool(jnp.isnan(site).all()) for site in result.samples.values())
    assert bool(jnp.isfinite(result.log_evidence))


def test_run_that_meets_the_stopping_test_in_its_last_iteration_is_converged(data):
    ns = nss(regression, tolerance=float(jnp.finfo("float32").max), max_iterations=1)
    result = ns.run(random.key(0), *data)
    assert int(result.num_iterations) == 1
    assert bool(result.converged)


def test_run_that_a_loose_tolerance_stops_gets_the_rest_from_the_live_points(
    few_rows, padded, data
):
    ns = nss(normal_with_batch, tolerance=3.0, max_iterations=MAX_ITERATIONS)
    loose = ns.run(random.key(0), few_rows)
    assert int(loose.num_iterations) < int(padded.num_iterations) - 20
    assert abs(float(loose.log_evidence) - LOG_EVIDENCE) < 0.3
    assert_matches(nss(regression, tolerance=3.0).run(random.key(0), *data).samples)


def test_info_holds_the_points_of_the_run_and_marks_the_unused_rows(padded):
    dead = int(padded.num_iterations) * NUM_DELETE
    rows = jnp.arange(MAX_ITERATIONS * NUM_DELETE + NUM_LIVE)
    used = (rows < dead) | (rows >= MAX_ITERATIONS * NUM_DELETE)
    loglikelihood = padded.info.particles.loglikelihood
    assert jnp.array_equal(~jnp.isnan(loglikelihood), used)
    assert jnp.array_equal(~jnp.isneginf(padded.info.log_weights), used)
    assert jnp.array_equal(loglikelihood[-NUM_LIVE:], padded.state.particles.loglikelihood)


def test_weights_and_ess_equal_those_of_blackjax_without_the_unused_rows(padded, monkeypatch):
    particles = padded.info.particles
    keep = ~jnp.isnan(particles.loglikelihood)
    run = NSInfo(jax.tree.map(lambda leaf: leaf[keep], particles), None)
    # Both sides draw their volumes from the same table, whatever the number of rows.
    volumes = random.uniform(random.key(1), (len(keep), 100))
    monkeypatch.setattr(jax.random, "uniform", lambda rng_key, shape: volumes[: shape[0]])
    weights = _log_weights(random.key(2), particles, keep)
    expected = utils.log_weights(random.key(2), run)
    np.testing.assert_allclose(weights[keep], expected, rtol=1e-5, atol=1e-5)
    assert float(padded.ess) == pytest.approx(float(utils.ess(random.key(1), run)), rel=0.02)


def test_max_steps_reaches_blackjax_and_does_not_cap_the_run(few_rows):
    def run(**parameters):
        ns = nss(normal_with_batch, num_live=100, max_iterations=20, **parameters)
        return ns.run(random.key(0), few_rows)

    capped, default = run(max_steps=1), run()
    assert int(capped.num_iterations) == 20
    assert not jnp.array_equal(capped.info.log_weights, default.info.log_weights)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"num_live": 200.0}, TypeError, "integer"),
        ({"num_live": 0}, ValueError, "num_live"),
        ({"max_iterations": 0}, ValueError, "max_iterations"),
        ({"num_draws": 0}, ValueError, "num_draws"),
        ({"num_live": 100, "num_delete": 100}, ValueError, "num_delete"),
        ({"num_live": 100, "num_delete": 0}, ValueError, "num_delete"),
        ({"num_inner_stps": 5}, TypeError, "num_inner_stps"),
        # A keyword of `nsswig` only.
        ({"coordinate_order": random_order}, TypeError, "coordinate_order"),
    ],
)
def test_a_wrong_call_fails_when_the_entry_is_built(options, error, message):
    with pytest.raises(error, match=message):
        nss(regression, **options)
