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

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from blackjax.adaptation.base import AdaptationResults
from blackjax.base import AdaptationAlgorithm
from conftest import mixture, normal_with_batch, run
from jax import random

import blackro
from blackro import BlackJAXKernel, keyed_minibatch, sgld

MINIBATCH = partial(normal_with_batch, batch=100)
NEAR = {"mu": jnp.array(1.45), "tau": jnp.array(-0.33)}
# Posterior means of `normal_with_batch` on `many_rows`.
MU, TAU = 1.488, 0.708


def test_subsampled_plate_picks_the_minibatch(many_rows):
    kernel = sgld(MINIBATCH, step_size=1e-5)
    samples = run(kernel, many_rows, warmup=2_000, samples=20_000, init_params=NEAR).get_samples()
    assert abs(float(samples["mu"].mean()) - MU) < 0.004
    assert abs(float(samples["tau"].mean()) - TAU) < 0.004


@pytest.mark.parametrize(
    ("entry", "parameters"),
    [
        (blackro.sghmc, dict(step_size=1e-5, alpha=0.1)),
        (blackro.sgnht, dict(step_size=1e-5)),
        (
            blackro.csgld,
            dict(
                step_size_diff=1e-5,
                step_size_stoch=1e-5,
                zeta=0.0,
                num_partitions=8,
                energy_gap=100,
                min_energy=5_000,
            ),
        ),
    ],
)
def test_other_stochastic_gradient_samplers(entry, parameters, many_rows):
    kernel = entry(MINIBATCH, **parameters)
    samples = run(kernel, many_rows, warmup=5_000, samples=20_000, init_params=NEAR).get_samples()
    # A chain that stays at its start is 0.038 away.
    assert abs(float(samples["mu"].mean()) - MU) < 0.03


def test_model_that_picks_its_own_rows_with_prng_key(many_rows):
    def model(obs):
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        rows = obs[random.randint(numpyro.prng_key(), (100,), 0, len(obs))]
        numpyro.factor("likelihood", len(obs) * dist.Normal(mu, 0.7).log_prob(rows).mean())

    def by_hand(logdensity_fn, step_size):
        return keyed_minibatch(blackjax.sgld(jax.grad(logdensity_fn)), step_size=step_size)

    kernel = BlackJAXKernel(model, by_hand, step_size=1e-5)
    start = {"mu": NEAR["mu"]}
    samples = run(kernel, many_rows, warmup=2_000, samples=20_000, init_params=start).get_samples()
    assert abs(float(samples["mu"].mean()) - MU) < 0.004


def test_adaptation_can_return_the_bare_position_as_its_state(many_rows):
    def adaptation(logdensity_fn):
        def adapt(rng_key, position, num_steps):
            return AdaptationResults(position, {"step_size": jnp.asarray(1e-5)}), None

        return AdaptationAlgorithm(adapt)

    kernel = sgld(MINIBATCH, adaptation=adaptation)
    samples = run(kernel, many_rows, warmup=2_000, samples=20_000, init_params=NEAR).get_samples()
    assert abs(float(samples["mu"].mean()) - MU) < 0.01


def test_keywords_of_step_init_and_constructor_reach_blackjax(many_rows):
    spread = [
        float(run(kernel, many_rows, init_params=NEAR).get_samples()["mu"].std())
        for kernel in (
            sgld(MINIBATCH, step_size=1e-5, temperature=100.0),
            sgld(MINIBATCH, step_size=1e-5),
        )
    ]
    assert spread[0] > 2 * spread[1]
    thermostat = blackro.sgnht(MINIBATCH, step_size=1e-5, init_xi=0.5)
    contour = blackro.csgld(MINIBATCH, step_size_diff=1e-5, step_size_stoch=1e-5, num_partitions=8)
    states = [
        kernel.init(random.key(0), 0, NEAR, (many_rows,), {}).state
        for kernel in (thermostat, contour)
    ]
    assert float(states[0].xi) == 0.5
    assert states[1].energy_pdf.shape == (8,)


def test_param_sites_keep_their_value_at_every_step(data):
    def model(obs):
        w = numpyro.param("w", lambda key: random.normal(key))
        mu = numpyro.sample("mu", dist.Normal(w, 1.0))
        numpyro.sample("obs", dist.Normal(mu, 1.0).expand([len(obs)]), obs=obs)

    kernel = sgld(model, step_size=1e-3)
    run(kernel, data[1], warmup=0, samples=1)
    logdensity_fn, z = kernel._logdensity_fn((data[1],), {}), {"mu": jnp.array(0.3)}
    values = [float(logdensity_fn(z, random.key(i))) for i in range(4)]
    np.testing.assert_allclose(values, float(logdensity_fn(z)), rtol=1e-5)


def test_discrete_latents_are_rejected(mixture_rows):
    with pytest.raises(ValueError, match="'c'"):
        run(sgld(mixture, step_size=1e-5), mixture_rows, warmup=0, samples=5)


def test_latents_inside_a_plate_are_rejected_in_the_run_that_subsamples_it(data):
    def model(obs, batch=None):
        mu = numpyro.sample("mu", dist.Normal(0, 5.0))
        with numpyro.plate("n", len(obs), subsample_size=batch):
            t = numpyro.sample("t", dist.Normal(mu, 1.0))
            numpyro.sample("obs", dist.Normal(t, 0.5), obs=numpyro.subsample(obs, 0))

    mcmc = run(sgld(model, step_size=1e-5), data[1], warmup=0, samples=5)
    with pytest.raises(ValueError, match="'t'"):
        mcmc.run(random.key(1), data[1], batch=20)


@pytest.mark.parametrize(
    ("entry", "options", "error", "message"),
    [
        (sgld, dict(stepsize=1e-5), TypeError, "sgld.*stepsize"),
        (blackro.csgld, dict(step_size_diff=1e-5), TypeError, "csgld.*step_size_stoch"),
        (sgld, dict(step_size=1e-5, adaptation="default"), ValueError, "sgld.*no default"),
    ],
)
def test_a_wrong_call_fails_when_the_entry_is_built(entry, options, error, message):
    with pytest.raises(error, match=message):
        entry(MINIBATCH, **options)
