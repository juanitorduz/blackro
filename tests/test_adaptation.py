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
from functools import partial

import blackjax
import jax
import jax.numpy as jnp
import optax
import pytest
from blackjax.adaptation.adjusted_mclmc_adaptation import _AVG_FLOOR
from blackjax.mcmc.integrators import isokinetic_velocity_verlet
from conftest import assert_matches, regression, run
from jax import random
from numpyro.infer.util import initialize_model

from blackro import adjusted_mclmc, adjusted_mclmc_dynamic, mclmc
from blackro.adaptation import (
    adjusted_mclmc_adaptation,
    adjusted_mclmc_dynamic_adaptation,
    chees_adaptation,
    mclmc_adaptation,
)
from blackro.names import ADJUSTED_MCLMC_MIN_STEPS

TUNERS = ("mclmc_find_L_and_step_size", "adjusted_mclmc_find_L_and_step_size")
STATIC = partial(adjusted_mclmc_adaptation, target=0.9)
DYNAMIC = partial(adjusted_mclmc_dynamic_adaptation, target=0.9)


@pytest.fixture(scope="module")
def density(data):
    info = initialize_model(random.key(0), regression, model_args=data)
    return lambda z: -info.potential_fn(z), info.param_info.z


@pytest.fixture
def sampler_steps(monkeypatch):
    calls = []

    def counting(tuner, kernel, *args, **kwargs):
        def counted(**arguments):
            jax.debug.callback(lambda: calls.append(1))
            return kernel(**arguments)

        return tuner(counted, *args, **kwargs)

    def spent():
        jax.effects_barrier()
        return len(calls)

    for name in TUNERS:
        monkeypatch.setattr(blackjax, name, partial(counting, getattr(blackjax, name)))
    return spent


@pytest.mark.parametrize(
    ("adaptation", "budget", "least", "most"),
    [
        (mclmc_adaptation, 321, 319, 323),
        (partial(mclmc_adaptation, frac_tune3=0.0), 25, 23, 27),
        (partial(mclmc_adaptation, diagonal_preconditioning=False), 1_000, 998, 1_002),
        (STATIC, 321, 318, 321),
        (partial(STATIC, frac_tune3=0.1, num_windows=2), 1_000, 990, 1_000),
        (partial(DYNAMIC, frac_tune2=0.0), 100, 97, 100),
    ],
)
def test_tuner_spends_the_budget(adaptation, budget, least, most, density, sampler_steps):
    logdensity_fn, start = density
    adaptation(logdensity_fn).run(random.key(1), start, budget)
    assert least <= sampler_steps() <= most


def test_chees_spends_the_budget_on_every_chain(density):
    logdensity_fn, start = density
    starts = jax.tree.map(lambda leaf: leaf + 0.01 * jnp.arange(8), start)
    chees = chees_adaptation(logdensity_fn, num_chains=8, step_size=0.1, optim=optax.adam(0.02))
    _, info = chees.run(random.key(1), starts, 120)
    assert info.info.acceptance_rate.shape == (120, 8)


def defaults(function, skip=()):
    return {
        name: parameter.default
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.default is not parameter.empty
        and name not in skip
        and not name.startswith("_")
    }


def test_options_keep_the_names_and_defaults_of_blackjax():
    tuner = defaults(blackjax.mclmc_find_L_and_step_size, ("logdensity_fn",))
    assert defaults(mclmc_adaptation, ("integrator",)) == tuner
    tuner = defaults(blackjax.adjusted_mclmc_find_L_and_step_size)
    for sampler, wrapper in [
        (blackjax.adjusted_mclmc, adjusted_mclmc_adaptation),
        (blackjax.adjusted_mclmc_dynamic, adjusted_mclmc_dynamic_adaptation),
    ]:
        shared = ("integrator", "L_proposal_factor")
        assert defaults(wrapper, shared) == tuner
        assert all(defaults(sampler.differentiable)[k] == defaults(wrapper)[k] for k in shared)
    upstream = blackjax.chees_adaptation(jnp.sum, 2)
    tuner = defaults(blackjax.chees_adaptation, ("jitter_generator",))
    assert defaults(chees_adaptation) == tuner | defaults(upstream.run, ("num_steps",))
    assert ADJUSTED_MCLMC_MIN_STEPS == _AVG_FLOOR


@pytest.mark.parametrize(
    ("adaptation", "tuner"),
    [
        (mclmc_adaptation, TUNERS[0]),
        (adjusted_mclmc_adaptation, TUNERS[1]),
        (adjusted_mclmc_dynamic_adaptation, TUNERS[1]),
    ],
)
def test_every_option_reaches_the_tuner_of_blackjax(adaptation, tuner, monkeypatch, density):
    seen = {}

    def spy(*args, **kwargs):
        seen.update(kwargs)
        raise InterruptedError

    monkeypatch.setattr(blackjax, tuner, spy)
    logdensity_fn, start = density
    kernel_options = ("logdensity_fn", "integrator", "L_proposal_factor")
    names = [n for n in inspect.signature(adaptation).parameters if n not in kernel_options]
    # A different number for each option. The spy stops the run before BlackJAX reads them.
    options = {name: float(value) for value, name in enumerate(names, start=2)}
    with pytest.raises(InterruptedError):
        adaptation(logdensity_fn, **options).run(random.key(0), start, 100)
    assert {name: seen[name] for name in options} == options


@pytest.mark.parametrize(
    ("adaptation", "option"),
    [
        (mclmc_adaptation, dict(integrator=isokinetic_velocity_verlet)),
        (STATIC, dict(L_proposal_factor=0.5)),
        (DYNAMIC, dict(L_proposal_factor=0.5)),
    ],
)
def test_options_of_the_tuning_kernel_change_the_tuned_step_size(adaptation, option, density):
    logdensity_fn, start = density
    step_sizes = [
        adaptation(logdensity_fn, **o).run(random.key(3), start, 300)[0].parameters["step_size"]
        for o in ({}, option)
    ]
    assert step_sizes[0] != step_sizes[1]


@pytest.mark.parametrize(
    ("entry", "tuner", "step_size"),
    [
        (mclmc, TUNERS[0], 0.0),
        (partial(adjusted_mclmc, target=0.9), TUNERS[1], jnp.nan),
        (partial(adjusted_mclmc_dynamic, target=0.9), TUNERS[1], 0.0),
    ],
)
def test_failed_tuning_is_reported_as_a_divergence_at_every_draw(
    entry, tuner, step_size, monkeypatch, data
):
    tune = getattr(blackjax, tuner)

    def failed(*args, **kwargs):
        state, tuned, spent = tune(*args, **kwargs)
        return state, tuned._replace(step_size=jnp.full((), step_size)), spent

    monkeypatch.setattr(blackjax, tuner, failed)
    mcmc = run(entry(regression), *data, warmup=100, samples=50)
    assert mcmc.get_extra_fields()["diverging"].all()


@pytest.mark.parametrize("entry", [adjusted_mclmc, adjusted_mclmc_dynamic])
def test_tuner_and_sampler_use_the_same_integrator(entry, data):
    kernel = entry(regression, target=0.9, integrator=isokinetic_velocity_verlet)
    options = dict(warmup=1_000, samples=5_000, chains=2, method="vectorized")
    mcmc = run(kernel, *data, extra_fields=("accept_prob",), **options)
    assert_matches(mcmc.get_samples())
    # Another integrator in the tuner would miss the target acceptance rate of 0.9.
    assert 0.85 < float(mcmc.get_extra_fields()["accept_prob"].mean()) < 0.96


def test_static_sampler_takes_the_target_number_of_steps_in_every_chain(data):
    kernel = adjusted_mclmc(regression, target=0.9, target_num_integration_steps=3)
    options = dict(warmup=300, samples=20, chains=64, method="vectorized")
    mcmc = run(kernel, *data, extra_fields=("num_steps",), **options)
    assert (mcmc.get_extra_fields()["num_steps"] == 3).all()


def test_dynamic_sampler_averages_the_target_number_of_steps(data):
    kernel = adjusted_mclmc_dynamic(regression, target=0.9, target_num_integration_steps=3.5)
    mcmc = run(kernel, *data, warmup=300, samples=4_000, extra_fields=("num_steps",))
    assert abs(float(mcmc.get_extra_fields()["num_steps"].mean()) - 3.5) < 0.1
