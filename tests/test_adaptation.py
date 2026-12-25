import inspect
from functools import partial

import blackjax
import jax
import jax.numpy as jnp
import optax
import pytest
from blackjax.adaptation.adjusted_mclmc_adaptation import _AVG_FLOOR
from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState
from blackjax.mcmc.integrators import isokinetic_velocity_verlet
from conftest import NEAR_MODE, assert_matches_reference, regression, run
from jax import random
from numpyro.infer.util import initialize_model

from blackro import mclmc
from blackro.adaptation import (
    adjusted_mclmc_adaptation,
    adjusted_mclmc_dynamic_adaptation,
    chees_adaptation,
    mclmc_adaptation,
)
from blackro.mcmc import BlackJAXKernel
from blackro.names import ADJUSTED_MCLMC_MIN_STEPS

ADJUSTED = {
    "static": (blackjax.adjusted_mclmc, adjusted_mclmc_adaptation),
    "dynamic": (blackjax.adjusted_mclmc_dynamic, adjusted_mclmc_dynamic_adaptation),
}
TUNING_KERNEL = ("integrator", "L_proposal_factor")


@pytest.fixture(scope="module")
def density(data):
    info = initialize_model(random.key(0), regression, model_args=data)
    return (lambda z: -info.potential_fn(z)), info.param_info.z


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

    for name in ("mclmc_find_L_and_step_size", "adjusted_mclmc_find_L_and_step_size"):
        monkeypatch.setattr(blackjax, name, partial(counting, getattr(blackjax, name)))
    return spent


def _defaults(function, skip=()):
    return {
        name: parameter.default
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.default is not inspect.Parameter.empty
        and name not in skip
        and not name.startswith("_")
    }


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"frac_tune3": 0.0},
        {"frac_tune1": 0.2, "frac_tune2": 0.3, "diagonal_preconditioning": False},
    ],
)
@pytest.mark.parametrize("budget", [25, 321, 1_000])
def test_mclmc_adaptation_spends_the_budget(budget, options, density, sampler_steps):
    logdensity_fn, start = density
    adaptation = mclmc_adaptation(logdensity_fn, **options)
    (_, parameters), _ = adaptation.run(random.key(1), start, budget)
    assert abs(sampler_steps() - budget) <= 2
    assert set(parameters) == {"L", "step_size", "inverse_mass_matrix"}


def test_collapsed_tuning_reports_every_step_as_failed(monkeypatch, data):
    tuner = blackjax.mclmc_find_L_and_step_size

    def collapsed(*args, **kwargs):
        state, tuned, spent = tuner(*args, **kwargs)
        return state, tuned._replace(step_size=jnp.zeros(())), spent

    monkeypatch.setattr(blackjax, "mclmc_find_L_and_step_size", collapsed)
    mcmc = run(mclmc(regression), *data, warmup=100, samples=50)
    assert mcmc.get_extra_fields()["diverging"].all()


def test_upstream_tuner_still_spends_a_third(density):
    logdensity_fn, start = density
    state = blackjax.mclmc.init(start, logdensity_fn, random.key(0))
    kernel = blackjax.mclmc.build_kernel()
    _, _, spent = blackjax.mclmc_find_L_and_step_size(
        kernel, 3_000, state, random.key(1), logdensity_fn=logdensity_fn
    )
    assert int(spent) == 1_000


def test_mclmc_adaptation_with_other_options_recovers_the_posterior(data):
    adaptation = partial(
        mclmc_adaptation,
        frac_tune1=0.2,
        frac_tune3=0.2,
        desired_energy_var=1e-4,
        trust_in_estimate=2.0,
        num_effective_samples=100,
        l_factor=0.5,
    )
    kernel = BlackJAXKernel(regression, blackjax.mclmc, adaptation)
    mcmc = run(kernel, *data, warmup=1_000, samples=2_000, chains=4, method="vectorized")
    assert_matches_reference(mcmc.get_samples())


def test_options_keep_the_names_and_defaults_of_blackjax():
    tuner = _defaults(blackjax.mclmc_find_L_and_step_size, ("logdensity_fn",))
    assert _defaults(mclmc_adaptation, ("integrator",)) == tuner
    tuner = _defaults(blackjax.adjusted_mclmc_find_L_and_step_size)
    for sampler, wrapper in ADJUSTED.values():
        assert _defaults(wrapper, TUNING_KERNEL) == tuner
        of_sampler, of_wrapper = _defaults(sampler.differentiable), _defaults(wrapper)
        assert all(of_sampler[name] == of_wrapper[name] for name in TUNING_KERNEL)
    upstream = blackjax.chees_adaptation(jnp.sum, 2)
    tuner = _defaults(blackjax.chees_adaptation, ("jitter_generator",))
    assert _defaults(chees_adaptation) == tuner | _defaults(upstream.run, ("num_steps",))


@pytest.mark.parametrize(
    ("name", "options", "budget", "unspent"),
    [
        ("static", {}, 321, 3),
        ("static", {"frac_tune3": 0.1, "num_windows": 2}, 1_000, 10),
        ("dynamic", {}, 1_000, 3),
        ("dynamic", {"frac_tune1": 0.2, "frac_tune2": 0.0}, 100, 3),
    ],
)
def test_adjusted_mclmc_adaptation_spends_the_budget(
    name, options, budget, unspent, density, sampler_steps
):
    logdensity_fn, start = density
    adaptation = ADJUSTED[name][1](logdensity_fn, target=0.9, **options)
    adaptation.run(random.key(1), start, budget)
    assert 0 <= budget - sampler_steps() <= unspent


@pytest.mark.parametrize("name", ADJUSTED)
def test_adjusted_mclmc_adaptation_returns_the_parameters_of_its_sampler(name, density):
    logdensity_fn, start = density
    sampler, wrapper = ADJUSTED[name]
    adaptation = wrapper(logdensity_fn, target=0.9, diagonal_preconditioning=False)
    (state, parameters), _ = adaptation.run(random.key(1), start, 100)
    assert (parameters["inverse_mass_matrix"] == 1).all()
    algorithm = sampler(logdensity_fn, **parameters)
    new_state, info = algorithm.step(random.key(2), state)
    assert jax.tree.structure(new_state) == jax.tree.structure(state)
    assert not info.is_divergent


@pytest.mark.parametrize("name", ADJUSTED)
def test_params_start_reaches_the_tuner(name, monkeypatch, density):
    logdensity_fn, start = density
    tuner = blackjax.adjusted_mclmc_find_L_and_step_size
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["params"])
        return tuner(*args, **kwargs)

    monkeypatch.setattr(blackjax, "adjusted_mclmc_find_L_and_step_size", spy)
    params = MCLMCAdaptationState(1.0, 0.5, jnp.ones(len(start)))
    ADJUSTED[name][1](logdensity_fn, target=0.9, params=params).run(random.key(1), start, 100)
    assert seen[0] is params


@pytest.mark.parametrize("name", ADJUSTED)
def test_proposal_factor_reaches_the_tuning_kernel(name, density):
    logdensity_fn, start = density
    step_sizes = [
        ADJUSTED[name][1](logdensity_fn, target=0.9, L_proposal_factor=factor).run(
            random.key(3), start, 300
        )[0][1]["step_size"]
        for factor in (0.5, jnp.inf)
    ]
    assert step_sizes[0] != step_sizes[1]


@pytest.mark.parametrize("name", ADJUSTED)
def test_adjusted_mclmc_adaptation_recovers_the_posterior(name, data):
    sampler, wrapper = ADJUSTED[name]
    kernel = BlackJAXKernel(regression, sampler, partial(wrapper, target=0.9))
    mcmc = run(kernel, *data, warmup=1_000, samples=5_000, chains=2, method="vectorized")
    assert_matches_reference(mcmc.get_samples())


@pytest.mark.parametrize("name", ADJUSTED)
def test_another_integrator_on_tuner_and_sampler_keeps_the_acceptance_rate(name, data):
    sampler, wrapper = ADJUSTED[name]
    adaptation = partial(wrapper, target=0.9, integrator=isokinetic_velocity_verlet)
    kernel = BlackJAXKernel(regression, sampler, adaptation, integrator=isokinetic_velocity_verlet)
    mcmc = run(
        kernel,
        *data,
        warmup=1_000,
        samples=5_000,
        chains=2,
        method="vectorized",
        extra_fields=("accept_prob",),
    )
    assert_matches_reference(mcmc.get_samples())
    assert 0.85 < float(mcmc.get_extra_fields()["accept_prob"].mean()) < 0.96


@pytest.mark.parametrize("steps", [3, 5])
def test_static_sampler_runs_the_target_number_of_steps_for_every_key(steps, data):
    adaptation = partial(adjusted_mclmc_adaptation, target=0.9, target_num_integration_steps=steps)
    kernel = BlackJAXKernel(regression, blackjax.adjusted_mclmc, adaptation)
    mcmc = run(
        kernel,
        *data,
        warmup=300,
        samples=20,
        chains=64,
        method="vectorized",
        extra_fields=("num_steps",),
    )
    assert (mcmc.get_extra_fields()["num_steps"] == steps).all()


def test_dynamic_sampler_averages_the_target_number_of_steps(data):
    adaptation = partial(
        adjusted_mclmc_dynamic_adaptation, target=0.9, target_num_integration_steps=3.5
    )
    kernel = BlackJAXKernel(regression, blackjax.adjusted_mclmc_dynamic, adaptation)
    mcmc = run(kernel, *data, warmup=300, samples=4_000, extra_fields=("num_steps",))
    assert abs(float(mcmc.get_extra_fields()["num_steps"].mean()) - 3.5) < 0.1


def test_static_wrapper_rejects_a_number_of_steps_that_is_not_whole():
    with pytest.raises(ValueError, match="adjusted_mclmc_dynamic"):
        adjusted_mclmc_adaptation(jnp.sum, target=0.9, target_num_integration_steps=2.5)


@pytest.mark.parametrize("name", ADJUSTED)
def test_steps_below_the_floor_of_the_tuner_raise(name):
    assert ADJUSTED_MCLMC_MIN_STEPS == _AVG_FLOOR
    with pytest.raises(ValueError, match="step size"):
        ADJUSTED[name][1](jnp.sum, target=0.9, target_num_integration_steps=1)


@pytest.mark.parametrize(
    "build",
    [
        partial(mclmc_adaptation, frac_tune1=0, frac_tune2=0, frac_tune3=0),
        partial(adjusted_mclmc_adaptation, target=0.9, frac_tune1=0, frac_tune2=0),
        partial(adjusted_mclmc_dynamic_adaptation, target=0.9, frac_tune1=0, frac_tune2=0),
    ],
)
def test_a_budget_without_a_stage_raises(build):
    with pytest.raises(ValueError, match="frac_tune1"):
        build(jnp.sum)


@pytest.mark.parametrize(
    "build",
    [
        partial(mclmc_adaptation, desired_energy_variance=1e-4),
        adjusted_mclmc_adaptation,
        adjusted_mclmc_dynamic_adaptation,
        partial(adjusted_mclmc_adaptation, target=0.9, divergence_threshold=1_000),
        partial(adjusted_mclmc_dynamic_adaptation, target=0.9, divergence_threshold=1_000),
        partial(chees_adaptation, num_chains=4, step_size=0.1),
        partial(chees_adaptation, num_chains=4, optim=optax.adam(0.02)),
        partial(chees_adaptation, num_chains=4, step_size=0.1, optim=optax.adam(0.02), jitter=1),
        partial(
            chees_adaptation,
            num_chains=4,
            step_size=0.1,
            optim=optax.adam(0.02),
            jitter_generator=random.uniform,
        ),
    ],
)
def test_a_wrong_call_fails_when_the_wrapper_is_built(build):
    with pytest.raises(TypeError, match="keyword"):
        build(jnp.sum)


@pytest.mark.parametrize("name", ADJUSTED)
def test_failed_adjusted_tuning_reports_every_step_as_divergent(name, monkeypatch, data):
    tuner = blackjax.adjusted_mclmc_find_L_and_step_size
    sampler, wrapper = ADJUSTED[name]

    def failed(*args, **kwargs):
        state, tuned, spent = tuner(*args, **kwargs)
        return (
            state,
            tuned._replace(L=tuned.L * jnp.nan, step_size=tuned.step_size * jnp.nan),
            spent,
        )

    monkeypatch.setattr(blackjax, "adjusted_mclmc_find_L_and_step_size", failed)
    kernel = BlackJAXKernel(regression, sampler, partial(wrapper, target=0.9))
    mcmc = run(kernel, *data, warmup=100, samples=50)
    assert mcmc.get_extra_fields()["diverging"].all()


def test_chees_adaptation_spends_the_budget_on_every_chain(density):
    logdensity_fn, start = density
    positions = jax.tree.map(lambda leaf: leaf + 0.01 * jnp.arange(8), start)
    adaptation = chees_adaptation(
        logdensity_fn, num_chains=8, step_size=0.1, optim=optax.adam(0.02)
    )
    (_, parameters), info = adaptation.run(random.key(1), positions, 120)
    assert info.info.acceptance_rate.shape == (120, 8)
    assert parameters["step_size"].shape == ()


def test_chees_adaptation_recovers_the_posterior_from_starts_near_it(data):
    chains = 16
    keys = random.split(random.key(0), len(NEAR_MODE))
    start = {
        name: value + 0.1 * random.normal(key, (chains,))
        for key, (name, value) in zip(keys, NEAR_MODE.items(), strict=True)
    }
    adaptation = partial(
        chees_adaptation, num_chains=chains, step_size=0.1, optim=optax.adam(0.02)
    )
    kernel = BlackJAXKernel(regression, blackjax.dhmc, adaptation, cross_chain=True)
    mcmc = run(
        kernel,
        *data,
        samples=500,
        chains=chains,
        method="vectorized",
        init_params=start,
        extra_fields=("diverging",),
    )
    assert_matches_reference(mcmc.get_samples())
    assert not mcmc.get_extra_fields()["diverging"].any()
