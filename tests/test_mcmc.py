import pickle
from functools import partial

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import pytest
from blackjax.adaptation.base import AdaptationResults
from blackjax.base import AdaptationAlgorithm
from blackjax.mcmc.integrators import yoshida
from conftest import (
    METHODS,
    NEAR_MODE,
    assert_matches_reference,
    mixture,
    normal_with_batch,
    regression,
    run,
)
from jax import random
from jax.flatten_util import ravel_pytree
from jax.scipy.stats import multivariate_normal
from numpyro.infer import MCMC

from blackro import MCLMC, NUTS, BlackJAXKernel

WINDOW = partial(blackjax.window_adaptation, blackjax.nuts)
IMM = jnp.ones(3) * 0.01


def standard_normal():
    numpyro.sample("x", dist.Normal(0, 1).expand([50]).to_event(1))


def funnel():
    v = numpyro.sample("v", dist.Normal(0, 3))
    numpyro.sample("w", dist.Normal(0, jnp.exp(v / 2)).expand([9]).to_event(1))


def gaussian_part(z, mean, cov):
    return multivariate_normal.logpdf(ravel_pytree(z)[0], mean, cov)


def elliptical_slice(f, mean, cov):
    return blackjax.elliptical_slice(
        lambda z: f(z) - gaussian_part(z, mean, cov), mean=mean, cov=cov
    )


def mgrad_gaussian(f, mean, cov, step_size):
    likelihood = lambda z: f(z) - gaussian_part(z, mean, cov)  # noqa: E731
    return blackjax.mgrad_gaussian(likelihood, covariance=cov, mean=mean, step_size=step_size)


def random_walk(key, z):
    keys = dict(zip(z, random.split(key, len(z)), strict=True))
    return {k: v + 0.08 * random.normal(keys[k], v.shape) for k, v in z.items()}


def independent_proposal(mean, cov):
    names = ("a", "b", "sigma")
    draw = lambda key: dict(  # noqa: E731
        zip(names, random.multivariate_normal(key, mean, cov), strict=True)
    )
    return dict(
        proposal_distribution=draw,
        proposal_logdensity_fn=lambda _, new: gaussian_part(new.position, mean, cov),
    )


GAUSS = dict(mean=jnp.array([1.0, 0.7, -0.7]), cov=jnp.eye(3) * 0.02)
WIDE = independent_proposal(
    jnp.array([1.007, 0.709, -0.662]), jnp.diag(jnp.array([0.052, 0.024, 0.072]) ** 2) * 2
)
SAMPLERS = {
    "hmc": dict(
        algorithm=blackjax.hmc, step_size=0.5, inverse_mass_matrix=IMM, num_integration_steps=5
    ),
    "mhmc": dict(
        algorithm=blackjax.mhmc, step_size=0.5, inverse_mass_matrix=IMM, num_integration_steps=5
    ),
    "dhmc": dict(algorithm=blackjax.dhmc, step_size=0.5, inverse_mass_matrix=IMM),
    "dmhmc": dict(algorithm=blackjax.dmhmc, step_size=0.5, inverse_mass_matrix=IMM),
    "rmhmc": dict(
        algorithm=blackjax.rmhmc, step_size=0.3, mass_matrix=IMM, num_integration_steps=8
    ),
    "ghmc": dict(
        algorithm=blackjax.ghmc,
        step_size=0.3,
        momentum_inverse_scale=jnp.ones(3) * 0.06,
        alpha=0.8,
        delta=0.4,
    ),
    "nuts": dict(algorithm=blackjax.nuts, step_size=0.5, inverse_mass_matrix=IMM),
    "mala": dict(algorithm=blackjax.mala, step_size=0.0003),
    "barker": dict(algorithm=blackjax.barker, step_size=0.1),
    "rmh": dict(algorithm=blackjax.rmh, proposal_generator=random_walk),
    "irmh": dict(algorithm=blackjax.irmh, **WIDE),
    "additive_step_random_walk": dict(
        algorithm=blackjax.additive_step_random_walk,
        random_step=blackjax.mcmc.random_walk.normal(jnp.eye(3) * 0.08),
    ),
    "slice_sampling": dict(algorithm=blackjax.slice_sampling, width=0.2),
    "coordinate_slice": dict(algorithm=blackjax.coordinate_slice, initial_widths=0.2),
    "gist_step_size": dict(
        algorithm=blackjax.gist_step_size,
        inverse_mass_matrix=IMM,
        initial_step_size=0.5,
        num_integration_steps=8,
    ),
    "gist_trajectory_length": dict(
        algorithm=blackjax.gist_trajectory_length, inverse_mass_matrix=IMM, step_size=0.5
    ),
    "mclmc": dict(algorithm=blackjax.mclmc, L=0.1, step_size=0.02),
    "adjusted_mclmc": dict(
        algorithm=blackjax.adjusted_mclmc, step_size=0.08, num_integration_steps=4
    ),
    "adjusted_mclmc_dynamic": dict(algorithm=blackjax.adjusted_mclmc_dynamic, step_size=0.08),
    "elliptical_slice": dict(algorithm=elliptical_slice, **GAUSS),
    "mgrad_gaussian": dict(algorithm=mgrad_gaussian, step_size=0.005, **GAUSS),
}


@pytest.mark.parametrize("name", SAMPLERS)
def test_every_sampler_recovers_the_posterior(name, data):
    kernel = BlackJAXKernel(regression, **SAMPLERS[name])
    start = jax.tree.map(lambda v: jnp.stack([v, v + 0.02]), NEAR_MODE)
    mcmc = run(kernel, *data, samples=20_000, chains=2, method="vectorized", init_params=start)
    assert_matches_reference(mcmc.get_samples())


ADAPTATIONS = {
    "window": WINDOW,
    "low_rank": partial(blackjax.window_adaptation_low_rank, blackjax.nuts),
    "staged": partial(blackjax.staged_adaptation, blackjax.nuts),
    "pathfinder": partial(blackjax.pathfinder_adaptation, blackjax.nuts),
}


@pytest.mark.parametrize("name", ADAPTATIONS)
def test_blackjax_adaptations_work_unchanged(name, data):
    mcmc = run(BlackJAXKernel(regression, blackjax.nuts, ADAPTATIONS[name]), *data, samples=4_000)
    assert_matches_reference(mcmc.get_samples())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("preset", [NUTS, MCLMC])
def test_presets_on_every_chain_method(preset, method, data):
    mcmc = run(preset(regression), *data, warmup=1_000, samples=2_000, chains=4, method=method)
    assert_matches_reference(mcmc.get_samples())


def test_callable_chain_method(data):
    mcmc = run(NUTS(regression), *data, samples=2_000, chains=2, method=jax.vmap)
    assert_matches_reference(mcmc.get_samples())


def test_num_warmup_is_the_adaptation_budget(data):
    seen = []

    def adaptation(logdensity_fn):
        inner = WINDOW(logdensity_fn)

        def spy(key, position, num_steps):
            seen.append(num_steps)
            return inner.run(key, position, num_steps=num_steps)

        return AdaptationAlgorithm(spy)

    mcmc = run(BlackJAXKernel(regression, blackjax.nuts, adaptation), *data, warmup=321, samples=5)
    assert seen == [321]
    assert int(mcmc.last_state.skip) == 0


def test_skipped_iterations_leave_the_state_alone(data):
    kernel = NUTS(regression)
    first = kernel.init(random.key(0), 100, None, data, {})
    second = kernel.sample(first, data, {})
    assert int(first.skip) == 100
    assert int(second.skip) == 99
    assert jax.tree.all(jax.tree.map(jnp.array_equal, first.state, second.state))


def test_without_adaptation_warmup_is_burn_in(data):
    kernel = BlackJAXKernel(regression, blackjax.slice_sampling, width=0.2)
    assert_matches_reference(run(kernel, *data, samples=5_000).get_samples())


def test_user_value_and_tuned_value_clash(data):
    kernel = BlackJAXKernel(regression, blackjax.nuts, WINDOW, step_size=1e-3)
    with pytest.raises(TypeError, match="multiple values for keyword argument 'step_size'"):
        run(kernel, *data, warmup=50, samples=5)


def test_numpyro_parameter_name_fails_at_construction():
    with pytest.raises(TypeError, match="target_accept_prob"):
        NUTS(regression, target_accept_prob=0.9)


def test_num_warmup_zero_needs_explicit_parameters(data):
    with pytest.raises(TypeError, match="step_size"):
        run(NUTS(regression), *data, warmup=0, samples=5)
    kernel = BlackJAXKernel(regression, blackjax.nuts, step_size=0.5, inverse_mass_matrix=IMM)
    mcmc = run(kernel, *data, warmup=0, samples=4_000, init_params=NEAR_MODE)
    assert_matches_reference(mcmc.get_samples())


def test_integrator_given_to_both_places():
    adaptation = partial(blackjax.window_adaptation, blackjax.nuts, integrator=yoshida)
    kernel = BlackJAXKernel(standard_normal, blackjax.nuts, adaptation, integrator=yoshida)
    draws = np.asarray(run(kernel).get_samples()["x"])
    assert len(np.unique(draws[:, 0])) > 900
    assert abs(draws.std() - 1) < 0.03


def test_tuned_values_differ_per_chain_and_static_ones_stay_on_the_kernel(data):
    kernel = NUTS(regression, max_num_doublings=6)
    mcmc = run(kernel, *data, chains=2, samples=100)
    assert set(mcmc.last_state.parameters) == {"step_size", "inverse_mass_matrix"}
    assert mcmc.last_state.parameters["step_size"].shape == (2,)
    assert kernel._static == {"max_num_doublings": 6}


@pytest.mark.parametrize("kind", ["int", "callable"])
def test_tuned_value_cannot_become_static(kind, data):
    def adaptation(logdensity_fn):
        def adapt(key, position, num_steps):
            inner = WINDOW(logdensity_fn)
            (state, parameters), info = inner.run(key, position, num_steps=num_steps)
            n = 5 / parameters["step_size"]
            extra = {"num_integration_steps": int(n)} if kind == "int" else {"hidden": lambda: n}
            return AdaptationResults(state, {**parameters, **extra}), info

        return AdaptationAlgorithm(adapt)

    def algorithm(logdensity_fn, step_size, inverse_mass_matrix, hidden):
        return blackjax.nuts(logdensity_fn, step_size * hidden(), inverse_mass_matrix)

    kernel = BlackJAXKernel(regression, algorithm, adaptation)
    errors = (jax.errors.ConcretizationTypeError, jax.errors.UnexpectedTracerError)
    with pytest.raises(errors):
        run(kernel, *data, warmup=50, samples=5, chains=2)


def test_numpyro_fields_and_exclusions(data):
    fields = ("~z.mu", "info.acceptance_rate", "parameters.step_size")
    mcmc = run(NUTS(regression), *data, samples=50, chains=2, extra_fields=fields)
    assert set(mcmc.get_samples()) == {"a", "b", "sigma"}
    extra = mcmc.get_extra_fields(group_by_chain=True)
    assert set(extra) == {"diverging", "info.acceptance_rate", "parameters.step_size"}
    assert all(v.shape == (2, 50) for v in extra.values())


def test_divergences_are_always_reported(data, capsys):
    kernel = BlackJAXKernel(funnel, blackjax.nuts, step_size=0.8, inverse_mass_matrix=jnp.ones(10))
    mcmc = run(kernel, samples=1_000, extra_fields=("info.is_divergent",))
    extra = mcmc.get_extra_fields()
    assert int(extra["diverging"].sum()) == int(extra["info.is_divergent"].sum()) > 0
    mcmc.print_summary()
    assert "Number of divergences" in capsys.readouterr().out
    slices = run(BlackJAXKernel(regression, blackjax.slice_sampling, width=0.2), *data, samples=50)
    assert not slices.get_extra_fields()["diverging"].any()


def test_arviz_reads_the_run(data):
    arviz = pytest.importorskip("arviz")
    tree = arviz.from_numpyro(run(NUTS(regression), *data, samples=50, chains=2))
    assert "diverging" in tree["sample_stats"].data_vars


def test_cross_chain_adaptation(data):
    def chees(logdensity_fn):
        inner = blackjax.chees_adaptation(logdensity_fn, 32)

        def adapt(key, position, num_steps):
            return inner.run(key, position, 0.1, optax.adam(0.02), num_steps)

        return AdaptationAlgorithm(adapt)

    kernel = BlackJAXKernel(regression, blackjax.dhmc, chees, cross_chain=True)
    mcmc = run(kernel, *data, warmup=1_000, samples=500, chains=32, method="vectorized")
    assert_matches_reference(mcmc.get_samples())
    with pytest.raises(ValueError, match="vectorized"):
        run(kernel, *data, chains=2, method="sequential")


def test_new_data_under_jit_model_args(data):
    x, y = data
    mcmc = run(NUTS(regression), x, y, jit_model_args=True)
    mcmc.run(random.key(0), x, y + 3)
    assert abs(float(mcmc.get_samples()["a"].mean()) - 4.0075) < 0.02


def test_continuation_does_not_adapt_again(data):
    calls = []

    def adaptation(logdensity_fn):
        calls.append(1)
        return WINDOW(logdensity_fn)

    mcmc = run(BlackJAXKernel(regression, blackjax.nuts, adaptation), *data)
    before = len(calls)
    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.key(1), *data)
    assert len(calls) == before
    assert_matches_reference(mcmc.get_samples())


def test_pickle_then_continue(data):
    mcmc = pickle.loads(pickle.dumps(run(NUTS(regression), *data)))  # noqa: S301
    mcmc.post_warmup_state = mcmc.last_state
    mcmc.run(random.key(1), *data)
    assert_matches_reference(mcmc.get_samples())


def test_thinning(data):
    assert run(NUTS(regression), *data, samples=100, thinning=5).get_samples()["a"].shape == (20,)


def test_discrete_latents_are_summed_out(mixture_rows):
    m = run(NUTS(mixture), mixture_rows).get_samples()["m"].mean(0)
    np.testing.assert_allclose(m, [-1.97, 1.98], atol=0.05)


def test_exact_samplers_reject_subsampling(many_rows):
    with pytest.raises(ValueError, match="subsampl"):
        run(NUTS(partial(normal_with_batch, batch=100)), many_rows, warmup=10, samples=5)


def test_sampler_without_a_position_is_rejected(data):
    orbital = dict(step_size=0.05, inverse_mass_matrix=jnp.ones(3), period=8)
    with pytest.raises(AttributeError, match="position"):
        run(BlackJAXKernel(regression, blackjax.orbital_hmc, **orbital), *data, samples=5)


def test_sampler_with_missing_sites_is_rejected(data):
    def only_a(logdensity_fn):
        fixed = {k: v for k, v in NEAR_MODE.items() if k != "a"}
        inner = blackjax.mala(lambda z: logdensity_fn({**z, **fixed}), 1e-3)
        return inner._replace(init=lambda z, key: inner.init({"a": z["a"]}))

    with pytest.raises(ValueError, match="one position per latent site"):
        run(BlackJAXKernel(regression, only_a), *data, samples=5)


def test_missing_site_is_an_error_when_mapping_back(data):
    kernel = NUTS(regression)
    kernel.init(random.key(0), 10, None, data, {})
    constrain = kernel.postprocess_fn(data, {})
    assert set(constrain(NEAR_MODE)) == {"a", "b", "sigma", "mu"}
    with pytest.raises(AssertionError):
        constrain({k: v for k, v in NEAR_MODE.items() if k != "sigma"})


def param_model(x, y=None):
    w = numpyro.param("w", lambda key: 0.3 * random.normal(key))
    a = numpyro.sample("a", dist.Normal(w, 2.0))
    b = numpyro.sample("b", dist.HalfNormal(2.0))
    sigma = numpyro.sample("sigma", dist.Exponential(1.0))
    numpyro.sample("obs", dist.Normal(a + w + b * x, sigma), obs=y)


def distinct_draws(mcmc):
    draws = np.asarray(mcmc.get_samples(group_by_chain=True)["a"])
    return [len(np.unique(chain)) for chain in draws]


def test_every_chain_and_run_uses_the_density_of_the_first_init(data):
    mcmc = run(NUTS(param_model), *data, warmup=300, samples=300, chains=3)
    assert min(distinct_draws(mcmc)) > 150
    mcmc.run(random.key(1), *data)
    assert min(distinct_draws(mcmc)) > 150


def test_a_later_run_reads_the_draws_through_its_own_supports():
    def bounded(upper, y):
        theta = numpyro.sample("theta", dist.Uniform(0.0, upper))
        numpyro.sample("obs", dist.Normal(theta, 1.0), obs=y)

    y = 8.0 + random.normal(random.key(0), (50,), "float32")
    mcmc = run(NUTS(bounded), 5.0, y, warmup=300, samples=500)
    assert float(mcmc.get_samples()["theta"].max()) <= 5.0
    mcmc.run(random.key(1), 20.0, y)
    assert abs(float(mcmc.get_samples()["theta"].mean() - y.mean())) < 0.1


def test_sequential_chains_share_one_compiled_adaptation(data):
    calls = []

    def adaptation(logdensity_fn):
        calls.append(1)
        return WINDOW(logdensity_fn)

    kernel = BlackJAXKernel(regression, blackjax.nuts, adaptation)
    mcmc = run(kernel, *data, warmup=100, samples=20, chains=3)
    assert len(calls) == 1
    step_sizes = np.asarray(mcmc.last_state.parameters["step_size"])
    assert len(np.unique(step_sizes)) == 3
    mcmc.run(random.key(1), *data)
    assert len(calls) == 2


def test_mclmc_reports_no_divergence_before_the_first_step(data):
    kernel = MCLMC(regression)
    assert not bool(kernel.init(random.key(0), 100, None, data, {}).diverging)
    mcmc = MCMC(MCLMC(regression), num_warmup=100, num_samples=50, progress_bar=False)
    mcmc.warmup(random.key(0), *data, collect_warmup=True)
    assert not mcmc.get_extra_fields()["diverging"].any()


def newton_model(y):
    def cond(carry):
        t, i = carry
        return (jnp.abs(t**3 + t - theta) > 1e-5) & (i < 50)

    def body(carry):
        t, i = carry
        return t - (t**3 + t - theta) / (3 * t**2 + 1), i + 1

    theta = numpyro.sample("theta", dist.Normal(0.0, 3.0))
    root = jax.lax.while_loop(cond, body, (jnp.zeros_like(theta), 0))[0]
    numpyro.sample("obs", dist.Normal(root, 0.5).expand([len(y)]), obs=y)


def test_gradient_free_sampler_on_a_model_without_reverse_mode():
    y = 1.0 + 0.5 * random.normal(random.key(0), (50,), "float32")
    with pytest.raises(ValueError, match="Reverse-mode differentiation does not work"):
        run(BlackJAXKernel(newton_model, blackjax.slice_sampling, width=0.5), y, samples=5)
    kernel = BlackJAXKernel(newton_model, blackjax.slice_sampling, width=0.5, validate_grad=False)
    theta = run(kernel, y, warmup=1_000, samples=10_000).get_samples()["theta"]
    assert abs(float(theta.mean()) - 2.197) < 0.05
    assert abs(float(theta.std()) - 0.302) < 0.03


def test_meads_adaptation_from_starts_near_the_posterior(data):
    chains = 32
    start = {
        name: value + 0.1 * random.normal(random.key(index), (chains,))
        for index, (name, value) in enumerate(NEAR_MODE.items())
    }
    meads = partial(blackjax.meads_adaptation, num_chains=chains)
    kernel = BlackJAXKernel(regression, blackjax.ghmc, meads, cross_chain=True)
    options = dict(warmup=1_000, samples=500, chains=chains, method="vectorized")
    mcmc = run(kernel, *data, init_params=start, **options)
    assert_matches_reference(mcmc.get_samples())
    assert not mcmc.get_extra_fields()["diverging"].any()


@pytest.mark.parametrize("chains", [1, 2])
def test_cross_chain_without_a_running_adaptation_needs_no_vectorized_chains(data, chains):
    kernel = BlackJAXKernel(regression, blackjax.mala, cross_chain=True, step_size=3e-4)
    mcmc = run(kernel, *data, warmup=0, samples=10, chains=chains)
    assert mcmc.get_samples()["a"].shape == (10 * chains,)


def test_cross_chain_with_a_running_adaptation_needs_vectorized_chains(data):
    kernel = BlackJAXKernel(regression, blackjax.nuts, WINDOW, cross_chain=True)
    with pytest.raises(ValueError, match="vectorized"):
        run(kernel, *data, warmup=50, samples=10)


def test_cross_chain_without_a_running_adaptation_is_per_chain(data):
    start = jax.tree.map(lambda v: jnp.stack([v, v + 0.02]), NEAR_MODE)
    options = dict(warmup=0, samples=50, chains=2, method="vectorized", init_params=start)
    draws = [
        run(
            BlackJAXKernel(regression, blackjax.mala, cross_chain=flag, step_size=3e-4),
            *data,
            **options,
        )
        for flag in (True, False)
    ]
    np.testing.assert_array_equal(draws[0].get_samples()["a"], draws[1].get_samples()["a"])


def test_a_saved_state_needs_the_kernel_that_made_it(data):
    kernel = NUTS(regression, max_num_doublings=6)
    state = run(kernel, *data, samples=10).last_state
    same = MCMC(kernel, num_warmup=0, num_samples=2_000, progress_bar=False)
    same.post_warmup_state = state
    same.run(random.key(1), *data)
    assert_matches_reference(same.get_samples())
    fresh = MCMC(NUTS(regression), num_warmup=0, num_samples=10, progress_bar=False)
    fresh.post_warmup_state = state
    with pytest.raises(TypeError, match="step_size"):
        fresh.run(random.key(1), *data)


def test_adjusted_mclmc_with_its_own_tuner(data):
    def steps(key, average):
        return jnp.ceil(2 * average * random.uniform(key)).astype(int)

    def adaptation(logdensity_fn):
        kernel = blackjax.adjusted_mclmc_dynamic.build_kernel(integration_steps_fn=steps)

        def adapt(key, position, num_steps):
            key_init, key_tune = random.split(key)
            state = blackjax.adjusted_mclmc_dynamic.init(position, logdensity_fn, key_init)
            state, tuned, spent = blackjax.adjusted_mclmc_find_L_and_step_size(
                kernel, logdensity_fn, 10 * num_steps // 3, state, key_tune, target=0.9
            )
            parameters = dict(
                step_size=tuned.step_size,
                inverse_mass_matrix=tuned.inverse_mass_matrix,
                integration_steps_params=(tuned.L / tuned.step_size,),
                integration_steps_fn=steps,
            )
            return AdaptationResults(state, parameters), spent

        return AdaptationAlgorithm(adapt)

    kernel = BlackJAXKernel(regression, blackjax.adjusted_mclmc_dynamic, adaptation)
    mcmc = run(kernel, *data, warmup=1_000, samples=5_000, chains=2, method="vectorized")
    assert_matches_reference(mcmc.get_samples())
