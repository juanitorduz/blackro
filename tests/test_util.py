import blackjax
import blackjax.smc.resampling as resampling
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from blackjax.ns import utils
from conftest import mixture, normal_with_batch, regression
from jax import random
from jax.scipy.special import logsumexp
from numpyro.infer.util import constrain_fn, initialize_model

from blackro import prior_and_likelihood

EXACT = -29.542  # quadrature on a 2,401 x 4,000 grid


def smc(particles, logprior_fn, loglikelihood_fn, seed):
    parameters = dict(
        step_size=jnp.array([0.1]),
        inverse_mass_matrix=jnp.ones((1, len(particles))) * 0.1,
        num_integration_steps=jnp.array([10]),
    )
    algorithm = blackjax.adaptive_tempered_smc(
        logprior_fn,
        loglikelihood_fn,
        blackjax.hmc.build_kernel(),
        blackjax.hmc.init,
        parameters,
        resampling.systematic,
        0.5,
        num_mcmc_steps=5,
    )
    state, step, log_evidence, i = algorithm.init(particles), jax.jit(algorithm.step), 0.0, 0
    while state.tempering_param < 1:
        state, info = step(random.fold_in(random.key(seed), i), state)
        log_evidence, i = log_evidence + float(info.log_likelihood_increment), i + 1
    return log_evidence, state.particles


def test_smc_evidence_and_posterior(few_rows):
    parts = prior_and_likelihood(random.key(102), normal_with_batch, 2_000, (few_rows,))
    log_evidence, particles = smc(*parts, seed=2)
    options = dict(return_deterministic=True, batch_ndims=1)
    samples = constrain_fn(normal_with_batch, (few_rows,), {}, particles, **options)
    assert abs(log_evidence - EXACT) < 0.15
    assert abs(float(samples["mu"].mean()) - 1.247) < 0.03
    assert set(samples) == {"mu", "tau", "tau_squared"}


def test_nested_sampling_evidence(few_rows):
    parts = prior_and_likelihood(random.key(1), normal_with_batch, 1_000, (few_rows,))
    algorithm = blackjax.nss(*parts[1:], num_inner_steps=10, num_delete=50)
    live, step, dead, i = algorithm.init(parts[0]), jax.jit(algorithm.step), [], 0
    while live.integrator.logZ_live - live.integrator.logZ > -3:
        live, info = step(random.fold_in(random.key(3), i), live)
        dead, i = [*dead, info], i + 1
    weights = utils.log_weights(random.key(4), utils.finalise(live, dead))
    assert abs(float(logsumexp(weights, axis=0).mean()) - EXACT) < 0.25


def test_likelihood_with_hard_limits():
    def model(obs):
        theta = numpyro.sample("theta", dist.HalfNormal(2.0))
        numpyro.sample("obs", dist.Uniform(0, theta).expand([len(obs)]), obs=obs)

    parts = prior_and_likelihood(random.key(102), model, 2_000, (jnp.array([0.2, 0.9, 0.5]),))
    particles, logprior_fn, loglikelihood_fn = parts
    assert jnp.isfinite(jax.vmap(logprior_fn)(particles)).all()
    assert jnp.isinf(jax.vmap(loglikelihood_fn)(particles)).any()
    assert abs(smc(*parts, seed=2)[0] + 1.73) < 0.12


def test_prior_is_exact_with_many_observations():
    obs = 1 + random.normal(random.key(0), (100_000,), "float32")
    _, logprior_fn, _ = prior_and_likelihood(random.key(0), normal_with_batch, 1, (obs,))
    z = {"mu": jnp.array(0.3), "tau": jnp.array(-0.4)}
    expected = dist.Normal(0.0, 2.0).log_prob(0.3) + dist.Exponential(1.0).log_prob(jnp.exp(-0.4))
    assert abs(float(logprior_fn(z) - (expected - 0.4))) < 1e-5


def test_discrete_latents_are_rejected(mixture_rows):
    with pytest.raises(ValueError, match="'c'"):
        prior_and_likelihood(random.key(0), mixture, 10, (mixture_rows,))


def test_improper_priors_are_rejected():
    def model(obs):
        mu = numpyro.sample("mu", dist.ImproperUniform(dist.constraints.real, (), ()))
        numpyro.sample("obs", dist.Normal(mu, 1.0).expand([len(obs)]), obs=obs)

    with pytest.raises(ValueError, match="proper priors"):
        prior_and_likelihood(random.key(0), model, 10, (jnp.zeros(3),))


def test_pathfinder_recipe_needs_no_blackro_code(data):
    info = initialize_model(random.key(0), regression, model_args=data)
    logdensity_fn = lambda z: -info.potential_fn(z)  # noqa: E731
    state, _ = blackjax.pathfinder.approximate(random.key(1), logdensity_fn, info.param_info.z)
    draws, _ = blackjax.pathfinder.sample(random.key(2), state, 4_000)
    samples = jax.vmap(info.postprocess_fn)(draws)
    assert abs(float(samples["b"].mean()) - 2.0323) < 0.03


def test_laplace_recipe():
    groups = 1.0 + 0.8 * random.normal(random.key(0), (30,), "float32")
    counts = random.poisson(random.key(1), jnp.exp(groups)).astype(float)

    def model(counts):
        mu = numpyro.sample("mu", dist.Normal(0, 2.0))
        tau = numpyro.sample("tau", dist.HalfNormal(1.0))
        with numpyro.plate("n", 30):
            t = numpyro.sample("t", dist.Normal(mu, tau))
            numpyro.sample("obs", dist.Poisson(jnp.exp(t)), obs=counts)

    info = initialize_model(random.key(0), model, model_args=(counts,))
    algorithm = blackjax.laplace_hmc(
        lambda t, z: -info.potential_fn({"t": t, **z}),
        theta_init=jnp.zeros(30),
        step_size=0.25,
        inverse_mass_matrix=jnp.ones(2) * 0.05,
        num_integration_steps=8,
        maxiter=100,
    )

    def step(state, key):
        state, _ = algorithm.step(key, state)
        return state, state.position

    state = algorithm.init({"mu": jnp.array(1.0), "tau": jnp.array(-0.3)})
    _, z = jax.lax.scan(step, state, random.split(random.key(2), 4_000))
    assert abs(float(z["mu"].mean()) - 1.265) < 0.04
    assert abs(float(jnp.exp(z["tau"]).mean()) - 0.748) < 0.04
