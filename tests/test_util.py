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


def masked_distribution(obs):
    mu = numpyro.sample("mu", dist.Normal(0.0, 2.0).mask(False))
    numpyro.sample("obs", dist.Normal(mu, 1.0), obs=obs)


def masked_by_a_handler(obs):
    with numpyro.handlers.mask(mask=False):
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
    numpyro.sample("obs", dist.Normal(mu, 1.0), obs=obs)


def masked_in_part(obs):
    mask = jnp.array([True, False])
    mu = numpyro.sample("mu", dist.Normal(0.0, 2.0).expand([2]).mask(mask).to_event(1))
    numpyro.sample("obs", dist.Normal(jnp.sum(mu), 1.0), obs=obs)


@pytest.mark.parametrize("model", [masked_distribution, masked_by_a_handler, masked_in_part])
def test_masked_latent_sites_are_rejected(model):
    with pytest.raises(ValueError, match=r"masked \['mu'\]"):
        prior_and_likelihood(random.key(0), model, 10, (jnp.zeros(3),))


def test_a_masked_observed_site_is_likelihood():
    obs, mask = jnp.array([0.5, 100.0, -0.5]), jnp.array([True, False, True])

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        numpyro.sample("obs", dist.Normal(mu, 1.0).mask(mask), obs=obs)

    _, _, loglikelihood_fn = prior_and_likelihood(random.key(0), model, 10)
    expected = dist.Normal(0.3, 1.0).log_prob(obs[mask]).sum()
    assert loglikelihood_fn({"mu": jnp.array(0.3)}) == pytest.approx(float(expected), rel=1e-5)


def test_a_param_site_keeps_the_value_of_the_trace():
    obs = jnp.array([0.5, 1.5, -0.5, 2.0])

    def start(key):
        return jnp.exp(random.normal(key))

    def model():
        scale = numpyro.param("scale", start, constraint=dist.constraints.positive)
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        numpyro.sample("obs", dist.Normal(mu, scale), obs=obs)

    _, _, loglikelihood_fn = prior_and_likelihood(random.key(0), model, 10)
    at_zero, at_one = (float(loglikelihood_fn({"mu": jnp.array(m)})) for m in (0.0, 1.0))
    scale = jnp.sqrt((jnp.sum((obs - 1.0) ** 2) - jnp.sum(obs**2)) / (2 * (at_zero - at_one)))
    assert at_zero == pytest.approx(float(dist.Normal(0.0, scale).log_prob(obs).sum()), rel=1e-4)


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
