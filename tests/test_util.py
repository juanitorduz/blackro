import blackjax
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import mixture, normal_with_batch
from jax import random

from blackro import adaptive_tempered_smc, prior_and_likelihood
from blackro.util import check_keywords, keywords, mark_unconverged


def test_keywords_reads_the_named_parameters_of_a_blackjax_function():
    assert keywords(blackjax.hmc.differentiable) == {
        "step_size": True,
        "inverse_mass_matrix": True,
        "num_integration_steps": True,
        "divergence_threshold": False,
        "integrator": False,
        "build_proposal": False,
    }
    laplace = keywords(blackjax.laplace_hmc.differentiable, skip=2)
    assert "theta_init" not in laplace
    assert "optimizer_kwargs" not in laplace


def test_check_keywords_names_the_entry_and_the_keyword():
    check_keywords("entry", ["a"], ["a", "b"], ["a"])
    with pytest.raises(TypeError, match=r"entry\(\) got unexpected keyword arguments \['c'\]"):
        check_keywords("entry", ["a", "c"], ["a", "b"])
    with pytest.raises(TypeError, match=r"entry\(\) needs the keyword arguments \['b'\]"):
        check_keywords("entry", ["a"], ["a", "b"], ["a", "b"])


@pytest.mark.parametrize(
    ("value", "mark"),
    [
        (jnp.ones(2), jnp.nan),
        (jnp.ones(2, "int32"), jnp.iinfo("int32").min),
        (jnp.ones(2, bool), False),
    ],
)
def test_a_mark_keeps_the_type_of_the_site(value, mark):
    marked = mark_unconverged(jnp.array(False), value)
    assert marked.dtype == value.dtype
    assert jnp.array_equal(marked, jnp.full(2, mark, value.dtype), equal_nan=True)
    assert jnp.array_equal(mark_unconverged(jnp.array(True), value), value)


def test_likelihood_with_hard_limits():
    def model(obs):
        theta = numpyro.sample("theta", dist.HalfNormal(2.0))
        numpyro.sample("obs", dist.Uniform(0, theta).expand([len(obs)]), obs=obs)

    obs = jnp.array([0.2, 0.9, 0.5])
    particles, logprior_fn, loglikelihood_fn, _ = prior_and_likelihood(
        random.key(102), model, 2_000, (obs,)
    )
    assert jnp.isfinite(jax.vmap(logprior_fn)(particles)).all()
    assert jnp.isinf(jax.vmap(loglikelihood_fn)(particles)).any()
    result = adaptive_tempered_smc(model, num_particles=2_000).run(random.key(2), obs)
    assert bool(result.converged)
    assert abs(float(result.log_evidence) + 1.73) < 0.12


def test_prior_is_exact_with_many_observations():
    obs = 1 + random.normal(random.key(0), (100_000,), "float32")
    _, logprior_fn, _, _ = prior_and_likelihood(random.key(0), normal_with_batch, 1, (obs,))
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

    _, _, loglikelihood_fn, _ = prior_and_likelihood(random.key(0), model, 10)
    expected = dist.Normal(0.3, 1.0).log_prob(obs[mask]).sum()
    assert loglikelihood_fn({"mu": jnp.array(0.3)}) == pytest.approx(float(expected), rel=1e-5)


def test_a_param_site_keeps_the_value_of_the_trace():
    obs = jnp.array([0.5, 1.5, -0.5, 2.0])

    def start(key):
        return jnp.exp(random.normal(key))

    def model():
        scale = numpyro.param("scale", start, constraint=dist.constraints.positive)
        numpyro.deterministic("doubled", 2 * scale)
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        numpyro.sample("obs", dist.Normal(mu, scale), obs=obs)

    _, _, loglikelihood_fn, postprocess_fn = prior_and_likelihood(random.key(0), model, 10)
    at_zero, at_one = (float(loglikelihood_fn({"mu": jnp.array(m)})) for m in (0.0, 1.0))
    scale = jnp.sqrt((jnp.sum((obs - 1.0) ** 2) - jnp.sum(obs**2)) / (2 * (at_zero - at_one)))
    assert at_zero == pytest.approx(float(dist.Normal(0.0, scale).log_prob(obs).sum()), rel=1e-4)
    sites = postprocess_fn({"mu": jnp.array(0.3)})
    assert float(sites["doubled"]) == pytest.approx(2 * float(scale), rel=1e-4)
    assert float(sites["mu"]) == pytest.approx(0.3)


def test_improper_priors_are_rejected():
    def model(obs):
        mu = numpyro.sample("mu", dist.ImproperUniform(dist.constraints.real, (), ()))
        numpyro.sample("obs", dist.Normal(mu, 1.0).expand([len(obs)]), obs=obs)

    with pytest.raises(ValueError, match="proper priors"):
        prior_and_likelihood(random.key(0), model, 10, (jnp.zeros(3),))
