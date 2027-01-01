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
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import mixture, normal_with_batch
from jax import random

from blackro import adaptive_tempered_smc, prior_and_likelihood
from blackro.util import mark_unconverged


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


def test_particles_outside_the_support_of_the_likelihood_stay_in_the_prior():
    def model(obs):
        theta = numpyro.sample("theta", dist.HalfNormal(2.0))
        numpyro.sample("obs", dist.Uniform(0, theta).expand([len(obs)]), obs=obs)

    obs = jnp.array([0.2, 0.9, 0.5])
    particles, logprior_fn, loglikelihood_fn, _ = prior_and_likelihood(
        random.key(102), model, 2_000, (obs,)
    )
    assert jnp.isfinite(jax.vmap(logprior_fn)(particles)).all()
    assert jnp.isinf(jax.vmap(loglikelihood_fn)(particles)).any()
    # Exact by quadrature over theta. Dropping those particles would give a larger evidence.
    result = adaptive_tempered_smc(model, num_particles=2_000).run(random.key(2), obs)
    assert abs(float(result.log_evidence) + 1.73) < 0.12


def test_prior_is_exact_with_many_observations():
    obs = 1 + random.normal(random.key(0), (100_000,), "float32")
    _, logprior_fn, _, _ = prior_and_likelihood(random.key(0), normal_with_batch, 1, (obs,))
    z = {"mu": jnp.array(0.3), "tau": jnp.array(-0.4)}
    expected = dist.Normal(0.0, 2.0).log_prob(0.3) + dist.Exponential(1.0).log_prob(jnp.exp(-0.4))
    # -0.4 is the log Jacobian of tau = exp(z).
    assert abs(float(logprior_fn(z) - (expected - 0.4))) < 1e-5


def test_a_masked_observed_site_is_likelihood():
    obs, mask = jnp.array([0.5, 100.0, -0.5]), jnp.array([True, False, True])

    def model():
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        numpyro.sample("obs", dist.Normal(mu, 1.0).mask(mask), obs=obs)

    _, _, loglikelihood_fn, _ = prior_and_likelihood(random.key(0), model, 10)
    expected = dist.Normal(0.3, 1.0).log_prob(obs[mask]).sum()
    assert loglikelihood_fn({"mu": jnp.array(0.3)}) == pytest.approx(float(expected), rel=1e-5)


def test_a_param_site_that_starts_from_a_function_has_one_value():
    def model():
        scale = numpyro.param("scale", lambda key: 1.0 + random.uniform(key))
        numpyro.deterministic("copy", scale)
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        numpyro.sample("obs", dist.Normal(mu, scale), obs=1.5)

    _, _, loglikelihood_fn, postprocess_fn = prior_and_likelihood(random.key(0), model, 10)
    z = {"mu": jnp.array(0.3)}
    expected = dist.Normal(0.3, postprocess_fn(z)["copy"]).log_prob(1.5)
    assert loglikelihood_fn(z) == pytest.approx(float(expected), rel=1e-5)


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


def improper(obs):
    mu = numpyro.sample("mu", dist.ImproperUniform(dist.constraints.real, (), ()))
    numpyro.sample("obs", dist.Normal(mu, 1.0).expand([len(obs)]), obs=obs)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (masked_distribution, r"masked \['mu'\]"),
        (masked_by_a_handler, r"masked \['mu'\]"),
        (masked_in_part, r"masked \['mu'\]"),
        (improper, "proper priors"),
        (mixture, r"discrete latent sites \['c'\]"),
    ],
)
def test_models_without_a_prior_density_to_sample_from_are_rejected(model, message):
    with pytest.raises(ValueError, match=message):
        prior_and_likelihood(random.key(0), model, 10, (jnp.zeros(3),))
