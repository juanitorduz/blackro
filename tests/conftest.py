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
import os

# Four devices on one CPU, for `chain_method="parallel"`. JAX reads this at import.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from jax import random
from numpyro.infer import MCMC

# Posterior mean and standard deviation of `regression` on `data`, from a long NumPyro NUTS run.
REFERENCE = {"a": (1.0075, 0.0524), "b": (2.0323, 0.0483), "sigma": (0.5177, 0.0372)}
# Unconstrained position near the mode of the same posterior.
NEAR_MODE = {"a": jnp.array(1.0), "b": jnp.array(0.7), "sigma": jnp.array(-0.66)}
# Log evidence of `normal_with_batch` on `few_rows`: `mu` in closed form, `tau` by quadrature.
LOG_EVIDENCE = -29.5415
# Largest error of a mean, in standard deviations, and largest relative error of a deviation.
BIAS, SPREAD = 0.25, 0.15


def regression(x, y=None):
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    b = numpyro.sample("b", dist.HalfNormal(2.0))
    sigma = numpyro.sample("sigma", dist.Exponential(1.0))
    mu = numpyro.deterministic("mu", a + b * x)
    with numpyro.plate("data", len(x)):
        numpyro.sample("obs", dist.Normal(mu, sigma), obs=y)


def normal_with_batch(obs, batch=None):
    mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
    tau = numpyro.sample("tau", dist.Exponential(1.0))
    with numpyro.plate("n", len(obs), subsample_size=batch):
        numpyro.sample("obs", dist.Normal(mu, tau), obs=numpyro.subsample(obs, event_dim=0))


def mixture(obs):
    m = numpyro.sample("m", dist.Normal(jnp.array([-1.0, 1.0]), 2.0).to_event(1))
    with numpyro.plate("n", len(obs)):
        c = numpyro.sample("c", dist.Bernoulli(0.7), infer={"enumerate": "parallel"})
        numpyro.sample("obs", dist.Normal(m[c], 1.0), obs=obs)


def run(kernel, *args, warmup=500, samples=1_000, chains=1, method="sequential", **kwargs):
    options = {k: kwargs.pop(k) for k in ("jit_model_args", "thinning") if k in kwargs}
    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=chains,
        chain_method=method,
        progress_bar=False,
        **options,
    )
    mcmc.run(random.key(0), *args, **kwargs)
    return mcmc


def moments(samples):
    return {name: (draws.mean(0), draws.std(0)) for name, draws in samples.items()}


def assert_matches(samples, reference=REFERENCE):
    for name, (mean, sd) in reference.items():
        assert jnp.max(jnp.abs(samples[name].mean(0) - mean) / sd) < BIAS, name
        assert jnp.max(jnp.abs(samples[name].std(0) / sd - 1)) < SPREAD, name


@pytest.fixture(scope="session")
def data():
    x = random.normal(random.key(1), (100,), "float32")
    return x, 1.0 + 2.0 * x + 0.5 * random.normal(random.key(2), (100,), "float32")


@pytest.fixture(scope="session")
def many_rows():
    return 1.5 + 0.7 * random.normal(random.key(5), (5_000,), "float32")


@pytest.fixture(scope="session")
def few_rows():
    return 1.5 + 0.7 * random.normal(random.key(5), (20,), "float32")


@pytest.fixture(scope="session")
def mixture_rows():
    left = random.normal(random.key(0), (600,), "float32") - 2.0
    return jnp.concatenate([left, random.normal(random.key(1), (1_400,), "float32") + 2.0])
