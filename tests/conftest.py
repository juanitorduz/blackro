import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pytest
from jax import random
from numpyro.infer import MCMC

METHODS = ("sequential", "vectorized", "parallel")
REFERENCE = {"a": (1.0075, 0.0524), "b": (2.0323, 0.0483), "sigma": (0.5177, 0.0372)}
NEAR_MODE = {"a": jnp.array(1.0), "b": jnp.array(0.7), "sigma": jnp.array(-0.66)}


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
    numpyro.deterministic("tau_squared", tau**2)
    with numpyro.plate("n", len(obs), subsample_size=batch):
        numpyro.sample("obs", dist.Normal(mu, tau), obs=numpyro.subsample(obs, event_dim=0))


def mixture(obs):
    m = numpyro.sample("m", dist.Normal(jnp.array([-1.0, 1.0]), 2.0).to_event(1))
    with numpyro.plate("n", len(obs)):
        c = numpyro.sample("c", dist.Bernoulli(0.7), infer={"enumerate": "parallel"})
        numpyro.sample("obs", dist.Normal(m[c], 1.0), obs=obs)


def run(kernel, *args, warmup=500, samples=1_000, chains=1, method="sequential", seed=0, **kwargs):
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
    mcmc.run(random.key(seed), *args, **kwargs)
    return mcmc


def assert_matches_reference(samples, bias=0.25, spread=0.15):
    for name, (mean, sd) in REFERENCE.items():
        assert abs(float(samples[name].mean()) - mean) < bias * sd, name
        assert abs(float(samples[name].std()) / sd - 1) < spread, name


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
