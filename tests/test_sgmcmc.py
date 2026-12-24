from functools import partial

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from conftest import METHODS, mixture, normal_with_batch, run
from jax import random
from numpyro.handlers import seed, trace

from blackro import BlackJAXKernel, keyed_minibatch, minibatch_model

NEAR = {"mu": jnp.array(1.45), "tau": jnp.array(-0.33)}
MINIBATCH = partial(normal_with_batch, batch=100)


def sgld(logdensity_fn, step_size):
    return keyed_minibatch(blackjax.sgld(jax.grad(logdensity_fn)), step_size=step_size)


def sghmc(logdensity_fn, step_size):
    return keyed_minibatch(blackjax.sghmc(jax.grad(logdensity_fn), alpha=0.1), step_size=step_size)


def sgnht(logdensity_fn, step_size):
    return keyed_minibatch(blackjax.sgnht(jax.grad(logdensity_fn)), step_size=step_size)


def csgld(logdensity_fn, step_size):
    partitions = dict(zeta=0.0, num_partitions=8, energy_gap=100, min_energy=5_000)
    algorithm = blackjax.csgld(logdensity_fn, jax.grad(logdensity_fn), **partitions)
    return keyed_minibatch(algorithm, step_size_diff=step_size, step_size_stoch=step_size)


@pytest.mark.parametrize("method", METHODS)
def test_subsampled_plate_picks_the_minibatch(method, many_rows):
    start = jax.tree.map(lambda v: jnp.stack([v, v]), NEAR)
    kernel = BlackJAXKernel(MINIBATCH, sgld, step_size=1e-5)
    options = dict(warmup=2_000, samples=20_000, chains=2, method=method, init_params=start)
    samples = run(kernel, many_rows, **options).get_samples()
    assert abs(float(samples["mu"].mean()) - 1.488) < 0.004
    assert abs(float(samples["tau"].mean()) - 0.708) < 0.004


@pytest.mark.parametrize("algorithm", [sghmc, sgnht, csgld])
def test_other_stochastic_gradient_samplers(algorithm, many_rows):
    kernel = BlackJAXKernel(MINIBATCH, algorithm, step_size=1e-5)
    samples = run(kernel, many_rows, warmup=5_000, samples=20_000, init_params=NEAR).get_samples()
    assert abs(float(samples["mu"].mean()) - 1.488) < 0.03


def test_randomized_likelihood_is_fresh_at_every_step(many_rows):
    def model(obs):
        mu = numpyro.sample("mu", dist.Normal(0.0, 2.0))
        rows = obs[random.randint(numpyro.prng_key(), (100,), 0, len(obs))]
        numpyro.factor("likelihood", len(obs) * dist.Normal(mu, 0.7).log_prob(rows).mean())

    kernel = BlackJAXKernel(model, sgld, step_size=1e-5)
    start = {"mu": jnp.array(1.45)}
    samples = run(kernel, many_rows, warmup=2_000, samples=20_000, init_params=start).get_samples()
    assert abs(float(samples["mu"].mean()) - 1.488) < 0.004


def test_minibatch_gradient_is_unbiased(many_rows):
    kernel = BlackJAXKernel(MINIBATCH, sgld, step_size=1e-5)
    run(kernel, many_rows, warmup=0, samples=1, init_params=NEAR)
    estimate = kernel._logdensity_fn((many_rows,), {})
    exact = BlackJAXKernel(normal_with_batch, blackjax.mala, step_size=1e-6)
    run(exact, many_rows, warmup=0, samples=1, init_params=NEAR)
    target = jax.grad(exact._logdensity_fn((many_rows,), {}))(NEAR)
    draws = jax.vmap(lambda key: jax.grad(estimate)(NEAR, key))(
        random.split(random.key(0), 20_000)
    )
    for name, value in target.items():
        error = float(draws[name].std()) / np.sqrt(20_000)
        assert abs(float(draws[name].mean() - value)) < 4 * error


def test_param_sites_keep_their_initial_value(data):
    def model(obs):
        w = numpyro.param("w", lambda key: random.normal(key))
        mu = numpyro.sample("mu", dist.Normal(w, 1.0))
        numpyro.sample("obs", dist.Normal(mu, 1.0).expand([len(obs)]), obs=obs)

    kernel = BlackJAXKernel(model, sgld, step_size=1e-3)
    run(kernel, data[1], warmup=0, samples=1)
    logdensity_fn, z = kernel._logdensity_fn((data[1],), {}), {"mu": jnp.array(0.3)}
    values = [float(logdensity_fn(z, random.key(i))) for i in range(4)]
    np.testing.assert_allclose(values, float(logdensity_fn(z)), rtol=1e-5)


def test_discrete_latents_are_rejected(mixture_rows):
    kernel = BlackJAXKernel(mixture, sgld, step_size=1e-5)
    with pytest.raises(ValueError, match="'c'"):
        run(kernel, mixture_rows, warmup=0, samples=5)


def test_latents_inside_a_subsampled_plate_are_rejected(data):
    def model(obs):
        mu = numpyro.sample("mu", dist.Normal(0, 5.0))
        with numpyro.plate("n", len(obs), subsample_size=20):
            t = numpyro.sample("t", dist.Normal(mu, 1.0))
            numpyro.sample("obs", dist.Normal(t, 0.5), obs=numpyro.subsample(obs, 0))

    with pytest.raises(ValueError, match="'t'"):
        run(BlackJAXKernel(model, sgld, step_size=1e-5), data[1], warmup=0, samples=5)


def test_the_minibatch_check_follows_the_arguments_of_each_run(data):
    def model(obs, batch=None):
        mu = numpyro.sample("mu", dist.Normal(0, 5.0))
        with numpyro.plate("n", len(obs), subsample_size=batch):
            t = numpyro.sample("t", dist.Normal(mu, 1.0))
            numpyro.sample("obs", dist.Normal(t, 0.5), obs=numpyro.subsample(obs, 0))

    mcmc = run(BlackJAXKernel(model, sgld, step_size=1e-5), data[1], warmup=0, samples=5)
    with pytest.raises(ValueError, match="'t'"):
        mcmc.run(random.key(1), data[1], batch=20)


def test_minibatch_model_is_a_function_of_the_trace(mixture_rows):
    def local(obs):
        with numpyro.plate("n", len(obs), subsample_size=20):
            t = numpyro.sample("t", dist.Normal(0.0, 1.0))
            numpyro.sample("obs", dist.Normal(t, 0.5), obs=numpyro.subsample(obs, 0))

    def traced(model):
        return trace(seed(model, random.key(0))).get_trace(mixture_rows)

    with pytest.raises(ValueError, match="'c'"):
        minibatch_model(mixture, traced(mixture))(mixture_rows)
    with pytest.raises(ValueError, match="'t'"):
        minibatch_model(local, traced(local))(mixture_rows)
    safe = minibatch_model(MINIBATCH, traced(MINIBATCH))
    assert {"mu", "tau", "obs"} <= set(trace(seed(safe, random.key(1))).get_trace(mixture_rows))
