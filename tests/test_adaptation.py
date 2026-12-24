import blackjax
import jax.numpy as jnp
import pytest
from conftest import regression, run
from jax import random
from numpyro.infer.util import initialize_model

from blackro import MCLMC, mclmc_adaptation


@pytest.mark.parametrize("budget", [25, 100, 321, 1_000])
def test_mclmc_adaptation_spends_the_budget(budget, data):
    info = initialize_model(random.key(0), regression, model_args=data)
    adaptation = mclmc_adaptation(lambda z: -info.potential_fn(z))
    (_, parameters), spent = adaptation.run(random.key(1), info.param_info.z, budget)
    assert abs(int(spent) - budget) <= 2
    assert set(parameters) == {"L", "step_size", "inverse_mass_matrix"}


def test_collapsed_tuning_reports_every_step_as_failed(monkeypatch, data):
    tuner = blackjax.mclmc_find_L_and_step_size

    def collapsed(*args, **kwargs):
        state, tuned, spent = tuner(*args, **kwargs)
        return state, tuned._replace(step_size=jnp.zeros(())), spent

    monkeypatch.setattr(blackjax, "mclmc_find_L_and_step_size", collapsed)
    mcmc = run(MCLMC(regression), *data, warmup=100, samples=50)
    assert mcmc.get_extra_fields()["diverging"].all()


def test_upstream_tuner_still_spends_a_third(data):
    info = initialize_model(random.key(0), regression, model_args=data)
    logdensity_fn = lambda z: -info.potential_fn(z)  # noqa: E731
    state = blackjax.mclmc.init(info.param_info.z, logdensity_fn, random.key(0))
    kernel = blackjax.mclmc.build_kernel()
    _, _, spent = blackjax.mclmc_find_L_and_step_size(
        kernel, 3_000, state, random.key(1), logdensity_fn=logdensity_fn
    )
    assert int(spent) == 1_000
