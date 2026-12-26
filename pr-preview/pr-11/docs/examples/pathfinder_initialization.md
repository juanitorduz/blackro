# Pathfinder initialization for NUTS with BlackRo

NUTS spends its warmup on two tasks. It moves from a random start to the region where the posterior has its mass, and it tunes its step size and its **metric**. The metric is the matrix that rescales the parameters, so that the sampler takes steps of the right size in every direction. BlackJAX calls it the inverse mass matrix.

Pathfinder ([Zhang et al., 2022](https://arxiv.org/abs/2108.03782)) is a variational method that can do a part of both tasks before the first step of NUTS. It finds a normal distribution near the posterior with an optimizer, and we call this distribution the **Pathfinder fit**. A point of the fit is a start for a chain, and its covariance is a metric. A **Pathfinder initialization** gives one of them or both to NUTS.

[BlackRo](https://github.com/juanitorduz/blackro) has two ways to do this for a [NumPyro](https://num.pyro.ai/) model:

- **The Pathfinder adaptation** of BlackJAX takes the start and the metric from Pathfinder. It is one argument of [`blackro.nuts`](../../reference/mcmc.nuts.md): `adaptation=partial(blackjax.pathfinder_adaptation, blackjax.nuts)`.
- **The Pathfinder start** takes only the start from [`blackro.pathfinder`](../../reference/vi.pathfinder.md), as `init_params` of `MCMC.run`. The default adaptation of [blackro.nuts](../../reference/mcmc.nuts.md#blackro.mcmc.nuts) then tunes the metric.

In this notebook we fit a regression with correlated covariates and measure what the two ways change. We first compare them with the default of [blackro.nuts](../../reference/mcmc.nuts.md#blackro.mcmc.nuts) for a warmup of only $`50`$ steps. We then change the warmup budget from $`50`$ to $`1{,}000`$ steps. At the end we fit the same model in other units, where the Pathfinder fit is poor. The notebook [Getting started](getting_started.md) introduces the kernels of BlackRo, and [Spline regression](spline_regression.md) uses Pathfinder as an approximation of the posterior.

## Prepare notebook

All randomness comes from one key, `rng_key`, which we split before every use. Every fit below runs its chains in one vectorized program, so this notebook does not need `numpyro.set_host_device_count`.

``` python
import warnings

# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")

from functools import partial

import arviz as az
import blackjax
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import xarray as xr
from jax import random
from numpyro.infer import MCMC

import blackro

az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"

%load_ext autoreload
%autoreload 2
%config InlineBackend.figure_format = "retina"

rng_key = random.key(seed=42)
```

## Data

We simulate $`n = 500`$ observations with $`K = 30`$ covariates. The covariates share one common factor $`f_i`$:

``` math
x_{ik} = \sqrt{\rho} \, f_i + \sqrt{1 - \rho} \, e_{ik}
```

Here $`x_{ik}`$ is covariate $`k`$ of observation $`i`$, and $`f_i`$ and $`e_{ik}`$ are independent standard normal draws. The number $`\rho = 0.9`$ is the correlation of every pair of covariates. Covariates of this kind are common: several measurements of one quantity move together. We standardize every covariate. The true coefficients are standard normal draws, and the intercept and the noise scale are both $`1.0`$.

``` python
n_obs = 500
num_covariates = 30
rho = 0.9
a_true = 1.0
sigma_true = 1.0

rng_key, rng_subkey_factor, rng_subkey_x, rng_subkey_beta, rng_subkey_noise = random.split(
    rng_key, 5
)

# Common factor, (n_obs, 1)
factor = random.normal(rng_subkey_factor, (n_obs, 1))

# Standardized covariates, (n_obs, num_covariates)
x = jnp.sqrt(rho) * factor + jnp.sqrt(1 - rho) * random.normal(
    rng_subkey_x, (n_obs, num_covariates)
)
x = (x - x.mean(axis=0)) / x.std(axis=0)

# True coefficients, (num_covariates,)
beta_true = random.normal(rng_subkey_beta, (num_covariates,))

# Outcome, (n_obs,)
y = a_true + x @ beta_true + sigma_true * random.normal(rng_subkey_noise, (n_obs,))
```

## Model

The model is a linear regression with a normal likelihood. For observation $`i`$, with covariates $`x_{i1}, \dots, x_{iK}`$ and outcome $`y_i`$:

``` math
\begin{align*}
\mu_i &= a + \sum_{k=1}^{K} \beta_k \, x_{ik} \\
y_i &\sim \text{Normal}(\mu_i, \sigma)
\end{align*}
```

Here $`a`$ is the intercept, $`\beta_k`$ is the coefficient of covariate $`k`$, $`\mu_i`$ is the mean of observation $`i`$ and $`\sigma`$ is the noise scale. The priors are:

``` math
a \sim \text{Normal}(0, 5)
```

``` math
\beta_k \sim \text{Normal}(0, 5)
```

``` math
\sigma \sim \text{HalfNormal}(5)
```

The covariates have unit scale, so $`\beta_k`$ is the change of $`y`$ for one standard deviation of covariate $`k`$. The true values of all parameters are of order one, so a prior scale of $`5`$ is wide and does not favor one value.

The posterior of this model has a shape that is hard for NUTS. Every covariate is almost a copy of the common factor, so the mean is close to $`\mu_i \approx a + f_i \sum_k \beta_k`$. The data therefore determine the sum of the coefficients well and each single coefficient badly. The posterior is narrow in the direction of the sum and wide in the other directions.

The model function takes the prior scale as an argument, because the last experiment of the notebook needs another one.

``` python
def model(x: jax.Array, y: jax.Array | None = None, prior_scale: float = 5.0) -> None:
    """Linear regression with a normal likelihood.

    Parameters
    ----------
    x
        Covariates, shape `(n_obs, num_covariates)`.
    y
        Outcome, shape `(n_obs,)`, or `None` to sample it.
    prior_scale
        Scale of the three priors.
    """
    n_obs, num_covariates = x.shape
    a = numpyro.sample("a", dist.Normal(0, prior_scale))
    sigma = numpyro.sample("sigma", dist.HalfNormal(prior_scale))

    with numpyro.plate("covariate_id", num_covariates):
        beta = numpyro.sample("beta", dist.Normal(0, prior_scale))

    with numpyro.plate("obs_id", n_obs):
        numpyro.sample("obs", dist.Normal(a + x @ beta, sigma), obs=y)
```

## NUTS with a short warmup

We start with the default of [`blackro.nuts`](../../reference/mcmc.nuts.md): a random start and BlackJAX's window adaptation, which tunes the step size and the metric with the draws of the warmup. `num_warmup` of `MCMC` is the budget of this adaptation. By default the metric is diagonal, with one scale per parameter. A diagonal metric cannot describe a posterior that is narrow along the sum of the coefficients.

The other example notebooks use $`1{,}000`$ warmup steps. Here we give the adaptation $`50`$ steps. BlackJAX then tunes the step size for $`7`$ steps, estimates the metric in one window of $`38`$ steps, and tunes the step size again for $`5`$ steps. A warmup this short is of interest in two cases: when one gradient of the log density is expensive, and when many chains run for a few draws each. We take the second case: $`16`$ chains with $`250`$ draws each, which is $`4{,}000`$ draws per fit.

The helper `fit` runs a kernel and converts the result to an ArviZ tree. It asks for the extra field [num_steps](../../reference/blackro.mcmc.KernelState.num_steps.md), the number of **leapfrog steps** of every draw. NUTS simulates a trajectory for each draw, and one leapfrog step of the trajectory costs one gradient of the log density. So the leapfrog steps per draw are the cost of a draw.

``` python
num_chains = 16


def fit(
    rng_key: jax.Array,
    kernel: blackro.BlackJAXKernel,
    y: jax.Array,
    num_warmup: int,
    init_params: dict[str, jax.Array] | None = None,
) -> xr.DataTree:
    """Run NUTS on the covariates `x` and an outcome, and convert the fit to ArviZ."""
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=250,
        num_chains=num_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.run(rng_key, x, y, init_params=init_params, extra_fields=("num_steps",))
    return az.from_numpyro(mcmc, dims={"beta": ["covariate_id"]})


rng_key, rng_subkey = random.split(rng_key)
default_idata = fit(rng_subkey, blackro.nuts(model), y, num_warmup=50)
```

## The Pathfinder adaptation

Pathfinder follows an optimizer (L-BFGS) from a random start toward the mode of the posterior. Every point of the path gives a normal distribution, whose covariance comes from the curvature that the optimizer has seen so far. Pathfinder keeps the point with the highest evidence lower bound (ELBO): the point whose normal distribution is closest to the posterior. We call it the best point of the path, and its normal distribution is the Pathfinder fit.

`blackjax.pathfinder_adaptation` prepares a chain with this fit in four steps:

1.  It runs Pathfinder from the random start of the chain.
2.  It takes the covariance of the Pathfinder fit as the metric. This metric is dense: it has the correlations between the parameters, which a diagonal metric does not have.
3.  It draws the first position of the chain from the Pathfinder fit.
4.  It spends the `num_warmup` steps on the step size. The metric does not change again.

A BlackRo entry takes a BlackJAX adaptation as a function of the log density, so `functools.partial` with the sampler is all that we need. BlackRo runs the adaptation once per chain. Every chain therefore has its own Pathfinder path, its own start and its own metric.

The budget is the same $`50`$ steps, and the run of Pathfinder comes on top of it. BlackJAX runs Pathfinder with its default settings. The optimizer takes at most $`30`$ iterations, and every point of the path costs $`200`$ evaluations of the log density for the ELBO.

``` python
pathfinder_adaptation = partial(blackjax.pathfinder_adaptation, blackjax.nuts)

rng_key, rng_subkey = random.split(rng_key)
adaptation_idata = fit(
    rng_subkey, blackro.nuts(model, adaptation=pathfinder_adaptation), y, num_warmup=50
)
```

## The Pathfinder start

The second way keeps the window adaptation and takes only the start from Pathfinder. [`blackro.pathfinder`](../../reference/vi.pathfinder.md) runs Pathfinder on the model, with the same default settings. Its `run` method is a JAX function, so `jax.vmap` runs one path per chain.

The result holds BlackJAX's state of every path. The field `position` of the state is the best point of the path on the unconstrained space, where $`\sigma`$ is on the log scale. It has one entry per site of the model, with one leading axis for the chains. This is the form that `init_params` of `MCMC.run` takes.

The two ways do not start a chain at the same point. The Pathfinder adaptation starts it at a draw from the Pathfinder fit, and here it starts at the best point of the path.

``` python
def pathfinder_paths(rng_key: jax.Array, pathfinder: blackro.VI, y: jax.Array) -> blackro.VIResult:
    """Run one Pathfinder path per chain on the covariates `x` and an outcome."""
    keys = random.split(rng_key, num_chains)
    return jax.jit(jax.vmap(pathfinder.run, in_axes=(0, None, None)))(keys, x, y)


rng_key, rng_subkey_pathfinder, rng_subkey = random.split(rng_key, 3)
paths = pathfinder_paths(rng_subkey_pathfinder, blackro.pathfinder(model), y)

start_idata = fit(
    rng_subkey,
    blackro.nuts(model),
    y,
    num_warmup=50,
    # One unconstrained position per chain: (num_chains,) for `a`, (num_chains, 30) for `beta`
    init_params=paths.state.position,
)
```

## Comparison at 50 warmup steps

The next figure compares the three fits chain by chain. Every point is one of the $`16`$ chains of a fit, at its average number of leapfrog steps per draw. A cross marks a chain with **divergent transitions**, which are steps where the simulation of NUTS failed. The dotted line marks the longest trajectory of NUTS. NUTS doubles a trajectory at most $`10`$ times, so the longest one has $`2^{10} - 1 = 1{,}023`$ leapfrog steps. The legend gives these numbers for each fit:

- the number of chains with divergent transitions
- the median of the leapfrog steps per draw over the chains, with the smallest and the largest chain in parentheses
- the largest $`\hat{R}`$ over the parameters, which compares the chains: a value close to $`1`$ means that they agree
- the smallest bulk effective sample size (ESS) over the parameters, which is the number of independent draws with the same information about the center of the posterior

``` python
def steps_per_draw(idata: xr.DataTree) -> xr.DataArray:
    """Average the leapfrog steps per draw of every chain."""
    return idata["sample_stats"]["n_steps"].mean("draw")


def has_divergences(idata: xr.DataTree) -> xr.DataArray:
    """Flag the chains with at least one divergent transition."""
    return idata["sample_stats"]["diverging"].sum("draw") > 0


def diagnostics(idata: xr.DataTree) -> str:
    """Summarize the convergence and the cost of a fit in three lines."""
    stats = az.summary(idata, kind="diagnostics", round_to="none")
    steps = steps_per_draw(idata)
    return (
        f"{int(has_divergences(idata).sum())} of {num_chains} chains with divergences\n"
        f"median {float(steps.median()):,.1f} steps per draw "
        f"({float(steps.min()):,.1f} to {float(steps.max()):,.1f})\n"
        f"largest r_hat {stats['r_hat'].max():.3f}, smallest bulk ESS {stats['ess_bulk'].min():,.0f}"
    )


def plot_chains(idatas: dict[str, xr.DataTree], title: str) -> None:
    """Plot the leapfrog steps per draw of every chain, with one row per fit."""
    # Vertical offsets that separate the chains of a row, (num_chains,)
    offsets = np.linspace(-0.25, 0.25, num_chains)

    _, ax = plt.subplots(figsize=(12, 6))

    for row, (name, idata) in enumerate(idatas.items()):
        steps = steps_per_draw(idata).to_numpy()
        diverging = has_divergences(idata).to_numpy()
        ax.scatter(
            steps[~diverging],
            row + offsets[~diverging],
            color=f"C{row}",
            alpha=0.7,
            label=f"{name}\n{diagnostics(idata)}",
        )
        ax.scatter(steps[diverging], row + offsets[diverging], color=f"C{row}", marker="x", s=80)

    ax.scatter([], [], color="black", marker="x", s=80, label="chain with divergences")
    ax.axvline(
        1_023, color="black", linestyle=":", label="longest trajectory of NUTS: 1,023 steps"
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), labelspacing=1.2)
    ax.set(
        xscale="log",
        xlim=(5, 1_500),
        xticks=[10, 30, 100, 300, 1_000],
        xticklabels=["10", "30", "100", "300", "1,000"],
        xlabel="leapfrog steps per draw of a chain",
        yticks=range(len(idatas)),
        yticklabels=list(idatas),
    )
    ax.minorticks_off()
    ax.invert_yaxis()
    ax.set_title(title, fontweight="bold")


plot_chains(
    {
        "Default": default_idata,
        "Pathfinder adaptation": adaptation_idata,
        "Pathfinder start": start_idata,
    },
    title="NUTS after 50 warmup steps: every point is one chain",
)
```

![](pathfinder_initialization_files/figure-html/_src-pathfinder_initialization-cell-8-output-1.png)

The Pathfinder adaptation makes a draw about three times cheaper than the default. Its median chain needs $`30.9`$ leapfrog steps per draw, and the median chain of the default needs $`89.7`$. Three more results are in the figure:

- The metric gives this gain, and the start does not. The Pathfinder start has the start of Pathfinder and the metric of the window adaptation. Its median chain needs $`122.0`$ leapfrog steps per draw, more than the $`89.7`$ of the default.
- The divergences do not separate the fits. One of the $`16`$ chains of the default has divergent transitions, and no chain of the two other fits has one.
- The chains of the Pathfinder adaptation do not all gain the same: they need between $`12.4`$ and $`65.3`$ leapfrog steps per draw. Every chain has its own Pathfinder fit, and these fits are not equally good.

The largest $`\hat{R}`$ is at most $`1.010`$ in the three fits, and the smallest bulk ESS is between $`3{,}400`$ and $`4{,}851`$ for $`4{,}000`$ draws. So the chains of each fit agree with each other, and the fits differ in the cost of a draw.

## The warmup budget

The comparison above is for one budget. We now repeat it for budgets of $`50`$, $`100`$, $`200`$ and $`1{,}000`$ steps. The Pathfinder start gave no gain, so a third adaptation takes its place: the window adaptation with a dense metric (`is_mass_matrix_diagonal=False`). It learns the correlations of the parameters from the draws of the warmup, where the Pathfinder adaptation takes them from the path of the optimizer.

We measure each fit with its **sampling efficiency**: the smallest bulk ESS over the parameters per $`1{,}000`$ gradients of the sampling phase. The gradients of the warmup are not in this number, because the kernel does not return the report of the adaptation. The warmup of all three adaptations has `num_warmup` steps of NUTS, and the Pathfinder adaptation has the run of Pathfinder in addition.

``` python
adaptations = {
    "Default": {},
    "Pathfinder adaptation": {"adaptation": pathfinder_adaptation},
    "Dense window adaptation": {"is_mass_matrix_diagonal": False},
}
budgets = [50, 100, 200, 1_000]

# The two fits from above, and one new fit for every other adaptation and budget
budget_idatas = {("Default", 50): default_idata, ("Pathfinder adaptation", 50): adaptation_idata}

for name, options in adaptations.items():
    for num_warmup in budgets:
        if (name, num_warmup) not in budget_idatas:
            rng_key, rng_subkey = random.split(rng_key)
            budget_idatas[name, num_warmup] = fit(
                rng_subkey, blackro.nuts(model, **options), y, num_warmup=num_warmup
            )
```

Before we compare the efficiency, we check that the Pathfinder adaptation with $`50`$ warmup steps gives the right posterior. The reference is the default with $`1{,}000`$ warmup steps. The cell asserts that the posterior means of the two fits differ by less than $`0.1`$ posterior standard deviations of the reference.

``` python
sample_dims = ["chain", "draw"]
reference = budget_idatas["Default", 1_000]["posterior"].to_dataset()
shift = (
    adaptation_idata["posterior"].to_dataset().mean(sample_dims) - reference.mean(sample_dims)
) / reference.std(sample_dims)

# Largest shift of a posterior mean, in posterior standard deviations
assert float(abs(shift).to_dataarray().max()) < 0.1
```

The next figure shows the sampling efficiency of the three adaptations against the warmup budget, on logarithmic axes. The legend gives the values of each adaptation in the order of the budgets, and a cross marks a fit with divergent transitions.

``` python
def efficiency(idata: xr.DataTree) -> float:
    """Compute the smallest bulk ESS per 1,000 gradients of the sampling phase."""
    stats = az.summary(idata, kind="diagnostics", round_to="none")
    return 1_000 * float(stats["ess_bulk"].min()) / float(idata["sample_stats"]["n_steps"].sum())


fig, ax = plt.subplots(figsize=(12, 6))

for name in adaptations:
    idatas = [budget_idatas[name, num_warmup] for num_warmup in budgets]
    values = np.array([efficiency(idata) for idata in idatas])
    diverging = np.array([bool(has_divergences(idata).any()) for idata in idatas])
    label = f"{name}\n" + ", ".join(f"{value:.1f}" for value in values)
    ax.plot(budgets, values, marker="o", label=label)
    ax.scatter(
        np.array(budgets)[diverging], values[diverging], color="black", marker="x", s=150, zorder=3
    )

ax.scatter([], [], color="black", marker="x", s=150, label="fit with divergences")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), labelspacing=1.2)
ax.set(
    xscale="log",
    yscale="log",
    xticks=budgets,
    xticklabels=[f"{num_warmup:,}" for num_warmup in budgets],
    xlabel="warmup steps",
    ylabel="smallest bulk ESS per 1,000 gradients",
)
ax.minorticks_off()
ax.set_title("Sampling efficiency of NUTS against the warmup budget", fontweight="bold");
```

![](pathfinder_initialization_files/figure-html/_src-pathfinder_initialization-cell-11-output-1.png)

The best adaptation depends on the budget:

- With $`50`$ warmup steps the Pathfinder adaptation is far ahead. Its efficiency is $`32.4`$, the default has $`8.9`$ and the dense window adaptation has $`1.8`$. The window adaptation has only $`38`$ draws for the metric, and a dense metric of $`32`$ parameters has $`528`$ values to estimate.
- The Pathfinder adaptation changes little with the budget, because the warmup only tunes its step size: its efficiency is between $`32.4`$ and $`49.1`$.
- The dense window adaptation passes the Pathfinder adaptation between $`100`$ and $`200`$ warmup steps. It has $`33.3`$ against $`38.1`$ with $`100`$ warmup steps, and $`43.5`$ against $`35.7`$ with $`200`$. With $`1{,}000`$ warmup steps it is far ahead, with $`205.8`$ against $`49.1`$. Pathfinder stops after at most $`30`$ iterations of the optimizer, and the window adaptation keeps learning from more draws.
- The default is behind the Pathfinder adaptation at every budget. With $`1{,}000`$ warmup steps it reaches $`19.7`$, which is less than the Pathfinder adaptation has with $`50`$. The default with $`50`$ warmup steps is also the only fit with divergent transitions.

So the Pathfinder adaptation is the best of the three up to about $`100`$ warmup steps. Above that, the dense window adaptation finds a better metric for this model.

## A poor Pathfinder fit

The Pathfinder adaptation never changes the metric after the Pathfinder fit, so it depends on a good fit. The optimizer does not always give one. To show this we change the units of the outcome. We multiply it by $`1{,}000`$, as for a weight in grams in the place of kilograms, and we multiply the prior scale by $`1{,}000`$ as well. This is the same model, and the posterior is the same up to this factor.

We repeat the three fits of *Comparison at 50 warmup steps* on this outcome. We use $`200`$ warmup steps, so that a short warmup is not the cause of a failure. The next figure has the form of the first one. Its title compares the best points of the Pathfinder paths with the posterior means of the default fit, for the noise scale $`\sigma`$ and for the intercept $`a`$.

``` python
y_scaled = 1_000 * y
scaled_model = partial(model, prior_scale=5_000.0)

rng_key, rng_subkey_pathfinder, *rng_subkeys = random.split(rng_key, 5)
scaled_paths = pathfinder_paths(rng_subkey_pathfinder, blackro.pathfinder(scaled_model), y_scaled)

scaled_idatas = {
    "Default": fit(rng_subkeys[0], blackro.nuts(scaled_model), y_scaled, num_warmup=200),
    "Pathfinder adaptation": fit(
        rng_subkeys[1],
        blackro.nuts(scaled_model, adaptation=pathfinder_adaptation),
        y_scaled,
        num_warmup=200,
    ),
    "Pathfinder start": fit(
        rng_subkeys[2],
        blackro.nuts(scaled_model),
        y_scaled,
        num_warmup=200,
        init_params=scaled_paths.state.position,
    ),
}

# Best point of every path, (num_chains,); the noise scale is on the log scale there
path_sigma = jnp.exp(scaled_paths.state.position["sigma"])
path_a = scaled_paths.state.position["a"]
posterior_mean = scaled_idatas["Default"]["posterior"].to_dataset().mean()

plot_chains(
    scaled_idatas,
    title="The outcome times 1,000, after 200 warmup steps\n"
    f"noise scale: {float(path_sigma.min()):,.0f} to {float(path_sigma.max()):,.0f} "
    f"in the Pathfinder paths, {float(posterior_mean['sigma']):,.0f} in the posterior\n"
    f"intercept: {float(path_a.min()):.1f} to {float(path_a.max()):.1f} "
    f"in the Pathfinder paths, {float(posterior_mean['a']):,.0f} in the posterior",
)
```

![](pathfinder_initialization_files/figure-html/_src-pathfinder_initialization-cell-12-output-1.png)

The Pathfinder adaptation fails for this outcome. Every chain simulates the longest trajectory of $`1{,}023`$ leapfrog steps for its draws, the largest $`\hat{R}`$ is $`2.219`$, and the smallest bulk ESS is $`21`$ for $`4{,}000`$ draws. The chains have not found the posterior. No chain has a divergent transition, so the divergences do not show this failure. The leapfrog steps per draw and $`\hat{R}`$ show it.

The cause is the Pathfinder fit. The kernel does not return the fit of the adaptation, so we read the paths of [blackro.pathfinder](../../reference/vi.pathfinder.md#blackro.vi.pathfinder), which have the same settings:

- The best points have a noise scale between $`2{,}696`$ and $`2{,}738`$, and the posterior mean is $`1{,}075`$.
- The best points have an intercept between $`-1.8`$ and $`1.9`$, and the posterior mean is $`1{,}010`$.

NumPyro draws the random start of every unconstrained parameter between $`-2`$ and $`2`$. So the intercept of a path is still where its random start put it, and the noise scale has grown until the noise explains the whole outcome. The optimizer ends there: after at most $`30`$ iterations, or earlier when the log density changes little from one iteration to the next. The Pathfinder fit at such a point is a poor approximation of the posterior. The adaptation keeps its covariance as the metric, and $`200`$ steps for the step size cannot repair a metric.

The Pathfinder start begins at points of this kind, and it stays close to the default. Its median chain needs $`65.2`$ leapfrog steps per draw, and the median chain of the default needs $`63.0`$. No chain of the two fits has a divergent transition. The window adaptation moves the chains to the posterior and learns the metric there. So a poor start costs little, and a poor metric costs the whole fit.

The first part of the notebook holds the remedy for the Pathfinder adaptation: the same data in units of order one give a Pathfinder fit that works.

## Discussion

For this regression we measured four effects of the two ways to start NUTS from a Pathfinder fit:

- With $`50`$ warmup steps the Pathfinder adaptation makes a draw about three times cheaper than the default: $`30.9`$ against $`89.7`$ leapfrog steps for the median chain.
- The metric gives this gain. The start alone does not make a draw cheaper.
- Per gradient of the sampling phase, the Pathfinder adaptation is ahead of the dense window adaptation only up to about $`100`$ warmup steps, and the run of Pathfinder is an extra cost of the warmup. It is ahead of the default at every budget.
- A poor Pathfinder fit breaks the Pathfinder adaptation without a divergence. It does not break the Pathfinder start.

Three rules follow for another model:

- Use the Pathfinder adaptation when the warmup must be short and the parameters are correlated. With a long warmup, `is_mass_matrix_diagonal=False` gives a better metric.
- Give the model data in units of order one. After the fit, check the leapfrog steps per draw and $`\hat{R}`$: steps near $`1{,}023`$ and a large $`\hat{R}`$ mean that the adaptation failed.
- When the Pathfinder fit can be poor, take only the start from it.

The Pathfinder adaptation has two more limits. Its metric is dense, so a model with $`d`$ parameters needs $`d (d + 1) / 2`$ values for it. BlackJAX also gives the adaptation options for several paths and for chains that share one metric (`n_paths` and `num_chains`). Their results do not have the form that the kernel of BlackRo takes, and `MCMC.run` raises an error for them.

These results are for one simulated data set and a posterior with $`32`$ parameters that is close to a normal distribution on the unconstrained space. The sizes of the effects change with the model, so repeat the comparison of the leapfrog steps per draw on a model of your own.
