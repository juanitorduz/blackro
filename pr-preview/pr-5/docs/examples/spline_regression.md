# Spline regression: MCMC and variational inference with BlackRo

BlackJAX has several kinds of algorithms for a posterior distribution. Two of them are Markov chain Monte Carlo (MCMC), which simulates draws from the posterior, and variational inference, which fits a simpler distribution to it. [BlackRo](https://github.com/juanitorduz/blackro) runs both on the same [NumPyro](https://num.pyro.ai/) model, and [ArviZ](https://python.arviz.org/) reads the results of both.

In this notebook we fit a spline regression with five BlackJAX algorithms:

- NUTS, the reference
- microcanonical Langevin Monte Carlo (MCLMC)
- Pathfinder
- multi-path Pathfinder
- stochastic variational inference (SVI) with a mean-field approximation

We then compare the five posteriors with ArviZ, and explain where the three approximations differ from NUTS. The notebook [Getting started](getting_started.md) introduces the kernels of BlackRo on a smaller model.

## Prepare notebook

We set the default interval of ArviZ to the $`94\%`$ highest density interval (HDI), so every figure below shows the same kind of interval. BlackJAX starts the JAX backend when it is imported, so the call to `numpyro.set_host_device_count` comes first.

``` python
import warnings

# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")

import numpyro

numpyro.set_host_device_count(n=4)

import arviz as az
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import optax
import xarray as xr
from arviz_plots import visuals
from blackjax.vi.multipathfinder import psis_weights
from jax import random
from numpyro.infer import MCMC, Predictive
from scipy.interpolate import BSpline

import blackro

az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"

# Default interval of ArviZ: 94% HDI
az.rcParams["stats.ci_kind"] = "hdi"
az.rcParams["stats.ci_prob"] = 0.94

%load_ext autoreload
%autoreload 2
%config InlineBackend.figure_format = "retina"

rng_key = random.key(seed=42)
```

## Data

We simulate $`n = 200`$ observations. The covariate $`x`$ is uniform between $`0`$ and $`1`$, the noise scale is $`0.3`$, and the mean of the outcome is the function

``` math
f(x) = \sin(2 \pi x) + \frac{1}{2} \sin(6 \pi x)
```

A straight line cannot follow this function, so the model has to learn its shape.

``` python
n_obs = 200
sigma_true = 0.3


def f_true(x: np.ndarray) -> np.ndarray:
    """Mean of the outcome."""
    return np.sin(2 * np.pi * x) + 0.5 * np.sin(6 * np.pi * x)


rng_key, rng_subkey_x, rng_subkey_noise = random.split(rng_key, 3)

# Sorted covariate, (n_obs,). NumPy, because `az.plot_lm` fails on a JAX array.
x = np.sort(np.asarray(random.uniform(rng_subkey_x, (n_obs,))))

# Outcome, (n_obs,)
y = f_true(x) + sigma_true * np.asarray(random.normal(rng_subkey_noise, (n_obs,)))
```

The next figure shows the simulated outcome $`y`$ against the covariate $`x`$, together with the true function.

``` python
fig, ax = plt.subplots()
ax.scatter(x, y, color="C0", alpha=0.6, label="observations")
ax.plot(x, f_true(x), color="black", linestyle="--", label="true function")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="x", ylabel="y")
ax.set_title("Simulated data", fontweight="bold");
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-4-output-1.png)

The true function has two high points on the left and two low points on the right, with a steep fall between them near $`x = 0.5`$. The observations are spread around it with the same noise everywhere.

## Model

A **spline** is a smooth curve made of polynomial pieces that join at fixed points, the **knots**. We write it as a weighted sum of $`K = 12`$ fixed functions, the cubic **B-spline basis**. Each basis function is a small bump that is zero outside a few neighboring pieces. The model learns one coefficient per bump. For observation $`i`$, with covariate $`x_i`$ and outcome $`y_i`$:

``` math
\begin{align*}
\mu_i &= \sum_{k=0}^{K-1} \beta_k \, B_k(x_i) \\
y_i &\sim \text{Normal}(\mu_i, \sigma)
\end{align*}
```

Here $`B_k(x_i)`$ is the value of basis function $`k`$ at $`x_i`$, $`\beta_k`$ is its coefficient, $`\mu_i`$ is the mean of observation $`i`$ and $`\sigma`$ is the noise scale. The priors are:

``` math
\tau \sim \text{HalfNormal}(1)
```

``` math
\beta_k \sim \text{Normal}(0, \tau)
```

``` math
\sigma \sim \text{HalfNormal}(1)
```

The coefficients share the scale $`\tau`$, which the model learns from the data: a small $`\tau`$ pulls all coefficients toward zero and gives a flat curve. The outcome stays between about $`-2`$ and $`2`$, so a prior scale of $`1`$ for $`\tau`$ and $`\sigma`$ covers every plausible value. The model has no intercept, because the basis functions sum to one at every $`x`$, and a constant is already a spline with equal coefficients.

We build the basis with SciPy and plot it.

``` python
num_basis = 12
degree = 3

# Equal spacing between 0 and 1, with the two ends repeated `degree` times
knots = np.pad(np.linspace(0, 1, num_basis - degree + 1), degree, mode="edge")

# Value of every basis function at every observation, (n_obs, num_basis)
basis = jnp.asarray(BSpline.design_matrix(x.astype(float), knots, degree).toarray())

# Even grid over the range of the observations, for a smooth figure
x_grid = np.linspace(x[0], x[-1], 500)

fig, ax = plt.subplots()
ax.plot(x_grid, BSpline.design_matrix(x_grid, knots, degree).toarray())
ax.set(xlabel="x", ylabel=r"$B_k(x)$")
ax.set_title(f"Cubic B-spline basis with {num_basis} functions", fontweight="bold");
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-5-output-1.png)

At every $`x`$ at most four bumps are above zero, and neighboring bumps overlap. Two details of this figure matter later:

- The overlap makes neighboring coefficients correlated in the posterior: a higher value of one and a lower value of the other give almost the same curve.
- The last basis function only reaches about $`0.34`$ at the largest observation, near $`x = 0.97`$. The data say little about its coefficient.

The model function takes the basis and the outcome. We name both plates, and give the dimensions in ArviZ the same names.

``` python
def model(basis: jax.Array, y: jax.Array | None = None) -> None:
    """Spline regression with a shared scale for the coefficients.

    Parameters
    ----------
    basis
        Basis functions at the observations, shape `(n_obs, num_basis)`.
    y
        Outcome, shape `(n_obs,)`, or `None` to sample it.
    """
    n_obs, num_basis = basis.shape
    tau = numpyro.sample("tau", dist.HalfNormal(1))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1))

    with numpyro.plate("basis_id", num_basis):
        beta = numpyro.sample("beta", dist.Normal(0, tau))

    # Mean of every observation, (n_obs,)
    mu = numpyro.deterministic("mu", basis @ beta)

    with numpyro.plate("obs_id", n_obs):
        numpyro.sample("obs", dist.Normal(mu, sigma), obs=y)
```

## NUTS

We start with [`blackro.nuts`](../../reference/mcmc.nuts.md), which is the reference for the other four fits. The conversion to ArviZ stores four things next to the posterior:

- the posterior predictive draws
- the log likelihood of every observation
- the covariate, as `constant_data`
- the names of the dimensions, as `dims`

The diagnostics and the figures below need nothing else.

``` python
constant_data = {"x": x}
dims = {"x": ["obs_id"], "mu": ["obs_id"], "obs": ["obs_id"], "beta": ["basis_id"]}

nuts_mcmc = MCMC(
    blackro.nuts(model), num_warmup=1_000, num_samples=1_000, num_chains=4, progress_bar=False
)

rng_key, rng_subkey = random.split(rng_key)
nuts_mcmc.run(rng_subkey, basis, y, extra_fields=("num_steps",))

rng_key, rng_subkey = random.split(rng_key)
nuts_idata = az.from_numpyro(
    nuts_mcmc,
    posterior_predictive=Predictive(model, nuts_mcmc.get_samples())(rng_subkey, basis),
    log_likelihood=True,
    constant_data=constant_data,
    dims=dims,
)
```

The next figure checks the convergence with `az.plot_trace_dist`. It shows the marginal posterior and the trace of the two scales, with one color per chain. The title covers all sampled parameters, the $`12`$ coefficients included. It gives four numbers:

- the number of divergent transitions, which are steps where the simulation of NUTS failed
- the largest $`\hat{R}`$, which compares the chains: a value below $`1.01`$ means that they agree
- the smallest bulk effective sample size (ESS), which is the number of independent draws with the same information about the center of the posterior
- the average number of leapfrog steps per draw: each is one step of the path that NUTS simulates, and costs one gradient of the log density

``` python
def convergence(idata: xr.DataTree) -> str:
    """Summarize the convergence of all sampled parameters in one line."""
    stats = az.summary(
        idata, var_names=["tau", "sigma", "beta"], kind="diagnostics", round_to="none"
    )
    divergences = int(idata["sample_stats"]["diverging"].sum())
    return (
        f"{divergences} divergences, largest r_hat {stats['r_hat'].max():.3f}, "
        f"smallest bulk ESS {stats['ess_bulk'].min():,.0f}"
    )


pc = az.plot_trace_dist(
    nuts_idata, var_names=["tau", "sigma"], compact=False, figure_kwargs={"figsize": (12, 5)}
)
pc.viz["figure"].item().suptitle(
    f"NUTS: {convergence(nuts_idata)}, "
    f"{float(nuts_idata['sample_stats']['n_steps'].mean()):.1f} leapfrog steps per draw",
    fontweight="bold",
);
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-8-output-1.png)

The four chains overlap and show no trend. There are $`0`$ divergences, the largest $`\hat{R}`$ is $`1.003`$, and the smallest bulk ESS is $`2{,}117`$ from $`4{,}000`$ draws. NUTS has converged, so we can use it as the reference.

The next figure shows the fit with `az.plot_lm`: the posterior predictive mean and the $`94\%`$ HDI of the posterior predictive distribution against the observations.

``` python
pc = az.plot_lm(
    nuts_idata,
    x="x",
    y="obs",
    smooth=False,
    visuals={
        "ci_band": {"color": "C1", "alpha": 0.3, "label": r"$94\%$ HDI"},
        "pe_line": {"color": "C1", "alpha": 1.0, "label": "posterior predictive mean"},
        "observed_scatter": {"color": "C0", "alpha": 0.6, "label": "observations"},
    },
    figure_kwargs={"figsize": (12, 6)},
)

ax = pc.get_viz("plot", "x")
ax.plot(x, f_true(x), color="black", linestyle="--", label="true function")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="x", ylabel="y")
ax.set_title("Spline regression with NUTS", fontweight="bold");
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-9-output-1.png)

The posterior predictive mean has the two high points and the two low points of the true function. The band is about $`1.2`$ units wide, and a little wider at the right edge. This fits a noise scale of $`0.3`$, and most observations are inside the band.

A stricter check asks whether the band is right at every probability and not only at $`94\%`$. For each observation, the leave-one-out **probability integral transform** (LOO-PIT) is the probability that the model gives to a value below the observed one, after a fit to all other observations. In a calibrated model these $`200`$ probabilities are uniform between $`0`$ and $`1`$. `az.plot_loo_pit` estimates them from the posterior predictive draws and the log likelihood, without a new fit. It plots the difference between their cumulative distribution and the uniform one.

``` python
pc = az.plot_loo_pit(nuts_idata, figure_kwargs={"figsize": (10, 5)})
pc.get_viz("plot", "obs").set_title("LOO-PIT of the NUTS fit", fontweight="bold");
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-10-output-1.png)

The curve stays within about $`0.05`$ of zero. The number in the corner is the p-value of a test for uniformity: $`0.41`$, far above the threshold of $`0.01`$ that ArviZ uses. There is no sign that the model is wrong for these data. The rest of the notebook compares the algorithms.

## MCLMC

[`blackro.mclmc`](../../reference/mcmc.mclmc.md) is the second sampler ([Robnik et al., 2023](https://arxiv.org/abs/2212.08549)). It has no accept/reject step, so its draws carry a small bias. The run and the convergence checks are the same as for NUTS.

``` python
mclmc_mcmc = MCMC(
    blackro.mclmc(model), num_warmup=1_000, num_samples=1_000, num_chains=4, progress_bar=False
)

rng_key, rng_subkey = random.split(rng_key)
mclmc_mcmc.run(rng_subkey, basis, y)

mclmc_idata = az.from_numpyro(mclmc_mcmc, dims=dims)

pc = az.plot_trace_dist(
    mclmc_idata, var_names=["tau", "sigma"], compact=False, figure_kwargs={"figsize": (12, 5)}
)
pc.viz["figure"].item().suptitle(f"MCLMC: {convergence(mclmc_idata)}", fontweight="bold");
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-11-output-1.png)

MCLMC has converged as well: the largest $`\hat{R}`$ is $`1.009`$. The $`0`$ divergences say little here, because for MCLMC they only count steps that failed numerically.

The smallest bulk ESS is $`645`$, about a third of the value of NUTS, because consecutive MCLMC draws are more correlated. The draws are also cheaper: an MCLMC draw needs two gradients of the log density, and a NUTS draw needs $`12.1`$ on average. Per gradient MCLMC is ahead here. It has a smallest bulk ESS of $`645`$ from $`8{,}000`$ gradients, and NUTS has $`2{,}117`$ from about $`48{,}400`$. That is $`1.8`$ times as much per gradient, without the warmup.

## Pathfinder

[`blackro.pathfinder`](../../reference/vi.pathfinder.md) is the first approximation ([Zhang et al., 2022](https://arxiv.org/abs/2108.03782)). An optimizer walks from a random start toward the mode of the posterior. Every point of the path gives a normal distribution, whose covariance comes from the curvature that the optimizer has seen so far. Pathfinder returns the best of these normal distributions. It works on the unconstrained space, where $`\tau`$ and $`\sigma`$ are on the log scale.

A variational entry has a `run` method, which takes a key and the arguments of the model. We compile it with `jax.jit`, and ask for $`4{,}000`$ draws, as many as the two samplers have.

``` python
pathfinder = blackro.pathfinder(model, num_draws=4_000)

rng_key, rng_subkey = random.split(rng_key)
pathfinder_result = jax.jit(pathfinder.run)(rng_subkey, basis, y)
```

## Multi-path Pathfinder

[`blackro.multipathfinder`](../../reference/vi.multipathfinder.md) runs Pathfinder from several random starts. Every path adds its draws to a common pool. The final draws are resampled from the pool with **importance weights**: the weight of a draw is proportional to the posterior density divided by the density of the normal distribution that it comes from. This corrects the pool toward the posterior. The draws are picked with replacement, so a draw with a large weight can appear many times. We use $`20`$ paths with $`1{,}000`$ draws each.

``` python
multipathfinder = blackro.multipathfinder(model, num_paths=20, num_samples=1_000, num_draws=4_000)

rng_key, rng_subkey = random.split(rng_key)
multipathfinder_result = jax.jit(multipathfinder.run)(rng_subkey, basis, y)
```

## Stochastic variational inference

Stochastic variational inference maximizes the evidence lower bound (ELBO) with gradients that are estimated from random draws ([Kucukelbir et al., 2017](https://arxiv.org/abs/1603.00788)). The ELBO is largest when the approximation is closest to the posterior. [`blackro.meanfield_vi`](../../reference/vi.meanfield_vi.md) fits a **mean-field** approximation: a normal distribution with a diagonal covariance, again on the unconstrained space. It has one mean and one standard deviation per parameter and no correlations.

The next figure shows the objective that BlackJAX minimizes, the negative ELBO, over the $`5{,}000`$ steps of the Adam optimizer.

``` python
svi_settings = {"optimizer": optax.adam(1e-2), "num_steps": 5_000, "num_draws": 4_000}

meanfield = blackro.meanfield_vi(model, **svi_settings)

rng_key, rng_subkey = random.split(rng_key)
meanfield_result = jax.jit(meanfield.run)(rng_subkey, basis, y)

# Negative ELBO of every step, (num_steps,)
negative_elbo = meanfield_result.info.elbo

fig, ax = plt.subplots()
ax.plot(negative_elbo, color="C0")
ax.set(xlabel="optimization step", ylabel="negative ELBO")
ax.set_title(
    f"Mean-field SVI: average objective {float(negative_elbo[3_000:4_000].mean()):.2f} in steps "
    f"3,000 to 4,000\nand {float(negative_elbo[4_000:].mean()):.2f} in the last 1,000 steps",
    fontweight="bold",
);
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-14-output-1.png)

The objective falls quickly in the first few hundred steps and is flat after that. Its average is $`74.31`$ in steps $`3{,}000`$ to $`4{,}000`$ and $`74.32`$ in the last $`1{,}000`$ steps, so the optimizer has converged.

## Comparison

The draws of `mcmc.get_samples()` and of `result.samples` have the same form: a dictionary with the sites of the model and one leading axis. So one call of [`blackro.inference_adapter`](../../reference/util.inference_adapter.md) converts all five fits to ArviZ trees with one [sample](../../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel.sample) dimension. ArviZ plots a dictionary of such trees as a comparison.

``` python
samples = {
    "NUTS": nuts_mcmc.get_samples(),
    "MCLMC": mclmc_mcmc.get_samples(),
    "Pathfinder": pathfinder_result.samples,
    "Multi-path Pathfinder": multipathfinder_result.samples,
    "Mean-field SVI": meanfield_result.samples,
}

idatas = {
    name: az.from_numpyro(
        blackro.inference_adapter(model, draws, model_args=(basis, y)),
        constant_data=constant_data,
        dims=dims,
    )
    for name, draws in samples.items()
}
```

### The two scales

The next figure compares the posteriors of $`\sigma`$ and $`\tau`$ with `az.plot_dist`. The horizontal line in the same color is the $`94\%`$ HDI, and the point on it is the posterior mean, with its value above. The dashed line is the true noise scale. The scale $`\tau`$ has no true value, because we did not simulate the coefficients.

``` python
pc = az.plot_dist(
    idatas,
    var_names=["sigma", "tau"],
    sample_dims="sample",
    kind="kde",
    visuals={"point_estimate_text": {"round_to": 3}},
    figure_kwargs={"figsize": (12, 6)},
)

pc.get_viz("plot", "sigma").axvline(sigma_true, color="black", linestyle="--")
pc.add_legend("model", title="algorithm", loc="outside right upper", fontsize=10)
pc.viz["figure"].item().suptitle(
    r"Posteriors of $\sigma$ (dashed line: true value) and $\tau$", fontweight="bold"
);
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-16-output-1.png)

NUTS, MCLMC and mean-field SVI give almost the same two posteriors: the means of $`\sigma`$ are $`0.303`$, $`0.304`$ and $`0.304`$, and the means of $`\tau`$ are $`1.058`$, $`1.059`$ and $`1.041`$. Pathfinder with one path is shifted to lower values, with means of $`0.294`$ and $`0.965`$. All five intervals of $`\sigma`$ contain the true value $`0.3`$.

Multi-path Pathfinder has means of $`0.297`$ and $`0.989`$, and its densities have sharp peaks. The highest peak is one draw with a large weight that appears many times, and it pulls both means down. We come back to this below.

### The coefficients

We compare the widths of the posteriors with the **standard deviation ratio**: the posterior standard deviation of an algorithm divided by the one of NUTS. A ratio below one means that the algorithm is too certain. To compute it for all algorithms at once we join the five trees along a new dimension `algorithm`.

The next figure shows the $`12`$ coefficients with `az.plot_forest`. The points are the posterior means, the thick lines are the $`50\%`$ HDI and the thin lines are the $`94\%`$ HDI. The legend gives the average standard deviation ratio over the coefficients, with the smallest and the largest value in parentheses.

``` python
comparison = xr.concat(
    list(idatas.values()), dim=xr.Variable("algorithm", list(idatas)), data_vars="all"
)

# Standard deviation of every parameter divided by the one of NUTS, for every algorithm
posterior_sd = comparison["posterior"].to_dataset().std("sample")
sd_ratio = posterior_sd / posterior_sd.sel(algorithm="NUTS")


def mean_and_range(values: xr.DataArray) -> str:
    """Format the mean of an array with its smallest and largest value."""
    return f"{values.mean():.2f} ({values.min():.2f} to {values.max():.2f})"


pc = az.plot_forest(
    {
        f"{name}: {mean_and_range(sd_ratio['beta'].sel(algorithm=name))}": idata
        for name, idata in idatas.items()
    },
    var_names=["beta"],
    sample_dims="sample",
    figure_kwargs={"figsize": (12, 9)},
)

pc.add_legend(
    "model", title="algorithm: standard deviation ratio", loc="outside right upper", fontsize=10
)
pc.viz["figure"].item().suptitle("Posteriors of the spline coefficients", fontweight="bold");
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-17-output-1.png)

The means agree better than the intervals:

- MCLMC agrees with NUTS in both. Its standard deviation ratio is $`0.99`$ on average and stays between $`0.97`$ and $`1.02`$.
- Pathfinder is close to the means of NUTS for most coefficients and further away for the last ones. Its intervals are too wide for some coefficients and too narrow for others: the ratio goes from $`0.46`$ to $`1.46`$.
- Multi-path Pathfinder is closer to the means of the last two coefficients than one path, but further from the mean of the first one. It is too certain about every coefficient: the ratio is $`0.83`$ on average and at most $`0.95`$.
- Mean-field SVI has the means of NUTS, but it is too certain about every coefficient. The ratio is $`0.61`$ on average and at most $`0.82`$.

The last coefficient has the widest interval in all five fits, because few observations are near the right edge.

### The curve

The quantity of interest is the curve $`\mu`$. The joined tree has the dimension `algorithm`, so one call of `az.plot_lm` draws one panel per algorithm. Each panel shows the posterior mean and the $`94\%`$ HDI of $`\mu`$, and its title gives the standard deviation ratio over the $`200`$ points of the curve.

``` python
pc = az.plot_lm(
    comparison,
    x="x",
    y="mu",
    y_obs="obs",
    group="posterior",
    sample_dims="sample",
    smooth=False,
    col_wrap=3,
    visuals={
        "ci_band": {"color": "C1", "alpha": 0.4, "label": r"$94\%$ HDI"},
        "pe_line": {"color": "C1", "alpha": 1.0, "label": "posterior mean"},
        "observed_scatter": {"color": "C0", "alpha": 0.3, "label": "observations"},
    },
    figure_kwargs={"figsize": (15, 8), "sharex": True, "sharey": True},
)

for name in idatas:
    ax = pc.get_viz("plot", "x", algorithm=name)
    ax.plot(x, f_true(x), color="black", linestyle="--", label="true function")
    ax.set(xlabel="x", ylabel=r"$\mu$")
    ax.tick_params(labelbottom=True)
    ax.set_title(f"{name}\n{mean_and_range(sd_ratio['mu'].sel(algorithm=name))}")

fig = pc.viz["figure"].item()
fig.legend(*ax.get_legend_handles_labels(), loc="outside right upper")
fig.suptitle("Posterior of the curve, with its standard deviation ratio", fontweight="bold");
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-18-output-1.png)

The five posterior means of the curve are close to each other, and the five bands look alike. The standard deviation ratios show the differences:

- MCLMC agrees with NUTS along the whole curve, with ratios from $`0.95`$ to $`1.05`$.
- Pathfinder has a wider band than NUTS on average, with a ratio of $`1.23`$, but the ratio goes from $`0.69`$ to $`1.87`$ along the curve.
- Multi-path Pathfinder has a narrower band than NUTS on average, with a ratio of $`0.91`$ and values from $`0.76`$ to $`1.31`$.
- Mean-field SVI is right on average, with a ratio of $`1.01`$ and values from $`0.86`$ to $`1.21`$, although it is too certain about every coefficient.

The numbers of the two Pathfinder fits belong to one run each.

Between $`x = 0.25`$ and $`x = 0.35`$ the true function is below the band, by up to about $`0.1`$. This happens in all five panels, so it does not come from one algorithm.

The next two sections explain why mean-field SVI is too certain about the coefficients but not about the curve, and how the results of Pathfinder change with the start and with the number of paths.

## Why mean-field SVI is too certain about the coefficients

Neighboring basis functions overlap, so their coefficients are correlated in the posterior. A mean-field approximation has no correlations. For a normal posterior, the standard deviation that it finds for a parameter is the one with all other parameters held fixed (Bishop, 2006, *Pattern Recognition and Machine Learning*, section 10.1.2). This is never larger than the standard deviation that we want, and it is smaller when the parameters are correlated.

We can test this explanation. [`blackro.fullrank_vi`](../../reference/vi.fullrank_vi.md) fits a normal distribution with a full covariance and is otherwise the same algorithm. If the missing correlations are the reason, the full-rank fit must agree with NUTS. A full covariance has more values to learn, so we give the optimizer $`10{,}000`$ steps and check that the objective is flat at the end.

``` python
fullrank = blackro.fullrank_vi(model, **(svi_settings | {"num_steps": 10_000}))

rng_key, rng_subkey = random.split(rng_key)
fullrank_result = jax.jit(fullrank.run)(rng_subkey, basis, y)

# The last two blocks of 1_000 steps have the same average objective
fullrank_objective = fullrank_result.info.elbo
assert abs(fullrank_objective[-2_000:-1_000].mean() - fullrank_objective[-1_000:].mean()) < 0.1

fullrank_idata = az.from_numpyro(
    blackro.inference_adapter(model, fullrank_result.samples, model_args=(basis, y)), dims=dims
)
```

The next figure shows the draws of two neighboring coefficients, $`\beta_2`$ and $`\beta_3`$, for NUTS and for the two variational fits. ArviZ has no ready-made figure for this, so we build one from its parts: a `PlotCollection` makes one panel per algorithm, and `map` draws the points in each panel. The titles give the correlation of the two coefficients and the standard deviation ratio over all $`12`$ coefficients.

``` python
# Coefficients of the three fits, (algorithm, sample, basis_id)
beta = xr.concat(
    [
        idata["posterior"].to_dataset()[["beta"]]
        for idata in (idatas["NUTS"], idatas["Mean-field SVI"], fullrank_idata)
    ],
    dim=xr.Variable("algorithm", ["NUTS", "Mean-field SVI", "Full-rank SVI"]),
)
beta_2 = beta.sel(basis_id=2, drop=True)
beta_3 = beta.sel(basis_id=3, drop=True)

# One value per algorithm, and one per algorithm and coefficient
correlation = xr.corr(beta_2["beta"], beta_3["beta"], dim="sample")
beta_sd = beta["beta"].std("sample")
beta_sd_ratio = beta_sd / beta_sd.sel(algorithm="NUTS")

pc = az.PlotCollection.wrap(
    beta_2, cols=["algorithm"], figure_kwargs={"figsize": (12, 5), "sharex": True, "sharey": True}
)
pc.map(visuals.scatter_xy, "draws", x=beta_2, y=beta_3, color="C0", alpha=0.1)

for name in beta["algorithm"].to_numpy():
    ax = pc.get_viz("plot", "beta", algorithm=name)
    ax.set(xlabel=r"$\beta_2$", ylabel=r"$\beta_3$")
    ax.set_title(
        # `z` prints a rounded -0.00 as 0.00
        f"{name}\ncorrelation {correlation.sel(algorithm=name):z.2f}\n"
        f"sd ratio {mean_and_range(beta_sd_ratio.sel(algorithm=name))}"
    )

pc.viz["figure"].item().suptitle(
    "Two neighboring coefficients, and the standard deviation (sd) ratio of all 12",
    fontweight="bold",
);
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-20-output-1.png)

The full-rank fit agrees with NUTS, so the missing correlations are the reason. The correlation of the two coefficients is $`-0.72`$ with NUTS, $`0.00`$ with the mean-field fit and $`-0.71`$ with the full-rank fit. The average standard deviation ratio goes from $`0.61`$ to $`0.98`$ when we change [meanfield_vi](../../reference/vi.meanfield_vi.md#blackro.vi.meanfield_vi) to [fullrank_vi](../../reference/vi.fullrank_vi.md#blackro.vi.fullrank_vi).

The same correlation explains why the curve of the mean-field fit is about right. The variance of the curve at $`x_i`$ is

``` math
\text{Var}(\mu_i) = \sum_{k} B_k(x_i)^2 \, \text{Var}(\beta_k) + 2 \sum_{k < l} B_k(x_i) \, B_l(x_i) \, \text{Cov}(\beta_k, \beta_l)
```

In the NUTS posterior the second sum makes the variance of the curve smaller: the negative covariances of direct neighbors outweigh the positive ones of coefficients that are two apart. The mean-field fit has variances that are too small in the first sum and no second sum. The two errors have opposite signs and partly cancel.

## Pathfinder with one path and with several

Pathfinder follows one path from one random start, so another key can give another approximation. This section measures how much the result changes, first with one path and then with several.

### One path

`run` is a JAX function, and `jax.vmap` runs it for $`20`$ keys at once.

We measure the error of a run with its **largest shift**: the largest distance between its $`12`$ coefficient means and the means of NUTS, in standard deviations of NUTS. We cannot compute this without NUTS, but every run also returns its own ELBO as `state.elbo`. The next figure shows the largest shift against the ELBO. The title counts the runs with a shift above one, and gives the shift of the run with the highest ELBO.

``` python
rng_key, rng_subkey = random.split(rng_key)
run_keys = random.split(rng_subkey, 20)
single_runs = jax.jit(jax.vmap(pathfinder.run, in_axes=(0, None, None)))(run_keys, basis, y)

nuts_beta = samples["NUTS"]["beta"]


def largest_shift(beta: jax.Array) -> jax.Array:
    """Find the largest shift of a coefficient mean, in NUTS standard deviations."""
    shift = (beta.mean(axis=-2) - nuts_beta.mean(axis=0)) / nuts_beta.std(axis=0)
    return jnp.abs(shift).max(axis=-1)


def average_sd_ratio(beta: jax.Array) -> jax.Array:
    """Average the standard deviation ratio to NUTS over the coefficients."""
    return (beta.std(axis=-2) / nuts_beta.std(axis=0)).mean(axis=-1)


# One value per run, (20,)
single_shift = largest_shift(single_runs.samples["beta"])
single_sd_ratio = average_sd_ratio(single_runs.samples["beta"])
best = single_runs.state.elbo.argmax()
```

``` python
fig, ax = plt.subplots()
ax.scatter(single_runs.state.elbo, single_shift, color="C2", alpha=0.6, label="20 random starts")
ax.scatter(
    pathfinder_result.state.elbo,
    largest_shift(pathfinder_result.samples["beta"]),
    color="black",
    marker="X",
    s=80,
    label="run of the comparison",
)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(
    xlabel="ELBO of the run (higher is better)",
    ylabel="largest shift of a coefficient mean\n(NUTS standard deviations)",
)
ax.set_title(
    f"20 Pathfinder runs: {int((single_shift > 1).sum())} runs with a shift above 1,\n"
    f"shift {float(single_shift[best]):.2f} at the highest ELBO",
    fontweight="bold",
);
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-22-output-1.png)

The result depends on the start. In $`4`$ of the $`20`$ runs at least one coefficient mean is more than one NUTS standard deviation away from NUTS, and the largest shift is about $`2.6`$. The ELBO is a useful warning: the two runs with the lowest ELBO have the two largest shifts, and the run with the highest ELBO has the smallest one, $`0.06`$. It is not a guarantee, because a run with an ELBO of about $`-74.3`$ still has a shift of about $`0.96`$. With one path it helps to try several starts and to keep the run with the highest ELBO.

### Several paths

Multi-path Pathfinder combines the paths instead of picking one. We repeat it for the same $`20`$ keys, and each run has its own $`20`$ paths. `jax.lax.map` does the runs one after the other, because all of them at once need much more memory.

The next figure compares both algorithms on two scales: the average standard deviation ratio of the coefficients and the largest shift. A run that agrees with NUTS is at the star, with a ratio of one and a shift of zero. One multi-path run follows as many paths as the $`20`$ single runs together, so the figure also marks the single run with the highest ELBO. The work per path is not equal: multi-path Pathfinder evaluates $`1{,}000`$ draws at every point of a path, and a single run evaluates $`200`$, the default.

The title gives the **Pareto k** of the multi-path runs, which measures how heavy the tail of the importance weights is. Above $`0.7`$ a few draws dominate the weights, and the correction is not reliable ([Vehtari et al., 2024](https://arxiv.org/abs/1507.02646)).

``` python
multi_runs = jax.jit(
    lambda keys: jax.lax.map(lambda key: multipathfinder.run(key, basis, y), keys)
)(run_keys)

# One value per run, (20,)
multi_shift = largest_shift(multi_runs.samples["beta"])
multi_sd_ratio = average_sd_ratio(multi_runs.samples["beta"])
_, pareto_k = jax.vmap(psis_weights)(multi_runs.state)
```

``` python
fig, ax = plt.subplots()
ax.scatter(
    single_sd_ratio,
    single_shift,
    color="C2",
    alpha=0.6,
    label=f"one path\nratio {mean_and_range(single_sd_ratio)}\n"
    f"shift {mean_and_range(single_shift)}",
)
ax.scatter(
    multi_sd_ratio,
    multi_shift,
    color="C3",
    alpha=0.6,
    label=f"20 paths\nratio {mean_and_range(multi_sd_ratio)}\nshift {mean_and_range(multi_shift)}",
)
ax.scatter(
    single_sd_ratio[best],
    single_shift[best],
    facecolor="none",
    edgecolor="black",
    s=200,
    label="one path, highest ELBO\n"
    f"ratio {float(single_sd_ratio[best]):.2f}, shift {float(single_shift[best]):.2f}",
)
ax.scatter(1.0, 0.0, color="black", marker="*", s=200, label="NUTS")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), labelspacing=1.0)
ax.set(
    xlabel="average standard deviation ratio of the coefficients",
    ylabel="largest shift of a coefficient mean\n(NUTS standard deviations)",
)
ax.set_title(
    "20 runs of Pathfinder with one path and with 20 paths\n"
    f"Pareto k of the multi-path runs: {mean_and_range(pareto_k)}",
    fontweight="bold",
);
```

![](spline_regression_files/figure-html/_src-spline_regression-cell-24-output-1.png)

Multi-path Pathfinder is closer to NUTS on average, on both scales:

- The largest shift is $`0.22`$ on average and never above $`0.56`$. With one path it is $`0.65`$ on average and up to $`2.57`$.
- The standard deviation ratio is $`0.88`$ on average, and $`0.73`$ with one path. Both are too certain about the coefficients.
- The single run with the highest ELBO has a shift of $`0.06`$ and a standard deviation ratio of $`0.76`$. This is one pick from one set of starts, so it does not show that the best single run has better means than multi-path Pathfinder.

The Pareto k is above $`0.7`$ in all $`20`$ multi-path runs, with an average of $`0.89`$. So a few draws carry a large part of the weight, and the result of a single run is not reliable. This also explains the sharp peaks in the densities of $`\sigma`$ and $`\tau`$. The warning does not need a comparison with NUTS: `psis_weights` computes it from the result of one run.

## Discussion

NUTS, MCLMC and mean-field SVI find the same mean curve, and the two Pathfinder fits of the comparison are close to it. The five algorithms differ in how well they measure the uncertainty of the curve and of the coefficients:

- **NUTS** is the reference, with $`0`$ divergences and a smallest bulk ESS of $`2{,}117`$.
- **MCLMC** gives the same posterior as NUTS. Its draws are more correlated and cheaper, and it has $`1.8`$ times the smallest bulk ESS of NUTS per gradient.
- **Pathfinder** finds the shape of the curve, but its means and its standard deviations change with the start. Use it for a first look at a posterior or for a start of MCMC. Try several starts and keep the run with the highest ELBO, which helps to avoid the runs with the largest errors.
- **Multi-path Pathfinder** depends less on the start than a single run, and its standard deviations are closer to NUTS. It is still too certain. Check its Pareto k before you use its draws: here it is above $`0.7`$ in every run.
- **Mean-field SVI** finds the means and a good band for the curve, but it is too certain about correlated parameters. Full-rank SVI removes this error here, with twice the number of steps.

These results are for one simulated data set and a posterior with $`14`$ parameters that is close to a normal distribution on the unconstrained space. An approximation can be much worse on a posterior with a strong skew or several modes. A comparison with NUTS, as in this notebook, shows whether it is good enough for a given model.
