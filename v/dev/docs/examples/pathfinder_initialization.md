# Pathfinder initialization for NUTS with BlackRo

NUTS spends its warmup on two tasks. It moves from a random start to the region where the posterior has its mass, and it tunes its step size and its **metric**. The metric is the matrix that rescales the parameters, so that the sampler takes steps of the right size in every direction. BlackJAX calls it the inverse mass matrix.

Pathfinder ([Zhang et al., 2022](https://arxiv.org/abs/2108.03782)) is a variational method that can do a part of both tasks before the first step of NUTS. It finds a normal distribution near the posterior with an optimizer, and we call this distribution the **Pathfinder fit**. A point of the fit is a start for a chain, and its covariance is a metric. A **Pathfinder initialization** gives one of them or both to NUTS.

[BlackRo](https://github.com/juanitorduz/blackro) has two ways to do this for a [NumPyro](https://num.pyro.ai/) model:

- **The Pathfinder adaptation** of BlackJAX takes the start and the metric from Pathfinder. It is one argument of [`blackro.nuts`](../../reference/mcmc.nuts.md): `adaptation=partial(blackjax.pathfinder_adaptation, blackjax.nuts)`.
- **The Pathfinder start** takes only the start from [`blackro.pathfinder`](../../reference/vi.pathfinder.md), as `init_params` of `MCMC.run`. The default adaptation of [blackro.nuts](../../reference/mcmc.nuts.md#blackro.mcmc.nuts) then tunes the metric.

In this notebook we fit a Poisson regression with one intercept per group and correlated covariates, a model for which NUTS needs both a good start and a good metric. We first compare the two ways with the default of [blackro.nuts](../../reference/mcmc.nuts.md#blackro.mcmc.nuts) for a warmup of only $`50`$ steps. We then change the warmup budget from $`50`$ to $`1{,}000`$ steps. The notebook [Getting started](getting_started.md) introduces the kernels of BlackRo, and [Spline regression](spline_regression.md) uses Pathfinder as an approximation of the posterior.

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
from numpyro.handlers import condition, do
from numpyro.infer import MCMC, Predictive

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

## Covariates and groups

The data are counts: $`n = 1{,}000`$ observations in $`G = 30`$ groups, with $`K = 10`$ covariates. An example is the number of orders of a store on a day, with the stores as the groups. We simulate the data in two parts. This section makes the inputs of the model, which are the covariates and the group of each observation. The outcome comes from the model itself, in the section *Simulated counts*.

The covariates share one common factor $`f_i`$:

``` math
x_{ik} = \sqrt{\rho} \, f_i + \sqrt{1 - \rho} \, e_{ik}
```

Here $`x_{ik}`$ is covariate $`k`$ of observation $`i`$, and $`f_i`$ and $`e_{ik}`$ are independent standard normal draws. The number $`\rho = 0.9`$ is the correlation of every pair of covariates. Covariates of this kind are common: several measurements of one quantity move together. We standardize every covariate. The observations go to the groups in turn, so every group has $`33`$ or $`34`$ of them.

``` python
n_obs = 1_000
num_covariates = 10
num_groups = 30
rho = 0.9

rng_key, rng_subkey_factor, rng_subkey_x = random.split(rng_key, 3)

# Common factor, (n_obs, 1)
factor = random.normal(rng_subkey_factor, (n_obs, 1))

# Standardized covariates, (n_obs, num_covariates)
x = jnp.sqrt(rho) * factor + jnp.sqrt(1 - rho) * random.normal(
    rng_subkey_x, (n_obs, num_covariates)
)
x = (x - x.mean(axis=0)) / x.std(axis=0)

# Group of every observation, (n_obs,)
group = jnp.arange(n_obs) % num_groups
```

## Model

The model is a Poisson regression with one intercept per group. For observation $`i`$ in group $`g[i]`$, with covariates $`x_{i1}, \dots, x_{iK}`$ and count $`y_i`$:

``` math
\begin{align*}
\alpha_g &\sim \text{Normal}(a, \tau) \\
\log \lambda_i &= \alpha_{g[i]} + \sum_{k=1}^{K} \beta_k \, x_{ik} \\
y_i &\sim \text{Poisson}(\lambda_i)
\end{align*}
```

Here $`\lambda_i`$ is the expected count of observation $`i`$, $`\alpha_g`$ is the intercept of group $`g`$ and $`\beta_k`$ is the coefficient of covariate $`k`$. The group intercepts have the mean $`a`$ and the standard deviation $`\tau`$, which the model learns from the data. This makes the model **hierarchical**: the groups share information through $`a`$ and $`\tau`$. The priors are:

``` math
a \sim \text{Normal}(0, 2)
```

``` math
\tau \sim \text{HalfNormal}(1)
```

``` math
\beta_k \sim \text{Normal}(0, 0.3)
```

All three act on the logarithm of the expected count, so we read them as factors:

- The expected count of a typical group is $`e^a`$. Two prior standard deviations of $`a`$ cover typical counts from about $`0.02`$ to $`55`$.
- The scale $`\tau`$ says how much the groups differ. A value of $`1`$ means that the expected count of a group is often a factor of $`e \approx 2.7`$ away from the typical one.
- One standard deviation of covariate $`k`$ multiplies the expected count by $`e^{\beta_k}`$. Two prior standard deviations of $`\beta_k`$ keep this factor between about $`0.55`$ and $`1.8`$.

This model is harder for NUTS than a linear regression, for two reasons:

- The expected count is the exponential of a sum. At a random start this sum is far too large for many observations, and the log density is very steep there. NUTS can only take very small steps at such a point. So the adaptation must first lower the step size, and raise it again when the chain has reached the posterior.
- Every covariate is almost a copy of the common factor. The data therefore determine the sum of the coefficients well and each single coefficient badly. The posterior is narrow in the direction of the sum and wide in the other directions.

The first reason makes the start important, and the second one the metric.

``` python
def model(x: jax.Array, group: jax.Array, num_groups: int) -> None:
    """Poisson regression with one intercept per group.

    Parameters
    ----------
    x
        Covariates, shape `(n_obs, num_covariates)`.
    group
        Group of every observation, shape `(n_obs,)`.
    num_groups
        Number of groups.
    """
    n_obs, num_covariates = x.shape
    a = numpyro.sample("a", dist.Normal(0, 2))
    tau = numpyro.sample("tau", dist.HalfNormal(1))

    with numpyro.plate("covariate_id", num_covariates):
        beta = numpyro.sample("beta", dist.Normal(0, 0.3))

    with numpyro.plate("group_id", num_groups):
        alpha = numpyro.sample("alpha", dist.Normal(a, tau))

    # Logarithm of the expected count of every observation, (n_obs,)
    log_rate = alpha[group] + x @ beta

    with numpyro.plate("obs_id", n_obs):
        numpyro.sample("obs", dist.Poisson(jnp.exp(log_rate)))
```

`numpyro.render_model` draws the graph of the model. A box is a plate with its name, and an arrow goes from a site to every site that depends on it. The list on the right gives the distribution of each site.

``` python
numpyro.render_model(model, model_args=(x, group, num_groups), render_distributions=True)
```

![](pathfinder_initialization_files/figure-html/_src-pathfinder_initialization-cell-5-output-1.svg)

The graph has the three levels of the model. The mean `a` and the scale `tau` point to the $`30`$ group intercepts `alpha`. The intercepts and the $`10`$ coefficients `beta` point to the $`1{,}000`$ counts `obs`. The model has $`42`$ parameters: `a`, `tau`, $`30`$ intercepts and $`10`$ coefficients.

## Simulated counts

We draw the outcome from the model, so the data and the model agree by construction. Two tools of NumPyro do this:

- `do` fixes the mean and the scale of the group intercepts at the values that we choose: $`a = 2.0`$ and $`\tau = 0.5`$.
- `Predictive` with `num_samples=1` draws every other site once: the group intercepts, the coefficients and the counts. The draw also has the sites `a` and `tau`. They hold prior draws that the model does not use.

The next figure shows the distribution of the $`1{,}000`$ counts, on a logarithmic vertical axis. Its title gives their mean, their largest value and the share of zeros.

``` python
rng_key, rng_subkey = random.split(rng_key)
simulated_model = do(model, data={"a": jnp.array(2.0), "tau": jnp.array(0.5)})
prior_draw = Predictive(simulated_model, num_samples=1)(rng_subkey, x, group, num_groups)

# Counts of the one draw, (n_obs,)
y = prior_draw["obs"][0]

fig, ax = plt.subplots()
ax.hist(y, bins=np.arange(int(y.max()) + 2) - 0.5, color="C0")
ax.set(yscale="log", xlabel="count", ylabel="number of observations")
ax.set_title(
    f"Simulated counts: mean {float(y.mean()):.1f}, largest value {int(y.max())}, "
    rf"{100 * float((y == 0).mean()):.1f}$\%$ zeros",
    fontweight="bold",
);
```

![](pathfinder_initialization_files/figure-html/_src-pathfinder_initialization-cell-6-output-1.png)

The counts have a mean of $`10.1`$ and a largest value of $`57`$, and $`0.5\%`$ of them are zero. Counts of this size hold much information about the parameters. The posterior is therefore narrow, and a random start is far from it.

The model function has no argument for the counts. `condition` gives them to the model: it makes `obs` an observed site with the simulated counts as its value, so the counts enter the log density. This is the difference from `do`, which replaces a site and adds nothing to the log density. All fits below use this conditioned model.

``` python
conditioned_model = condition(model, data={"obs": y})
```

## NUTS with a short warmup

We start with the default of [`blackro.nuts`](../../reference/mcmc.nuts.md): a random start and BlackJAX's window adaptation, which tunes the step size and the metric with the draws of the warmup. `num_warmup` of `MCMC` is the budget of this adaptation. By default the metric is diagonal, with one scale per parameter. A diagonal metric cannot describe a posterior that is narrow along the sum of the coefficients.

The other example notebooks use $`1{,}000`$ warmup steps. Here we give the adaptation $`50`$ steps. BlackJAX then tunes the step size for $`7`$ steps, estimates the metric in one window of $`38`$ steps, and tunes the step size again for $`5`$ steps. A warmup this short is of interest in two cases: when one gradient of the log density is expensive, and when many chains run for a few draws each. We take the second case: $`16`$ chains with $`250`$ draws each, which is $`4{,}000`$ draws per fit.

The helper `fit` runs a kernel and converts the result to an ArviZ tree. It asks for the extra field [num_steps](../../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.num_steps), the number of **leapfrog steps** of every draw. NUTS simulates a trajectory for each draw, and one leapfrog step of the trajectory costs one gradient of the log density. So the leapfrog steps per draw are the cost of a draw.

``` python
num_chains = 16


def fit(
    rng_key: jax.Array,
    kernel: blackro.BlackJAXKernel,
    num_warmup: int,
    init_params: dict[str, jax.Array] | None = None,
) -> xr.DataTree:
    """Run NUTS on the simulated data and convert the fit to ArviZ."""
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=250,
        num_chains=num_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.run(rng_key, x, group, num_groups, init_params=init_params, extra_fields=("num_steps",))
    return az.from_numpyro(mcmc, dims={"beta": ["covariate_id"], "alpha": ["group_id"]})


rng_key, rng_subkey = random.split(rng_key)
default_idata = fit(rng_subkey, blackro.nuts(conditioned_model), num_warmup=50)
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
    rng_subkey, blackro.nuts(conditioned_model, adaptation=pathfinder_adaptation), num_warmup=50
)
```

## The Pathfinder start

The second way keeps the window adaptation and takes only the start from Pathfinder. [`blackro.pathfinder`](../../reference/vi.pathfinder.md) runs Pathfinder on the model, with the same default settings. Its `run` method is a JAX function, so `jax.vmap` runs one path per chain.

The result holds BlackJAX's state of every path. The field `position` of the state is the best point of the path on the unconstrained space, where $`\tau`$ is on the log scale. It has one entry per site of the model, with one leading axis for the chains. This is the form that `init_params` of `MCMC.run` takes.

The two ways do not start a chain at the same point. The Pathfinder adaptation starts it at a draw from the Pathfinder fit, and here it starts at the best point of the path.

``` python
pathfinder = blackro.pathfinder(conditioned_model)

rng_key, rng_subkey_pathfinder, rng_subkey = random.split(rng_key, 3)
paths = jax.jit(jax.vmap(lambda key: pathfinder.run(key, x, group, num_groups)))(
    random.split(rng_subkey_pathfinder, num_chains)
)

# One unconstrained position per chain: (num_chains,) for `a`, (num_chains, 30) for `alpha`
starts = paths.state.position

start_idata = fit(rng_subkey, blackro.nuts(conditioned_model), num_warmup=50, init_params=starts)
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


short_idatas = {
    "Default": default_idata,
    "Pathfinder adaptation": adaptation_idata,
    "Pathfinder start": start_idata,
}

# Vertical offsets that separate the chains of a row, (num_chains,)
offsets = np.linspace(-0.25, 0.25, num_chains)

fig, ax = plt.subplots(figsize=(12, 6))

for row, (name, idata) in enumerate(short_idatas.items()):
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
ax.axvline(1_023, color="black", linestyle=":", label="longest trajectory of NUTS: 1,023 steps")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), labelspacing=1.2)
ax.set(
    xscale="log",
    xlim=(5, 1_500),
    xticks=[10, 30, 100, 300, 1_000],
    xticklabels=["10", "30", "100", "300", "1,000"],
    xlabel="leapfrog steps per draw of a chain",
    yticks=range(len(short_idatas)),
    yticklabels=list(short_idatas),
)
ax.minorticks_off()
ax.invert_yaxis()
ax.set_title("NUTS after 50 warmup steps: every point is one chain", fontweight="bold");
```

![](pathfinder_initialization_files/figure-html/_src-pathfinder_initialization-cell-11-output-1.png)

The legend separates the three fits:

- The default has not converged. Its largest $`\hat{R}`$ is $`1.237`$, and its smallest bulk ESS is $`49`$ for $`4{,}000`$ draws. Three of its $`16`$ chains have divergent transitions, and its chains need between $`7.4`$ and $`624.4`$ leapfrog steps per draw. The $`50`$ warmup steps are not enough to move every chain from its random start to the posterior and to tune it there.
- The Pathfinder adaptation has converged: no chain has a divergent transition, and the largest $`\hat{R}`$ is $`1.010`$. It has the cheapest draws. Its median chain needs $`26.0`$ leapfrog steps per draw, because its dense metric has the correlations of the coefficients. Its smallest bulk ESS is $`1{,}079`$.
- The Pathfinder start has converged as well: no chain has a divergent transition, and the largest $`\hat{R}`$ is $`1.009`$. Its median chain needs $`63.0`$ leapfrog steps per draw. The chains begin much closer to the posterior than a random start, so the window adaptation can use its $`50`$ steps to tune them. Its draws are less correlated: the smallest bulk ESS is $`4{,}041`$, about four times the value of the Pathfinder adaptation.

So both ways repair the short warmup, and they do it differently. The start with the metric gives cheaper draws, and the start alone gives more independent draws.

## The warmup budget

The comparison above is for one budget. We now repeat it for budgets of $`50`$, $`200`$ and $`1{,}000`$ steps, and add a fourth configuration: the window adaptation with a dense metric (`is_mass_matrix_diagonal=False`). It learns the correlations of the parameters from the draws of the warmup, where the Pathfinder adaptation takes them from the path of the optimizer. The Pathfinder start uses the $`16`$ starts from above at every budget.

We measure each fit with its **sampling efficiency**: the smallest bulk ESS over the parameters per $`1{,}000`$ gradients of the sampling phase. The gradients of the warmup are not in this number, because the kernel does not return the report of the adaptation. The warmup of all four configurations has `num_warmup` steps of NUTS, and the two Pathfinder ways have the run of Pathfinder in addition.

``` python
# Options of `blackro.nuts` for every configuration; the Pathfinder start differs in `init_params` only
kernel_options = {
    "Default": {},
    "Pathfinder adaptation": {"adaptation": pathfinder_adaptation},
    "Pathfinder start": {},
    "Dense window adaptation": {"is_mass_matrix_diagonal": False},
}
budgets = [50, 200, 1_000]

# The three fits from above, and one new fit for every other name and budget
budget_idatas = {(name, 50): idata for name, idata in short_idatas.items()}

for name, options in kernel_options.items():
    for num_warmup in budgets:
        if (name, num_warmup) not in budget_idatas:
            rng_key, rng_subkey = random.split(rng_key)
            budget_idatas[name, num_warmup] = fit(
                rng_subkey,
                blackro.nuts(conditioned_model, **options),
                num_warmup=num_warmup,
                init_params=starts if name == "Pathfinder start" else None,
            )
```

Before we compare the efficiency, we check that the two Pathfinder ways give the right posterior with $`50`$ warmup steps. The reference is the dense window adaptation with $`1{,}000`$ warmup steps. The cell asserts that the posterior means of each fit differ from the reference by less than $`0.15`$ posterior standard deviations of the reference.

``` python
sample_dims = ["chain", "draw"]
reference = budget_idatas["Dense window adaptation", 1_000]["posterior"].to_dataset()

for idata in (adaptation_idata, start_idata):
    posterior = idata["posterior"].to_dataset()
    shift = (posterior.mean(sample_dims) - reference.mean(sample_dims)) / reference.std(
        sample_dims
    )

    # Largest shift of a posterior mean, in posterior standard deviations
    assert float(abs(shift).to_dataarray().max()) < 0.15
```

The next figure shows the sampling efficiency of the four configurations against the warmup budget, on logarithmic axes. The legend gives the values of each configuration in the order of the budgets, and a cross marks a fit with divergent transitions.

``` python
def efficiency(idata: xr.DataTree) -> float:
    """Compute the smallest bulk ESS per 1,000 gradients of the sampling phase."""
    stats = az.summary(idata, kind="diagnostics", round_to="none")
    return 1_000 * float(stats["ess_bulk"].min()) / float(idata["sample_stats"]["n_steps"].sum())


fig, ax = plt.subplots(figsize=(12, 6))

for name in kernel_options:
    idatas = [budget_idatas[name, num_warmup] for num_warmup in budgets]
    values = np.array([efficiency(idata) for idata in idatas])
    diverging = np.array([bool(has_divergences(idata).any()) for idata in idatas])
    label = f"{name}\n" + ", ".join(f"{value:.3g}" for value in values)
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

![](pathfinder_initialization_files/figure-html/_src-pathfinder_initialization-cell-14-output-1.png)

The order of the four configurations changes with the budget:

- With $`50`$ warmup steps the two Pathfinder ways are far ahead. The Pathfinder start has an efficiency of $`15.1`$ and the Pathfinder adaptation has $`10.7`$. The two window adaptations with a random start have less than $`0.1`$, and they are the only fits with divergent transitions.
- With $`200`$ warmup steps the default has caught up with the Pathfinder start: it has $`23.5`$ against $`21.2`$. With $`1{,}000`$ warmup steps the two are still close, with $`26.9`$ and $`24.9`$. With enough warmup the start does not matter.
- The Pathfinder adaptation gains little from a longer warmup: its efficiency goes from $`10.7`$ to $`13.2`$. The warmup only tunes its step size, and its metric stays as Pathfinder left it after at most $`30`$ iterations of the optimizer. With $`200`$ warmup steps the default is already ahead of it.
- The dense window adaptation is the worst of the four with $`50`$ warmup steps and the best with $`1{,}000`$, where it has $`172`$. With $`200`$ warmup steps it has $`23.5`$, as the default has. A dense metric of $`42`$ parameters has $`903`$ values, and the window adaptation needs many draws to estimate them.

So the best choice depends on the budget: a Pathfinder start for a short warmup, and the dense window adaptation for a long one.

## Discussion

For this model we measured four effects of the two ways to start NUTS from a Pathfinder fit:

- With $`50`$ warmup steps the default does not converge, and both ways do.
- With $`200`$ warmup steps and more, the Pathfinder start and the default are about equal. The start does not matter after a long warmup.
- The Pathfinder adaptation has the cheapest draws after a short warmup. It gains little from a longer warmup, because its metric is fixed.
- With $`1{,}000`$ warmup steps the dense window adaptation is far ahead of the other three.

Three rules follow for another model:

- When the warmup must be short, start NUTS from a Pathfinder fit. The Pathfinder start was the more efficient of the two ways at every budget, because the window adaptation still tunes the metric.
- When the warmup is long and the parameters are correlated, `is_mass_matrix_diagonal=False` gives a better metric than Pathfinder.
- After a short warmup, check $`\hat{R}`$, the effective sample size and the leapfrog steps per draw before you use the draws.

The numbers above count the gradients of the sampling phase. The run of Pathfinder is an extra cost of the warmup for both ways.

The Pathfinder adaptation has three more limits. BlackJAX runs its Pathfinder with fixed settings, where [blackro.pathfinder](../../reference/vi.pathfinder.md#blackro.vi.pathfinder) takes them as arguments, for example `maxiter` for the iterations of the optimizer. Its metric is dense, so a model with $`d`$ parameters needs $`d (d + 1) / 2`$ values for it. And BlackJAX gives the adaptation options for several paths and for chains that share one metric (`n_paths` and `num_chains`). Their results do not have the form that the kernel of BlackRo takes, and `MCMC.run` raises an error for them.

These results are for one simulated data set and a posterior with $`42`$ parameters. The sizes of the effects change with the model, so repeat the comparison on a model of your own.
