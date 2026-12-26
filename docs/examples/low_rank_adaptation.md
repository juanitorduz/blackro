# Low-rank mass matrix adaptation in the style of nutpie

NUTS has a tuning parameter with a large effect on its cost, the **mass matrix**. The sampler is efficient when the inverse of the mass matrix is close to the covariance of the posterior, and the warmup phase estimates it from the first draws. This notebook compares three estimators of BlackJAX:

- **Diagonal**: one variance per parameter. It is the default of `blackjax.window_adaptation` and of [`blackro.nuts`](../../reference/mcmc.nuts.md). It cannot represent a correlation.
- **Dense**: the full covariance matrix. It represents every correlation, and it needs many warmup draws to estimate all of them.
- **Low-rank**: a diagonal matrix with a correction in a few directions. It is an option of [nutpie](https://github.com/pymc-devs/nutpie), whose default is a diagonal matrix. [Seyboldt, Carlson and Carpenter (2026)](https://arxiv.org/abs/2603.18845) describe it. BlackJAX has it as `blackjax.window_adaptation_low_rank`.

In this notebook we fit one model with the three adaptations through [BlackRo](https://github.com/juanitorduz/blackro). The posterior of the model is strongly correlated in a few directions. We compare the convergence of the chains, the efficiency of the sampler and the time of a fit. We then look at the correlation in the posterior draws, read the tuned mass matrix from the fitted `MCMC` object, and check that it contains the directions that the model predicts. The last section before the discussion gives the cost of the dense adaptation for a large model.

The comparison of the three adaptations follows the chapter [Low-Rank Mass Matrix Adaptation](https://blackjax-devs.github.io/sampling-book/algorithms/low-rank-mass-matrix/) of the Sampling Book of BlackJAX. The low-rank fit uses two parts of nutpie that BlackJAX has ported: the estimator of the mass matrix and the schedule of the warmup. It is not the complete warmup of nutpie, which also keeps the draws of the previous window and updates the mass matrix at every draw. BlackJAX has this as the option `buffer_policy="accumulating"`. We do not use it: in BlackJAX 1.7.1 it converts a traced value in Python, and the kernel cannot run such an adaptation (see the Notes of [`BlackJAXKernel`](../../reference/mcmc.BlackJAXKernel.md)). The notebook [Getting started](getting_started.md) introduces the kernels of BlackRo.

## Prepare notebook

The low-rank adaptation inverts matrices whose eigenvalues differ by many orders of magnitude, and BlackJAX recommends double precision for it, so we call `numpyro.enable_x64`. BlackJAX starts the JAX backend when it is imported, so this call and the call to `numpyro.set_host_device_count` come before the import of `blackjax` and `blackro`. All randomness comes from one key, `rng_key`, which we split before every use.

``` python
import warnings

# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")

import numpyro

numpyro.set_host_device_count(n=4)
numpyro.enable_x64()

import time
from functools import partial

import arviz as az
import blackjax
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import xarray as xr
from blackjax.adaptation.low_rank_adaptation import build_growing_window_schedule
from jax import random
from jax.flatten_util import ravel_pytree
from numpyro.handlers import condition, do
from numpyro.infer import MCMC, Predictive

import blackro

az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"

%config InlineBackend.figure_format = "retina"

rng_key = random.key(seed=42)
```

## Model

We model the logarithm of the weekly sales of $`40`$ products in $`60`$ stores. There is one observation per pair of store and product, so there are $`n = 2{,}400`$ observations. The model has one intercept per store and one intercept per product. This is a model with **crossed varying intercepts**. For store $`i`$ and product $`p`$, with outcome $`y_{ip}`$:

``` math
\begin{align*}
y_{ip} &\sim \text{Normal}(\mu + a_i + b_p, \sigma) \\
a_i &\sim \text{Normal}(0, \tau_a) \\
b_p &\sim \text{Normal}(0, \tau_b)
\end{align*}
```

Here $`\mu`$ is the global intercept, $`a_i`$ is the effect of store $`i`$, $`b_p`$ is the effect of product $`p`$, $`\tau_a`$ and $`\tau_b`$ are the scales of the two groups of effects, and $`\sigma`$ is the noise scale. The priors are:

``` math
\mu \sim \text{Normal}(0, 5)
```

``` math
\tau_a \sim \text{HalfNormal}(1)
```

``` math
\tau_b \sim \text{HalfNormal}(1)
```

``` math
\sigma \sim \text{HalfNormal}(1)
```

The outcome is on the log scale, where a difference of $`1`$ is a factor of about $`2.7`$ in sales. A scale of $`5`$ for $`\mu`$ covers every plausible average. A prior scale of $`1`$ for $`\tau_a`$ and $`\tau_b`$ allows stores and products that differ by more than a factor of ten, and the $`60`$ and $`40`$ effects inform these two scales well. The prior of $`\sigma`$ puts most of its mass below $`2`$, which is a factor of about $`7`$ in sales and so a wide range for the noise.

The model has $`d = 1 + 60 + 40 + 3 = 104`$ parameters.

``` python
def model(store_idx: jax.Array, product_idx: jax.Array, n_stores: int, n_products: int) -> None:
    """Crossed varying intercepts with a normal likelihood.

    Parameters
    ----------
    store_idx
        Store of each observation, with shape `(n_obs,)`.
    product_idx
        Product of each observation, with shape `(n_obs,)`.
    n_stores
        Number of stores.
    n_products
        Number of products.
    """
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    tau_a = numpyro.sample("tau_a", dist.HalfNormal(1.0))
    tau_b = numpyro.sample("tau_b", dist.HalfNormal(1.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))

    with numpyro.plate("stores", n_stores):
        a = numpyro.sample("a", dist.Normal(0.0, tau_a))

    with numpyro.plate("products", n_products):
        b = numpyro.sample("b", dist.Normal(0.0, tau_b))

    with numpyro.plate("data", store_idx.shape[0]):
        numpyro.sample("obs", dist.Normal(mu + a[store_idx] + b[product_idx], sigma))
```

## Data

We simulate the data from the model itself, in two steps:

- The `do` handler of NumPyro fixes the four global parameters at values that we choose: $`\mu = 2`$, $`\tau_a = 1`$, $`\tau_b = 1`$ and $`\sigma = 0.5`$.
- `Predictive` draws once from the model with these fixed values. One draw has the $`60`$ store effects, the $`40`$ product effects and the $`2{,}400`$ outcomes. We keep the outcomes, which the model calls `obs`.

The model is therefore correct for its data, so a wrong model cannot be the cause of a problem in the fits below.

``` python
n_stores = 60
n_products = 40

# Store and product of every observation, (n_stores * n_products,)
store_idx = jnp.repeat(jnp.arange(n_stores), n_products)
product_idx = jnp.tile(jnp.arange(n_products), n_stores)

# Model with the four global parameters fixed
true_parameters = {"mu": 2.0, "tau_a": 1.0, "tau_b": 1.0, "sigma": 0.5}
simulator = Predictive(do(model, data=true_parameters), num_samples=1, return_sites=["obs"])

# One draw of the outcome, (n_stores * n_products,)
rng_key, rng_subkey = random.split(rng_key)
y = simulator(rng_subkey, store_idx, product_idx, n_stores, n_products)["obs"][0]
```

The next figure shows the outcome as a matrix, with one row per store and one column per product.

``` python
fig, ax = plt.subplots()
image = ax.imshow(y.reshape(n_stores, n_products), aspect="auto", cmap="viridis")
ax.grid(visible=False)
fig.colorbar(image, ax=ax, label="log sales")
ax.set(xlabel="product", ylabel="store")
ax.set_title(
    f"Simulated log sales of {n_stores} stores and {n_products} products", fontweight="bold"
);
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-5-output-1.png)

The matrix has horizontal and vertical stripes. A horizontal stripe is a store that sells more, or less, of every product. A vertical stripe is a product that sells more, or less, in every store. The log sales go from about $`-2`$ to $`7.3`$, so the effects of the stores and of the products are large next to the noise scale of $`0.5`$.

## Why the posterior is correlated

Before we fit the model, we look at the shape of its posterior, because this shape decides how well each adaptation works.

The likelihood contains the intercept and the effects only as the sum $`\mu + a_i + b_p`$. Add a constant $`c`$ to $`\mu`$ and subtract it from every store effect:

``` math
(\mu + c) + (a_i - c) + b_p = \mu + a_i + b_p
```

The likelihood does not change. Only the prior of the store effects, which pulls them toward zero, limits $`c`$. So the data fix each sum $`\mu + a_i`$ well, with $`40`$ observations per store, but they say much less about $`\mu`$ alone. In the posterior the $`60`$ store effects move together, and $`\mu`$ moves against them. The same argument holds for the $`40`$ product effects.

The posterior is therefore wide in two directions and narrow in the others. Each wide direction is a combination of many parameters, so no rescaling of single parameters removes it. A sampler that does not know these directions needs a small step size for the narrow ones, and then many steps to cross the wide ones.

Both wide directions consist of three moves: a change of $`\mu`$, the same change of all store effects, and the same change of all product effects. We call them the three **level moves**. One more combination of the level moves matters, and it is very narrow: the sum $`\mu + \bar{a} + \bar{b}`$, where $`\bar{a}`$ is the mean of the store effects and $`\bar{b}`$ is the mean of the product effects. This sum is the overall level of the log sales, and all $`2{,}400`$ observations inform it.

## Three adaptations

NUTS simulates the path of a particle, and it draws the momentum of the particle from $`\text{Normal}(0, M)`$, where $`M`$ is the mass matrix. When $`M^{-1}`$ is equal to the covariance of the posterior, the posterior looks like a standard normal distribution to the sampler: one step size fits every direction, and a short path crosses it. The three adaptations give $`M^{-1}`$ a different form:

- The diagonal adaptation estimates the variance of every parameter from the warmup draws. This is $`d = 104`$ numbers.
- The dense adaptation estimates the covariance matrix of the warmup draws. This is $`d (d + 1) / 2 = 5{,}460`$ numbers.
- The low-rank adaptation estimates a diagonal matrix and a correction of rank $`k`$:

``` math
M^{-1} = \text{diag}(s) \left(I + U (\Lambda - I) U^\top\right) \text{diag}(s)
```

Here $`s`$ is a vector with one scale per parameter, $`U`$ is a matrix with $`k`$ orthonormal columns, and $`\Lambda`$ is a diagonal matrix with the $`k`$ eigenvalues $`\lambda_1, \dots, \lambda_k`$. In the coordinates that $`s`$ rescales, this matrix gives the posterior the variance $`\lambda_j`$ along column $`j`$ of $`U`$ and the variance $`1`$ in every other direction. An eigenvalue above $`1`$ is a direction in which the posterior is wider than the scales $`s`$ say, and an eigenvalue below $`1`$ is a direction in which it is narrower. Two options control the correction:

- `max_rank` is the number of directions $`k`$. The default is $`10`$, which gives $`d (k + 1) + k = 1{,}154`$ numbers.
- `cutoff` is the smallest correction that the adaptation keeps. With the default of $`2`$, an eigenvalue between $`1/2`$ and $`2`$ is set to $`1`$, so its direction gets no correction.

The low-rank adaptation also differs in the information that it uses. The diagonal and the dense adaptation use the warmup draws alone. The low-rank adaptation uses the draws and the gradient of the log density at each draw, which NUTS computes in any case. It chooses $`s`$, $`U`$ and $`\Lambda`$ to minimize the **Fisher divergence**: the mean squared difference between the gradient of the log density of the transformed posterior and that of a standard normal distribution. Seyboldt, Carlson and Carpenter (2026) derive the estimator. For the scale of parameter $`m`$ the result is

``` math
s_m = \left(\frac{\text{Var}[\theta_m]}{\text{Var}[g_m]}\right)^{1/4}
```

Here $`\theta_m`$ is parameter $`m`$ on the unconstrained scale that NUTS uses, $`g_m`$ is the derivative of the log density with respect to $`\theta_m`$, and the two variances are over the warmup draws. For a normal posterior, $`1 / \text{Var}[g_m]`$ is the variance of $`\theta_m`$ when all other parameters are fixed. So $`s_m`$ lies between two standard deviations of $`\theta_m`$: the one in the posterior, and the smaller one when all other parameters are fixed.

In BlackRo the three adaptations are three ways to build the kernel:

- `blackro.nuts(model)` uses the diagonal adaptation.
- The options of the default adaptation are keywords of [blackro.nuts](../../reference/mcmc.nuts.md#blackro.mcmc.nuts), so `is_mass_matrix_diagonal=False` gives the dense adaptation.
- Any other adaptation is the argument `adaptation`: a function that takes the log density and returns a BlackJAX adaptation. BlackRo calls it with the log density of the model.

Every adaptation estimates the mass matrix in **windows**, which are blocks of consecutive warmup draws. Each window starts a new estimate, so the final mass matrix comes from the draws of the last window alone. The default is the schedule of Stan, which changes only the step size during the first $`75`$ steps and then estimates the mass matrix in windows that double in length. We give the low-rank adaptation the schedule of nutpie, `build_growing_window_schedule`. It estimates the mass matrix from the first draws: at first in windows of $`10`$ draws, and then in windows that start at $`80`$ draws and grow by a factor of $`1.5`$.

``` python
low_rank_adaptation = partial(
    blackjax.window_adaptation_low_rank,
    blackjax.nuts,
    schedule_fn=build_growing_window_schedule,
)

# Keywords of `blackro.nuts` for each adaptation
adaptations = {
    "diagonal": {},
    "dense": {"is_mass_matrix_diagonal": False},
    "low-rank": {"adaptation": low_rank_adaptation},
}
```

## Fit

The model function has no argument for the outcome. The `condition` handler of NumPyro fixes its site `obs` at the simulated outcome of *Data*, and we give the conditioned model to [blackro.nuts](../../reference/mcmc.nuts.md#blackro.mcmc.nuts).

We fit the model six times: with each of the three adaptations, and with a warmup of $`300`$ and of $`1{,}000`$ steps. `num_warmup` is the budget of the adaptation, so the two values show how many draws each adaptation needs. The budget of $`1{,}000`$ steps is the default of Stan. With $`300`$ steps the last window of the schedule of Stan has $`100`$ draws, which is about the number of parameters. Every fit has $`4`$ chains and $`1{,}000`$ draws per chain.

The extra field [num_steps](../../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.num_steps) is the number of leapfrog steps of each draw. A leapfrog step is one step of the path that NUTS simulates, and it costs one gradient of the log density, which is the main cost of NUTS.

We also measure the time of each fit with a clock around `mcmc.run`. With parallel chains `run` returns before the chains end, so we stop the clock only after `jax.block_until_ready` has waited for the draws.

``` python
# Model with the site `obs` fixed at the simulated outcome
conditioned_model = condition(model, data={"obs": y})
model_args = (store_idx, product_idx, n_stores, n_products)
fits = {}
seconds = {}

for num_warmup in (300, 1_000):
    for name, options in adaptations.items():
        mcmc = MCMC(
            blackro.nuts(conditioned_model, **options),
            num_warmup=num_warmup,
            num_samples=1_000,
            num_chains=4,
            progress_bar=False,
        )

        rng_key, rng_subkey = random.split(rng_key)
        start = time.perf_counter()
        mcmc.run(rng_subkey, *model_args, extra_fields=("num_steps",))
        jax.block_until_ready(mcmc.get_samples())
        seconds[name, num_warmup] = time.perf_counter() - start

        fits[name, num_warmup] = mcmc

idatas = {
    key: az.from_numpyro(mcmc, dims={"a": ["store"], "b": ["product"]})
    for key, mcmc in fits.items()
}
```

## Convergence

We first check the three fits with $`1{,}000`$ warmup steps. For each fit we compute four numbers over all $`104`$ parameters:

- the number of divergent transitions, which are steps where the simulation of NUTS failed
- the largest $`\hat{R}`$, which compares the chains: a value below $`1.01`$ means that they agree
- the smallest bulk effective sample size (ESS), which is the number of independent draws with the same information about the center of the posterior
- the average number of leapfrog steps per draw

The next figure shows the trace of the intercept $`\mu`$ for the three fits, with one color per chain. The title of each panel gives the adaptation on the left and the four numbers on the right.

``` python
def diagnose(idata: xr.DataTree) -> dict[str, float]:
    """Compute the convergence and the efficiency of a fit over all parameters."""
    summary = az.summary(idata, kind="diagnostics", round_to="none")
    n_steps = idata["sample_stats"]["n_steps"]
    return {
        "divergences": int(idata["sample_stats"]["diverging"].sum()),
        "r_hat": float(summary["r_hat"].max()),
        "ess": float(summary["ess_bulk"].min()),
        "steps_per_draw": float(n_steps.mean()),
        "ess_per_gradient": float(summary["ess_bulk"].min() / n_steps.sum()),
    }


diagnostics = {key: diagnose(idata) for key, idata in idatas.items()}

fig, axes = plt.subplots(nrows=3, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")

for ax, name in zip(axes, adaptations, strict=True):
    numbers = diagnostics[name, 1_000]
    # (n_draws, n_chains), so that every chain is one line
    ax.plot(idatas[name, 1_000]["posterior"]["mu"].to_numpy().T, linewidth=0.8)
    ax.set(ylabel=r"$\mu$")
    ax.set_title(f"{name.capitalize()} adaptation", loc="left", fontsize=12, fontweight="bold")
    ax.set_title(
        f"{numbers['divergences']} divergences, largest r_hat {numbers['r_hat']:.3f}, "
        f"smallest bulk ESS {numbers['ess']:,.0f}, "
        f"{numbers['steps_per_draw']:.1f} leapfrog steps per draw",
        loc="right",
        fontsize=12,
    )

axes[-1].set(xlabel="draw")
fig.suptitle(r"Trace of the intercept $\mu$ after 1,000 warmup steps", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-8-output-1.png)

No fit has a divergence, but the three traces differ:

- With the diagonal adaptation the chains drift slowly, and a chain stays above or below the others for a hundred draws or more. The largest $`\hat{R}`$ is $`1.061`$. The smallest bulk ESS is $`53`$, so for the worst parameter the $`4{,}000`$ draws hold the information of $`53`$ independent ones. A draw costs $`31.1`$ leapfrog steps.
- With the dense adaptation the four chains overlap from the first draw. The largest $`\hat{R}`$ is $`1.003`$. The smallest bulk ESS is $`5{,}302`$, which is above the number of draws: this occurs when consecutive draws of NUTS are negatively correlated. A draw costs $`14.8`$ leapfrog steps.
- With the low-rank adaptation the chains overlap too. The largest $`\hat{R}`$ is $`1.002`$. The smallest bulk ESS is $`1{,}583`$. A draw costs $`10.3`$ leapfrog steps.

The dense and the low-rank fit have converged, and the diagonal fit has not. Its trace shows the problem of *Why the posterior is correlated*: the mass matrix does not represent the wide directions, so NUTS takes many small steps and $`\mu`$ still moves slowly.

## Efficiency

We measure the efficiency of a fit as the **effective sample size per gradient evaluation**: the smallest bulk ESS over all parameters, divided by the number of leapfrog steps of the $`4{,}000`$ draws. It is the number of independent draws that one gradient gives, for the parameter that mixes worst.

The number covers the sampling phase only, because the kernel does not return the leapfrog steps of the warmup. So it measures the quality of the tuned mass matrix, and not the total cost of a fit, which is the subject of *Fitting time* below. The Sampling Book counts the warmup steps too, and it uses the mean ESS, so its numbers do not compare with ours.

The next figure shows the efficiency of the six fits on a logarithmic axis. On this axis one grid line is a factor of ten, and the length of a bar is not proportional to its value. The label of each bar gives its value, the largest $`\hat{R}`$ of the fit and the average number of leapfrog steps per draw.

``` python
def plot_fits(
    ax: plt.Axes, values: dict[tuple[str, int], float], labels: dict[tuple[str, int], str]
) -> None:
    """Draw one bar per fit, grouped by adaptation, with one color per warmup budget."""
    positions = np.arange(len(adaptations))

    for offset, num_warmup in zip((-0.2, 0.2), (300, 1_000), strict=True):
        bars = ax.barh(
            positions + offset,
            [values[name, num_warmup] for name in adaptations],
            height=0.38,
            label=f"{num_warmup:,} warmup steps",
        )
        ax.bar_label(bars, labels=[labels[name, num_warmup] for name in adaptations], padding=4)

    ax.set_yticks(positions, list(adaptations))
    ax.invert_yaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))


efficiency = {key: numbers["ess_per_gradient"] for key, numbers in diagnostics.items()}
efficiency_labels = {
    key: f"{numbers['ess_per_gradient']:.2g} (r_hat {numbers['r_hat']:.2f}, "
    f"{numbers['steps_per_draw']:.0f} steps per draw)"
    for key, numbers in diagnostics.items()
}

fig, ax = plt.subplots(figsize=(12, 6))
plot_fits(ax, efficiency, efficiency_labels)
ax.set_xscale("log")
# One decade left of the shortest bar, and two decades right of the longest one for its label
ax.set_xlim(min(efficiency.values()) / 10, 100 * max(efficiency.values()))
ax.set(xlabel="smallest bulk ESS per gradient evaluation of the sampling phase (log scale)")
ax.set_title("Efficiency of NUTS with three mass matrix adaptations", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-9-output-1.png)

The diagonal adaptation is far below the other two, and the order of the dense and the low-rank adaptation depends on the warmup budget:

- The diagonal adaptation gives $`0.00014`$ effective draws per gradient with $`300`$ warmup steps and $`0.00042`$ with $`1{,}000`$. The largest $`\hat{R}`$ of the two fits is $`1.12`$ and $`1.06`$, so the two values are rough estimates. They are about two orders of magnitude below the values of the low-rank adaptation. A longer warmup does not repair this, because no diagonal matrix represents a correlation.
- The dense adaptation depends on the budget. With $`300`$ warmup steps it gives $`0.009`$, and a draw costs $`96`$ leapfrog steps. With $`1{,}000`$ warmup steps it gives $`0.089`$, the best value of the six fits, and a draw costs $`15`$ leapfrog steps.
- The low-rank adaptation gives $`0.023`$ with $`300`$ warmup steps and $`0.039`$ with $`1{,}000`$, and a draw costs $`13`$ and $`10`$ leapfrog steps. With the short warmup it is $`2.6`$ times as efficient as the dense adaptation. With the long warmup the dense adaptation is $`2.3`$ times as efficient in the sampling phase.

The number of draws in the last window explains the dense result. With $`300`$ warmup steps this window has $`100`$ draws for $`104`$ parameters. A covariance matrix from fewer draws than parameters has directions without variance. The adaptation shrinks the estimate toward a small multiple of the identity matrix, and only this regularization makes it usable. With $`1{,}000`$ warmup steps the last window has $`500`$ draws, which is enough for this model.

The low-rank adaptation looks for ten directions only and has the gradient at every draw, so the short warmup costs it less: its efficiency falls by a factor of $`1.7`$, and the efficiency of the dense adaptation falls by a factor of $`10`$. Its last window has $`165`$ draws with the short warmup and $`350`$ draws with the long one.

### Fitting time

The efficiency leaves out two costs: the gradients of the warmup, and the work that the sampler does with the mass matrix in every draw and in every leapfrog step. The time of a fit contains both. It is the time from the call of `mcmc.run` until the draws are ready, on the computer that ran this notebook, and it covers the compilation, the warmup and the sampling. The next figure shows the time of the six fits, with the seconds as the label of each bar.

``` python
fig, ax = plt.subplots(figsize=(12, 6))
plot_fits(ax, seconds, {key: f"{value:.1f} s" for key, value in seconds.items()})
# Room for the label of the longest bar
ax.set_xlim(right=1.1 * max(seconds.values()))
ax.set(xlabel="time of the fit (seconds)")
ax.set_title("Time of the six fits", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-10-output-1.png)

The two dense fits take the longest: $`10.0`$ seconds with $`300`$ warmup steps and $`5.6`$ seconds with $`1{,}000`$. The diagonal and the low-rank fits take between $`3.5`$ and $`5.3`$ seconds each. The order of these four times changes from one execution of this notebook to the next, so we do not rank them. The diagonal fits use more than three times as many leapfrog steps per draw as the low-rank fits ($`48`$ against $`13`$, and $`31`$ against $`10`$), and they do not take three times as long: the times are $`4.1`$ against $`4.6`$ seconds, and $`5.3`$ against $`3.5`$ seconds. So a large part of these four times is a cost that does not depend on the number of leapfrog steps, such as the compilation.

The next figure puts the two measures together, with one point per fit. The horizontal axis is the time of the fit, and the vertical axis is the efficiency, on a logarithmic axis as before. The color is the warmup budget, as in the two figures above, and the label of each point is the adaptation. A fit in the upper left corner is fast and efficient.

``` python
fig, ax = plt.subplots(figsize=(12, 6))

for color, num_warmup in zip(("C0", "C1"), (300, 1_000), strict=True):
    ax.scatter(
        [seconds[name, num_warmup] for name in adaptations],
        [efficiency[name, num_warmup] for name in adaptations],
        color=color,
        s=150,
        label=f"{num_warmup:,} warmup steps",
    )

    for name in adaptations:
        ax.annotate(
            name,
            (seconds[name, num_warmup], efficiency[name, num_warmup]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
        )

ax.set_yscale("log")
# Room for the label of the point with the longest time
ax.set_xlim(right=1.1 * max(seconds.values()))
ax.set(xlabel="time of the fit (seconds)", ylabel="ESS per gradient evaluation (log scale)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set_title("Efficiency against the time of the six fits", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-11-output-1.png)

Only the low-rank adaptation gives a fit that is fast and efficient with both warmup budgets:

- The two diagonal fits are at the bottom of the figure. They take $`4.1`$ and $`5.3`$ seconds, and their efficiency is about two orders of magnitude below that of the low-rank fits.
- The dense fit with $`300`$ warmup steps is the point at the far right, at $`10.0`$ seconds, and it is below both low-rank fits. It is the slowest fit because each of its draws costs $`96`$ leapfrog steps. For the dense adaptation the longer warmup gives the shorter fit.
- The dense fit with $`1{,}000`$ warmup steps is the highest point, and it is to the right of both low-rank fits. The efficiency counts the gradients of the sampling phase only. The time also contains the warmup, where the mass matrix is not yet tuned, and the work with the dense matrix in every draw and in every leapfrog step. The longer fit also gives more information: its $`4{,}000`$ draws have a smallest bulk ESS of $`5{,}302`$, against $`1{,}583`$ for the low-rank fit in *Convergence*.
- The two low-rank fits are in the upper left part of the figure. They take $`4.6`$ and $`3.5`$ seconds, and their efficiency is $`0.023`$ and $`0.039`$.

The next two sections show the reason for these differences, first in the posterior draws and then in the tuned mass matrix.

## The level moves in the posterior draws

The section *Why the posterior is correlated* predicts that $`\mu`$ and the effects move against each other. We check this in the draws of the low-rank fit with $`1{,}000`$ warmup steps. The next figure shows $`\mu`$ against $`\bar{a} + \bar{b}`$, the sum of the mean store effect and the mean product effect, with one point per draw. The title gives the correlation of the two, the label of the horizontal axis gives the standard deviation of $`\mu`$, and the text in the figure gives the standard deviation of the sum $`\mu + \bar{a} + \bar{b}`$.

``` python
posterior = idatas["low-rank", 1_000]["posterior"]
mu_draws = posterior["mu"].to_numpy().ravel()
# Mean store effect plus mean product effect of every draw, (n_chains * n_draws,)
mean_effects = (posterior["a"].mean("store") + posterior["b"].mean("product")).to_numpy().ravel()
correlation = np.corrcoef(mu_draws, mean_effects)[0, 1]

fig, ax = plt.subplots()
ax.scatter(mu_draws, mean_effects, color="C0", alpha=0.2, s=8)
ax.text(
    0.05,
    0.05,
    rf"sd of $\mu + \bar{{a}} + \bar{{b}}$: {(mu_draws + mean_effects).std():.4f}",
    transform=ax.transAxes,
)
ax.set(xlabel=rf"$\mu$ (sd {mu_draws.std():.3f})", ylabel=r"$\bar{a} + \bar{b}$")
ax.set_title(
    f"Posterior draws of the low-rank fit (correlation {correlation:.4f})", fontweight="bold"
);
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-12-output-1.png)

The points lie on a line. The intercept $`\mu`$ has a posterior standard deviation of $`0.191`$, and its correlation with $`\bar{a} + \bar{b}`$ is $`-0.9986`$. The sum $`\mu + \bar{a} + \bar{b}`$ has a standard deviation of $`0.0101`$, which is $`19`$ times smaller. The data fix the overall level, and they do not fix how it splits into $`\mu`$ and the two mean effects. A diagonal mass matrix has one scale for $`\mu`$ and one for each effect, so it cannot represent this line.

## The tuned mass matrix

The kernel keeps the tuned parameters of each chain in its state, so `mcmc.last_state.parameters` holds the tuned mass matrix. For the low-rank adaptation it has the three parts of the formula in *Three adaptations*: `sigma` is the vector of scales $`s`$, `U` is the matrix of directions, and `lam` holds the eigenvalues $`\lambda_j`$.

The adaptation must find wide and narrow directions that consist of the three level moves. We check this with one number per direction, the **share of the level moves**. A column of $`U`$ is a direction in the rescaled coordinates, so we multiply it by $`s`$ to get the direction in the parameters. The share is the squared length of the part of this direction that the three level moves explain, divided by its total squared length. It is $`1`$ for a direction that consists only of level moves and $`0`$ for a direction that has none.

BlackJAX flattens the parameters to one vector with `ravel_pytree`. We use the same function to find the three level moves in this vector.

``` python
low_rank_state = fits["low-rank", 1_000].last_state
metric = low_rank_state.parameters["inverse_mass_matrix"]

# Position of one chain with all parameters at zero
zeros = jax.tree.map(lambda leaf: jnp.zeros_like(leaf[0]), low_rank_state.z)

# Unit vectors of the three level moves, (3, d)
level_moves = jnp.stack(
    [ravel_pytree({**zeros, name: jnp.ones_like(zeros[name])})[0] for name in ("mu", "a", "b")]
)
level_moves = level_moves / jnp.linalg.norm(level_moves, axis=1, keepdims=True)

# Unit directions of the correction in the parameters, (n_chains, d, max_rank)
directions = metric.sigma[:, :, None] * metric.U
directions = directions / jnp.linalg.norm(directions, axis=1, keepdims=True)

# Share of the level moves in each direction, (n_chains, max_rank)
share = (jnp.einsum("md,cdk->cmk", level_moves, directions) ** 2).sum(axis=1)

# Sort the eigenvalues of each chain in decreasing order, and the shares with them
order = jnp.argsort(-metric.lam, axis=1)
eigenvalues = np.take_along_axis(np.asarray(metric.lam), np.asarray(order), axis=1)
share = np.take_along_axis(np.asarray(share), np.asarray(order), axis=1)
rank = np.broadcast_to(np.arange(1, eigenvalues.shape[1] + 1), eigenvalues.shape)
```

The next figure shows the ten eigenvalues of each of the four chains, in decreasing order, with the band between $`1/2`$ and $`2`$ that gets no correction. The color separates three groups: the wide directions with a share of the level moves above $`0.5`$, the narrow directions with a share above $`0.5`$, and all other directions. The legend gives the range of the eigenvalues and of the share in each group.

``` python
is_level_move = share > 0.5
is_wide = eigenvalues > 1.0

fig, ax = plt.subplots(figsize=(12, 6))
ax.axhspan(0.5, 2.0, color="black", alpha=0.15, label="no correction (1/2 to 2)")

for group, color, label in (
    (is_level_move & is_wide, "C1", "wide level moves"),
    (is_level_move & ~is_wide, "C2", "narrow level move"),
    (~is_level_move, "C0", "other directions"),
):
    values, shares = eigenvalues[group], share[group]
    ax.scatter(
        rank[group],
        values,
        color=color,
        label=(
            rf"{label}: $\lambda$ {values.min():.2f} to {values.max():.2f},"
            f"\nshare {shares.min():.2f} to {shares.max():.2f}"
        ),
    )

ax.set_yscale("log")
ax.set_xticks(rank[0])
ax.set(xlabel="eigenvalue, in decreasing order", ylabel=r"$\lambda$")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set_title("Eigenvalues of the low-rank correction, four chains", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-14-output-1.png)

The adaptation found the directions of the level moves, and the four chains agree:

- Two eigenvalues are far above the band, between $`56`$ and $`77`$. Their directions are the two wide ones. They consist of level moves only: the share is $`1.00`$.
- One eigenvalue is far below the band, between $`0.05`$ and $`0.07`$. Its direction is the narrow one of the overall level, with a share of $`0.91`$ to $`0.93`$.
- The other seven eigenvalues are between $`0.39`$ and $`0.49`$, just below the band, and their directions have a share of $`0.00`$. They are not special directions. The scale $`s_m`$ of an effect lies between its posterior standard deviation, which the level moves make large, and its standard deviation when all other parameters are fixed. So the posterior is narrower than $`s`$ says in the directions without level moves, and the adaptation uses its seven free directions for seven of them.

A diagonal matrix cannot represent the two wide directions and the narrow one. This is the reason for the result of *Convergence*.

## Cost of the dense adaptation for large models

The model of this notebook has $`d = 104`$ parameters. At this size the dense adaptation is affordable, and after $`1{,}000`$ warmup steps it gave the best sampler. With more parameters its cost grows faster than the cost of the low-rank adaptation with $`k`$ directions, in four ways:

- **Memory**: the dense matrix has $`d^2`$ entries, and the low-rank matrix has $`d (k + 1) + k`$ numbers. For $`d = 10{,}000`$ and $`k = 10`$ this is $`10^8`$ entries against $`110{,}010`$ numbers. In double precision one copy of the dense matrix takes $`0.8`$ GB, and BlackJAX keeps several copies for each chain during the warmup. The low-rank adaptation also keeps the draws and the gradients of one window, which are a few hundred vectors of length $`d`$.
- **Leapfrog steps**: every leapfrog step multiplies $`M^{-1}`$ by the momentum. This costs $`d^2`$ operations with the dense matrix and about $`d k`$ operations with the low-rank matrix.
- **Momentum**: to draw the momentum from $`\text{Normal}(0, M)`$, the sampler needs a triangular matrix $`L`$ with $`L L^\top = M^{-1}`$, the **Cholesky factor**. To compute it costs on the order of $`d^3`$ operations. The warmup of BlackJAX 1.7.1 computes it again for every draw. The sampling phase of these fits does the same, because the kernel of BlackRo keeps the tuned matrix in its state and builds the sampler from it at every draw. The low-rank matrix needs no such factor: the sampler computes the momentum from $`s`$, $`U`$ and $`\Lambda`$ in about $`d k`$ operations. At the end of each window the low-rank adaptation computes a singular value decomposition of the draws and of the gradients of the window, at a cost in proportion to $`d`$.
- **Warmup draws**: a covariance matrix of full rank needs more draws than parameters. So the last window, and with it the warmup, must grow with $`d`$.

So the first three costs are quadratic or cubic in $`d`$ for the dense adaptation, and linear in $`d`$ for the low-rank adaptation.

## Discussion

We fitted a model with crossed varying intercepts with three adaptations of the mass matrix of NUTS. Its posterior has two wide directions and one narrow direction, and each of them combines the intercept with all effects of a group. The fits show three results:

- The diagonal adaptation, the default, did not converge in $`1{,}000`$ draws per chain with either warmup budget. The fit of *Convergence* gave no divergence, so only $`\hat{R}`$ and the ESS show the problem.
- The dense adaptation gave the most efficient sampler after $`1{,}000`$ warmup steps, and a poor one after $`300`$. Its two fits took the longest, and *Cost of the dense adaptation for large models* shows how its cost grows with the size of the model.
- The low-rank adaptation gave an efficient sampler with both budgets, and its tuned mass matrix contains the directions that the structure of the model predicts.

These results have limits:

- They come from one model with $`104`$ parameters and from one seed. Seyboldt, Carlson and Carpenter (2026) compare the estimators on $`114`$ models of the model database posteriordb. There the low-rank estimator is better than the diagonal estimators of Stan and PyMC by a median factor of $`4`$.
- The efficiency covers the sampling phase only. The times are those of one execution on one computer, and they contain the compilation.
- A mass matrix is one linear change of coordinates for the whole posterior. It corrects correlations, as in this model. It does not correct a posterior whose scales change from place to place, such as the funnel of a hierarchical model with few observations per group. Such a model needs another parameterization.

The reference has more on the two arguments that this notebook used:

- [`blackro.nuts`](../../reference/mcmc.nuts.md) lists the options of the default adaptation.
- [`BlackJAXKernel`](../../reference/mcmc.BlackJAXKernel.md) documents how the kernel calls an adaptation, and the tuned parameters that it keeps in its state.
