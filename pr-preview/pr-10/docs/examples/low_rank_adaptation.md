# Low-rank mass matrix adaptation in the style of nutpie

NUTS has a tuning parameter with a large effect on its cost, the **mass matrix**. The sampler is efficient when the inverse of the mass matrix is close to the covariance of the posterior, and the warmup phase estimates it from the first draws. This notebook compares three estimators of BlackJAX:

- **Diagonal**: one variance per parameter. It is the default of `blackjax.window_adaptation` and of [`blackro.nuts`](../../reference/mcmc.nuts.md). It cannot represent a correlation.
- **Dense**: the full covariance matrix. It represents every correlation, and it needs many warmup draws to estimate all of them.
- **Low-rank**: a diagonal matrix with a correction in a few directions. It is an option of [nutpie](https://github.com/pymc-devs/nutpie), whose default is a diagonal matrix. [Seyboldt, Carlson and Carpenter (2026)](https://arxiv.org/abs/2603.18845) describe it. BlackJAX has it as `blackjax.window_adaptation_low_rank`.

In this notebook we fit one model with the three adaptations through [BlackRo](https://github.com/juanitorduz/blackro). The posterior of the model is strongly correlated in a few directions. We compare the convergence of the chains and the efficiency of the sampler, which is the effective sample size per gradient evaluation. We then read the tuned mass matrix from the fitted `MCMC` object, and check that it contains the directions that the model predicts.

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
from numpyro.infer import MCMC

import blackro

az.style.use("arviz-darkgrid")
plt.rcParams["figure.figsize"] = [10, 6]
plt.rcParams["figure.dpi"] = 100
plt.rcParams["figure.facecolor"] = "white"

%config InlineBackend.figure_format = "retina"

rng_key = random.key(seed=42)
```

## Data

We simulate the logarithm of the weekly sales of $`40`$ products in $`60`$ stores. There is one observation per pair of store and product, so there are $`n = 2{,}400`$ observations. The log sales of product $`p`$ in store $`i`$ is the sum of four terms: an intercept of $`2.0`$, an effect of the store, an effect of the product, and noise with scale $`0.5`$. The store effects and the product effects are draws from a standard normal distribution. The data are simulated, so we know the structure that the model must recover.

``` python
n_stores = 60
n_products = 40
mu_true = 2.0
sigma_true = 0.5

rng_key, rng_subkey_a, rng_subkey_b, rng_subkey_noise = random.split(rng_key, 4)

# True effects, (n_stores,) and (n_products,)
a_true = random.normal(rng_subkey_a, (n_stores,))
b_true = random.normal(rng_subkey_b, (n_products,))

# One observation per pair of store and product, (n_stores, n_products)
log_sales = (
    mu_true
    + a_true[:, None]
    + b_true[None, :]
    + sigma_true * random.normal(rng_subkey_noise, (n_stores, n_products))
)

# Long format: the store and the product of every observation, (n_stores * n_products,)
store_idx = jnp.repeat(jnp.arange(n_stores), n_products)
product_idx = jnp.tile(jnp.arange(n_products), n_stores)
y = log_sales.ravel()
```

The next figure shows the outcome as a matrix, with one row per store and one column per product.

``` python
fig, ax = plt.subplots()
image = ax.imshow(log_sales, aspect="auto", cmap="viridis")
ax.grid(visible=False)
fig.colorbar(image, ax=ax, label="log sales")
ax.set(xlabel="product", ylabel="store")
ax.set_title(
    f"Simulated log sales of {n_stores} stores and {n_products} products", fontweight="bold"
);
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-4-output-1.png)

The matrix has horizontal and vertical stripes. A horizontal stripe is a store that sells more, or less, of every product. A vertical stripe is a product that sells more, or less, in every store. The log sales go from about $`-2`$ to $`7.5`$, so the effects of the stores and of the products are large next to the noise scale of $`0.5`$.

## Model

The model has one intercept per store and one intercept per product. This is a model with **crossed varying intercepts**. For store $`i`$ and product $`p`$, with outcome $`y_{ip}`$:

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
def model(
    store_idx: jax.Array,
    product_idx: jax.Array,
    n_stores: int,
    n_products: int,
    y: jax.Array | None = None,
) -> None:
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
    y
        Outcome with shape `(n_obs,)`, or `None` to draw from the prior predictive.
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
        numpyro.sample("obs", dist.Normal(mu + a[store_idx] + b[product_idx], sigma), obs=y)
```

### Why the posterior is correlated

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

We fit the model six times: with each of the three adaptations, and with a warmup of $`300`$ and of $`1{,}000`$ steps. `num_warmup` is the budget of the adaptation, so the two values show how many draws each adaptation needs. The budget of $`1{,}000`$ steps is the default of Stan. With $`300`$ steps the last window of the schedule of Stan has $`100`$ draws, which is about the number of parameters. Every fit has $`4`$ chains and $`1{,}000`$ draws per chain.

The extra field [num_steps](../../reference/blackro.mcmc.KernelState.num_steps.md) is the number of leapfrog steps of each draw. A leapfrog step is one step of the path that NUTS simulates, and it costs one gradient of the log density, which is the main cost of NUTS.

``` python
model_args = (store_idx, product_idx, n_stores, n_products, y)
fits = {}

for num_warmup in (300, 1_000):
    for name, options in adaptations.items():
        mcmc = MCMC(
            blackro.nuts(model, **options),
            num_warmup=num_warmup,
            num_samples=1_000,
            num_chains=4,
            progress_bar=False,
        )

        rng_key, rng_subkey = random.split(rng_key)
        mcmc.run(rng_subkey, *model_args, extra_fields=("num_steps",))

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

The next figure shows the trace of the intercept $`\mu`$ for the three fits, with one color per chain. The title of each panel gives the four numbers.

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
    ax.set_title(
        f"{name}: {numbers['divergences']} divergences, largest r_hat {numbers['r_hat']:.3f}, "
        f"smallest bulk ESS {numbers['ess']:,.0f}, "
        f"{numbers['steps_per_draw']:.1f} leapfrog steps per draw",
        fontsize=12,
    )

axes[-1].set(xlabel="draw")
fig.suptitle(r"Trace of the intercept $\mu$ after 1,000 warmup steps", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-8-output-1.png)

No fit has a divergence, but the three traces differ:

- With the diagonal adaptation the chains drift slowly, and a chain stays above or below the others for a hundred draws or more. The largest $`\hat{R}`$ is $`1.058`$. The smallest bulk ESS is $`75`$, so for the worst parameter the $`4{,}000`$ draws hold the information of $`75`$ independent ones. A draw costs $`48.6`$ leapfrog steps.
- With the dense adaptation the four chains overlap from the first draw. The largest $`\hat{R}`$ is $`1.004`$. The smallest bulk ESS is $`5{,}511`$, which is above the number of draws: this occurs when consecutive draws of NUTS are negatively correlated. A draw costs $`15.0`$ leapfrog steps.
- With the low-rank adaptation the chains overlap too. The largest $`\hat{R}`$ is $`1.003`$. The smallest bulk ESS is $`1{,}490`$. A draw costs $`10.6`$ leapfrog steps.

The dense and the low-rank fit have converged, and the diagonal fit has not. Its trace shows the problem of *Why the posterior is correlated*: the mass matrix does not represent the wide directions, so NUTS takes many small steps and $`\mu`$ still moves slowly.

## Efficiency

We measure the efficiency of a fit as the **effective sample size per gradient evaluation**: the smallest bulk ESS over all parameters, divided by the number of leapfrog steps of the $`4{,}000`$ draws. It is the number of independent draws that one gradient gives, for the parameter that mixes worst.

The number covers the sampling phase only, because the kernel does not return the leapfrog steps of the warmup. So it measures the quality of the tuned mass matrix, and not the total cost of a fit. The Sampling Book counts the warmup steps too, and it uses the mean ESS, so its numbers do not compare with ours.

The next figure shows the efficiency of the six fits on a logarithmic axis. On this axis one grid line is a factor of ten, and the length of a bar is not proportional to its value. The label of each bar gives its value, the largest $`\hat{R}`$ of the fit and the average number of leapfrog steps per draw.

``` python
fig, ax = plt.subplots(figsize=(12, 6))
positions = np.arange(len(adaptations))

for offset, num_warmup in zip((-0.2, 0.2), (300, 1_000), strict=True):
    numbers = [diagnostics[name, num_warmup] for name in adaptations]
    bars = ax.barh(
        positions + offset,
        [fit["ess_per_gradient"] for fit in numbers],
        height=0.38,
        label=f"{num_warmup:,} warmup steps",
    )
    ax.bar_label(
        bars,
        labels=[
            f"{fit['ess_per_gradient']:.2g} (r_hat {fit['r_hat']:.2f}, "
            f"{fit['steps_per_draw']:.0f} steps per draw)"
            for fit in numbers
        ],
        padding=4,
    )

ax.set_xscale("log")
# One decade left of the shortest bar, and two decades right of the longest one for its label
efficiencies = [fit["ess_per_gradient"] for fit in diagnostics.values()]
ax.set_xlim(min(efficiencies) / 10, 100 * max(efficiencies))
ax.set_yticks(positions, list(adaptations))
ax.invert_yaxis()
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="smallest bulk ESS per gradient evaluation of the sampling phase (log scale)")
ax.set_title("Efficiency of NUTS with three mass matrix adaptations", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-9-output-1.png)

The diagonal adaptation is far below the other two, and the order of the dense and the low-rank adaptation depends on the warmup budget:

- The diagonal adaptation gives $`0.00023`$ effective draws per gradient with $`300`$ warmup steps and $`0.00039`$ with $`1{,}000`$. The largest $`\hat{R}`$ of the two fits is $`1.12`$ and $`1.06`$, so the two values are rough estimates. They are about two orders of magnitude below the values of the low-rank adaptation. A longer warmup does not repair this, because no diagonal matrix represents a correlation.
- The dense adaptation depends on the budget. With $`300`$ warmup steps it gives $`0.009`$, and a draw costs $`96`$ leapfrog steps. With $`1{,}000`$ warmup steps it gives $`0.092`$, the best value of the six fits, and a draw costs $`15`$ leapfrog steps.
- The low-rank adaptation gives $`0.026`$ with $`300`$ warmup steps and $`0.035`$ with $`1{,}000`$, and a draw costs $`12`$ and $`11`$ leapfrog steps. With the short warmup it is $`2.9`$ times as efficient as the dense adaptation. With the long warmup the dense adaptation is $`2.6`$ times as efficient in the sampling phase.

The number of draws in the last window explains the dense result. With $`300`$ warmup steps this window has $`100`$ draws for $`104`$ parameters. A covariance matrix from fewer draws than parameters has directions without variance. The adaptation shrinks the estimate toward a small multiple of the identity matrix, and only this regularization makes it usable. With $`1{,}000`$ warmup steps the last window has $`500`$ draws, which is enough for this model.

The low-rank adaptation looks for ten directions only and has the gradient at every draw, so its efficiency with the short warmup is close to its efficiency with the long one. Its last window has $`165`$ draws with the short warmup and $`350`$ draws with the long one.

## The tuned mass matrix

The kernel keeps the tuned parameters of each chain in its state, so `mcmc.last_state.parameters` holds the tuned mass matrix. For the low-rank adaptation it has the three parts of the formula in *Three adaptations*: `sigma` is the vector of scales $`s`$, `U` is the matrix of directions, and `lam` holds the eigenvalues $`\lambda_j`$.

The section *Why the posterior is correlated* predicts what the adaptation must find: wide and narrow directions that consist of the three level moves. We check this with one number per direction, the **share of the level moves**. A column of $`U`$ is a direction in the rescaled coordinates, so we multiply it by $`s`$ to get the direction in the parameters. The share is the squared length of the part of this direction that the three level moves explain, divided by its total squared length. It is $`1`$ for a direction that consists only of level moves and $`0`$ for a direction that has none.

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

The next figure has two panels, both for the low-rank fit with $`1{,}000`$ warmup steps. The left panel shows the correlation that the level moves produce: the posterior draws of $`\mu`$ against $`\bar{a} + \bar{b}`$, the sum of the mean store effect and the mean product effect. The right panel shows the ten eigenvalues of each of the four chains, in decreasing order, with the band between $`1/2`$ and $`2`$ that gets no correction. The color separates the wide and the narrow directions with a share of the level moves above $`0.5`$ from the others, and the legend gives the range of the eigenvalues and of the share in each group.

``` python
posterior = idatas["low-rank", 1_000]["posterior"]
mu_draws = posterior["mu"].to_numpy().ravel()
# Mean store effect plus mean product effect of every draw, (n_chains * n_draws,)
mean_effects = (posterior["a"].mean("store") + posterior["b"].mean("product")).to_numpy().ravel()
correlation = np.corrcoef(mu_draws, mean_effects)[0, 1]
is_level_move = share > 0.5
is_wide = eigenvalues > 1.0

fig, (ax_draws, ax_eigenvalues) = plt.subplots(ncols=2, figsize=(12, 5), layout="constrained")

ax_draws.scatter(mu_draws, mean_effects, color="C0", alpha=0.2, s=8)
ax_draws.set(xlabel=rf"$\mu$ (sd {mu_draws.std():.3f})", ylabel=r"$\bar{a} + \bar{b}$")
ax_draws.set_title(f"Posterior draws: correlation {correlation:.4f}", fontsize=12)
ax_draws.text(
    0.05,
    0.05,
    rf"sd of $\mu + \bar{{a}} + \bar{{b}}$: {(mu_draws + mean_effects).std():.4f}",
    transform=ax_draws.transAxes,
)

ax_eigenvalues.axhspan(0.5, 2.0, color="black", alpha=0.15, label="no correction (1/2 to 2)")

for group, color, label in (
    (is_level_move & is_wide, "C1", "wide level moves"),
    (is_level_move & ~is_wide, "C2", "narrow level move"),
    (~is_level_move, "C0", "other directions"),
):
    values, shares = eigenvalues[group], share[group]
    ax_eigenvalues.scatter(
        rank[group],
        values,
        color=color,
        label=(
            rf"{label}: $\lambda$ {values.min():.2f} to {values.max():.2f},"
            f"\nshare {shares.min():.2f} to {shares.max():.2f}"
        ),
    )

ax_eigenvalues.set_yscale("log")
ax_eigenvalues.set_xticks(rank[0])
ax_eigenvalues.set(xlabel="eigenvalue, in decreasing order", ylabel=r"$\lambda$")
ax_eigenvalues.set_title("Eigenvalues of the low-rank correction, four chains", fontsize=12)
ax_eigenvalues.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
fig.suptitle("Tuned mass matrix of the low-rank adaptation", fontweight="bold");
```

![](low_rank_adaptation_files/figure-html/_src-low_rank_adaptation-cell-11-output-1.png)

The left panel shows the level moves in the draws. The intercept $`\mu`$ has a posterior standard deviation of $`0.236`$, and its correlation with $`\bar{a} + \bar{b}`$ is $`-0.9991`$. The sum $`\mu + \bar{a} + \bar{b}`$ has a standard deviation of $`0.0102`$, which is $`23`$ times smaller. The data fix the overall level, and they do not fix how it splits into $`\mu`$ and the two mean effects.

The right panel shows that the adaptation found these directions, and that the four chains agree:

- Two eigenvalues are far above the band, between $`67`$ and $`109`$. Their directions are the two wide ones. They consist of level moves only: the share is $`1.00`$.
- One eigenvalue is far below the band, between $`0.05`$ and $`0.06`$. Its direction is the narrow one of the overall level, with a share of $`0.90`$ to $`0.91`$.
- The other seven eigenvalues are between $`0.33`$ and $`0.38`$, just below the band, and their directions have a share of $`0.00`$. They are not special directions. The scale $`s_m`$ of an effect lies between its posterior standard deviation, which the level moves make large, and its standard deviation when all other parameters are fixed. So the posterior is narrower than $`s`$ says in the directions without level moves, and the adaptation uses its seven free directions for seven of them.

A diagonal matrix cannot represent the two wide directions and the narrow one. This is the reason for the result of *Convergence*.

## Discussion

We fitted a model with crossed varying intercepts with three adaptations of the mass matrix of NUTS. Its posterior has two wide directions and one narrow direction, and each of them combines the intercept with all effects of a group. The fits show three results:

- The diagonal adaptation, the default, did not converge in $`1{,}000`$ draws per chain with either warmup budget. The fit of *Convergence* gave no divergence, so only $`\hat{R}`$ and the ESS show the problem.
- The dense adaptation gave the most efficient sampler after $`1{,}000`$ warmup steps, and a poor one after $`300`$.
- The low-rank adaptation gave an efficient sampler with both budgets, and its tuned mass matrix contains the directions that the structure of the model predicts.

These results have limits:

- They come from one model with $`104`$ parameters and from one seed. Another seed changes the factors between the adaptations, and it does not change their order. A covariance matrix of full rank needs more draws than parameters, so the warmup that the dense adaptation needs grows with the size of the model, and its matrix has $`d^2`$ entries. Seyboldt, Carlson and Carpenter (2026) compare the estimators on $`114`$ models of the model database posteriordb. There the low-rank estimator is better than the diagonal estimators of Stan and PyMC by a median factor of $`4`$.
- The efficiency covers the sampling phase only.
- A mass matrix is one linear change of coordinates for the whole posterior. It corrects correlations, as in this model. It does not correct a posterior whose scales change from place to place, such as the funnel of a hierarchical model with few observations per group. Such a model needs another parameterization.

The reference has more on the two arguments that this notebook used:

- [`blackro.nuts`](../../reference/mcmc.nuts.md) lists the options of the default adaptation.
- [`BlackJAXKernel`](../../reference/mcmc.BlackJAXKernel.md) documents how the kernel calls an adaptation, and the tuned parameters that it keeps in its state.
