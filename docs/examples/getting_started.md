# Getting started with BlackRo

[BlackRo](https://github.com/juanitorduz/blackro) runs the algorithms of [BlackJAX](https://blackjax-devs.github.io/blackjax/) on a [NumPyro](https://num.pyro.ai/) model: `blackro.<name>(model, ...)` stands for `blackjax.<name>(logdensity_fn, ...)`. An MCMC sampler is a kernel for NumPyro's own `MCMC` class, so `Predictive`, `print_summary` and [ArviZ](https://python.arviz.org/) work as they do with `numpyro.infer.NUTS`.

In this notebook we simulate a linear regression and fit it three times with BlackRo: with NUTS, with microcanonical Langevin Monte Carlo (MCLMC), and with HMC. We then fit the same model with NumPyro's NUTS and compare the four posteriors. At the end we run an algorithm that is not MCMC, sequential Monte Carlo, which also estimates the log evidence.

## Prepare notebook

BlackJAX starts the JAX backend when it is imported. For this reason we call `numpyro.set_host_device_count` before we import `blackjax` and `blackro`. Otherwise JAX sees one device and NumPyro draws the four chains one after the other. All randomness comes from one key, `rng_key`, which we split before every use. We also set the default interval of ArviZ to the $`94\%`$ highest density interval (HDI).

``` python
import warnings

# tqdm warns at import that ipywidgets is not installed; this notebook shows no progress bars.
warnings.filterwarnings("ignore", message="IProgress not found")

import numpyro

numpyro.set_host_device_count(n=4)

import arviz as az
import jax
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist
import pandas as pd
from jax import random
from numpyro.infer import MCMC, Predictive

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

We simulate $`n = 200`$ observations from a linear regression with intercept $`1.0`$, slope $`2.0`$ and noise scale $`0.5`$. The covariate $`x`$ is standardized: it has mean zero and standard deviation one. We own the data generating process, so we can check that every sampler recovers the true values.

``` python
n_obs = 200
a_true = 1.0
b_true = 2.0
sigma_true = 0.5

rng_key, rng_subkey_x, rng_subkey_noise = random.split(rng_key, 3)

# Standardized covariate, (n_obs,)
x = random.normal(rng_subkey_x, (n_obs,))
x = (x - x.mean()) / x.std()

# Outcome, (n_obs,)
y = a_true + b_true * x + sigma_true * random.normal(rng_subkey_noise, (n_obs,))
```

The next figure shows the simulated outcome $`y`$ against the covariate $`x`$, together with the true regression line.

``` python
fig, ax = plt.subplots()
ax.scatter(x, y, color="C0", alpha=0.6, label="observations")
ax.axline((0.0, a_true), slope=b_true, color="black", linestyle="--", label="true mean")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="x", ylabel="y")
ax.set_title("Simulated data", fontweight="bold");
```

![](getting_started_files/figure-html/_src-getting_started-cell-4-output-1.png)

The observations follow the true line closely. The outcome goes from about $`-4`$ to $`6`$, while the noise scale is only $`0.5`$, so the data are informative about the intercept and the slope.

## Model

The model is a linear regression with a normal likelihood. For observation $`i`$, with covariate $`x_i`$ and outcome $`y_i`$:

``` math
\begin{align*}
\mu_i &= a + b \, x_i \\
y_i &\sim \text{Normal}(\mu_i, \sigma)
\end{align*}
```

Here $`a`$ is the intercept, $`b`$ is the slope, $`\mu_i`$ is the mean of observation $`i`$ and $`\sigma`$ is the noise scale. The priors are:

``` math
a \sim \text{Normal}(0, 2)
```

``` math
b \sim \text{Normal}(0, 2)
```

``` math
\sigma \sim \text{HalfNormal}(1)
```

The covariate has unit scale, so $`b`$ is the change of $`y`$ for one standard deviation of $`x`$. The outcome has a standard deviation of about two, so a prior scale of $`2`$ for $`a`$ and $`b`$ covers every plausible line without favoring one. The prior of $`\sigma`$ puts most of its mass below $`2`$, which is the scale of the outcome itself.

The model function is plain NumPyro. BlackRo needs no change to it.

``` python
def model(x: jax.Array, y: jax.Array | None = None) -> None:
    """Linear regression with a normal likelihood.

    Parameters
    ----------
    x
        Covariate, shape `(n_obs,)`.
    y
        Outcome, shape `(n_obs,)`, or `None` to sample it.
    """
    a = numpyro.sample("a", dist.Normal(0, 2))
    b = numpyro.sample("b", dist.Normal(0, 2))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1))

    # Mean of every observation, (n_obs,)
    mu = numpyro.deterministic("mu", a + b * x)

    with numpyro.plate("obs_id", len(x)):
        numpyro.sample("obs", dist.Normal(mu, sigma), obs=y)
```

## NUTS

We start with [`blackro.nuts`](../../reference/mcmc.nuts.md), which is BlackJAX's NUTS with BlackJAX's window adaptation. It goes into `MCMC` in the place of `numpyro.infer.NUTS`. Two points differ from NumPyro's kernel:

- `num_warmup` is the budget of the window adaptation: the adaptation spends these steps to tune the step size and the mass matrix.
- The parameters keep BlackJAX's names, for example `target_acceptance_rate` where NumPyro says `target_accept_prob`. They are keywords of [blackro.nuts](../../reference/mcmc.nuts.md#blackro.mcmc.nuts), and a name that BlackJAX does not have raises an error when the kernel is built.

The `extra_fields` have NumPyro's names, so that ArviZ finds them.

``` python
nuts_mcmc = MCMC(
    blackro.nuts(model), num_warmup=1_000, num_samples=1_000, num_chains=4, progress_bar=False
)

rng_key, rng_subkey = random.split(rng_key)
nuts_mcmc.run(rng_subkey, x, y, extra_fields=("num_steps", "energy"))
```

The fitted `MCMC` object is an ordinary one. We draw from the posterior predictive distribution with `Predictive` and convert everything to an ArviZ tree with `az.from_numpyro`. The tree also stores the covariate as `constant_data`, and `dims` gives the covariate, the mean and the outcome the same dimension `obs_id`. ArviZ needs both to plot the regression later.

``` python
rng_key, rng_subkey = random.split(rng_key)
nuts_predictive = Predictive(model, nuts_mcmc.get_samples())(rng_subkey, x)

nuts_idata = az.from_numpyro(
    nuts_mcmc,
    posterior_predictive=nuts_predictive,
    log_likelihood=True,
    # NumPy, because `az.plot_lm` fails on a JAX array
    constant_data={"x": np.asarray(x)},
    dims={"x": ["obs_id"], "mu": ["obs_id"], "obs": ["obs_id"]},
)
nuts_idata
```

``` xr-text-repr-fallback
<xarray.DataTree>
Group: /
├── Group: /posterior
│       Dimensions:  (chain: 4, draw: 1000, obs_id: 200)
│       Coordinates:
│         * chain    (chain) int64 32B 0 1 2 3
│         * draw     (draw) int64 8kB 0 1 2 3 4 5 6 7 ... 993 994 995 996 997 998 999
│         * obs_id   (obs_id) int64 2kB 0 1 2 3 4 5 6 7 ... 193 194 195 196 197 198 199
│       Data variables:
│           a        (chain, draw) float32 16kB 1.071 1.047 1.054 ... 1.072 1.001 1.032
│           b        (chain, draw) float32 16kB 2.129 2.002 2.019 ... 2.054 2.103 2.047
│           mu       (chain, draw, obs_id) float32 3MB 2.696 3.126 ... 2.0 0.2981
│           sigma    (chain, draw) float32 16kB 0.5234 0.4626 0.5029 ... 0.5229 0.4867
│       Attributes:
│           created_at:                 2026-12-25T15:21:52.432170+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           inference_library:          numpyro
│           inference_library_version:  0.23.0
│           sample_dims:                ['chain', 'draw']
├── Group: /sample_stats
│       Dimensions:                 (chain: 4, draw: 1000)
│       Coordinates:
│         * chain                   (chain) int64 32B 0 1 2 3
│         * draw                    (draw) int64 8kB 0 1 2 3 4 5 ... 995 996 997 998 999
│       Data variables:
│           diverging               (chain, draw) bool 4kB ...
│           energy                  (chain, draw) float32 16kB ...
│           n_steps                 (chain, draw) int32 16kB ...
│           tree_depth              (chain, draw) int64 32kB 3 2 2 3 3 2 ... 2 2 2 2 3 3
│           reached_max_tree_depth  (chain, draw) bool 4kB False False ... False False
│       Attributes:
│           created_at:                 2026-12-25T15:21:52.445521+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           inference_library:          numpyro
│           inference_library_version:  0.23.0
│           sample_dims:                ['chain', 'draw']
├── Group: /log_likelihood
│       Dimensions:  (chain: 4, draw: 1000, obs_id: 200)
│       Coordinates:
│         * chain    (chain) int64 32B 0 1 2 3
│         * draw     (draw) int64 8kB 0 1 2 3 4 5 6 7 ... 993 994 995 996 997 998 999
│         * obs_id   (obs_id) int64 2kB 0 1 2 3 4 5 6 7 ... 193 194 195 196 197 198 199
│       Data variables:
│           obs      (chain, draw, obs_id) float32 3MB ...
│       Attributes:
│           created_at:                 2026-12-25T15:21:52.478792+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           inference_library:          numpyro
│           inference_library_version:  0.23.0
│           sample_dims:                ['chain', 'draw']
├── Group: /posterior_predictive
│       Dimensions:  (chain: 4, draw: 1000, obs_id: 200)
│       Coordinates:
│         * chain    (chain) int64 32B 0 1 2 3
│         * draw     (draw) int64 8kB 0 1 2 3 4 5 6 7 ... 993 994 995 996 997 998 999
│         * obs_id   (obs_id) int64 2kB 0 1 2 3 4 5 6 7 ... 193 194 195 196 197 198 199
│       Data variables:
│           mu       (chain, draw, obs_id) float32 3MB 2.696 3.126 ... 2.0 0.2981
│           obs      (chain, draw, obs_id) float32 3MB 1.632 2.864 ... 2.69 0.1573
│       Attributes:
│           created_at:                 2026-12-25T15:21:52.479737+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           inference_library:          numpyro
│           inference_library_version:  0.23.0
│           sample_dims:                ['chain', 'draw']
├── Group: /observed_data
│       Dimensions:  (obs_id: 200)
│       Coordinates:
│         * obs_id   (obs_id) int64 2kB 0 1 2 3 4 5 6 7 ... 193 194 195 196 197 198 199
│       Data variables:
│           obs      (obs_id) float32 800B ...
│       Attributes:
│           created_at:                 2026-12-25T15:21:52.480350+00:00
│           creation_library:           ArviZ
│           creation_library_version:   1.4.0
│           creation_library_language:  Python
│           inference_library:          numpyro
│           inference_library_version:  0.23.0
│           sample_dims:                []
└── Group: /constant_data
        Dimensions:  (obs_id: 200)
        Coordinates:
          * obs_id   (obs_id) int64 2kB 0 1 2 3 4 5 6 7 ... 193 194 195 196 197 198 199
        Data variables:
            x        (obs_id) float32 800B 0.7633 0.9652 -0.8188 ... 0.473 -0.3588
        Attributes:
            created_at:                 2026-12-25T15:21:52.480769+00:00
            creation_library:           ArviZ
            creation_library_version:   1.4.0
            creation_library_language:  Python
            inference_library:          numpyro
            inference_library_version:  0.23.0
            sample_dims:                []
```

xarray.DataTree

/posterior(14)

Dimensions:

- chain: 4
- draw: 1000
- obs_id: 200

Coordinates: (3)

chain

(chain)

int64

0 1 2 3

&nbsp;

    array([0, 1, 2, 3])

draw

(draw)

int64

0 1 2 3 4 5 ... 995 996 997 998 999

&nbsp;

    array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))

obs_id

(obs_id)

int64

0 1 2 3 4 5 ... 195 196 197 198 199

&nbsp;

    array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181,182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,196, 197, 198, 199])

Data variables: (4)

a

(chain, draw)

float32

1.071 1.047 1.054 ... 1.001 1.032

&nbsp;

    array([[1.0707756 , 1.0471296 , 1.0541397 , ..., 1.0370125 , 1.0212902 ,1.0640656 ],[1.0788418 , 0.98672086, 1.0587397 , ..., 1.0456619 , 1.0099561 ,1.0501966 ],[1.0559517 , 1.0250032 , 0.97443855, ..., 1.0288099 , 1.1339701 ,1.0667465 ],[0.98433286, 1.0320507 , 1.0136722 , ..., 1.0724081 , 1.0010086 ,1.0324824 ]], shape=(4, 1000), dtype=float32)

b

(chain, draw)

float32

2.129 2.002 2.019 ... 2.103 2.047

&nbsp;

    array([[2.129425 , 2.0019696, 2.0193977, ..., 2.0680108, 2.0606852,2.0951762],[2.0299969, 2.0938752, 2.0546792, ..., 2.0870745, 2.0789142,2.1193795],[2.1223226, 2.0710273, 2.0887504, ..., 2.0651364, 2.0651774,2.1327436],[2.0588577, 2.091738 , 2.1159525, ..., 2.0536892, 2.1028981,2.0465236]], shape=(4, 1000), dtype=float32)

mu

(chain, draw, obs_id)

float32

2.696 3.126 -0.6728 ... 2.0 0.2981

&nbsp;

    array([[[ 2.6961775 ,  3.126076  , -0.672837  , ..., -3.583444  ,2.0779643 ,  0.30666128],[ 2.575244  ,  2.9794111 , -0.5921201 , ..., -3.3285146 ,1.9940336 ,  0.32875088],[ 2.5955572 ,  3.0032427 , -0.5993805 , ..., -3.3595967 ,2.0092869 ,  0.32950714],...,[ 2.6155365 ,  3.0330365 , -0.65631306, ..., -3.482976  ,2.015153  ,  0.29493573],[ 2.5942225 ,  3.0102434 , -0.66603696, ..., -3.4826868 ,1.9959657 ,  0.28184217],[ 2.663325  ,  3.0863094 , -0.6515035 , ..., -3.5152974 ,2.055055  ,  0.31224093]],[[ 2.6283495 ,  3.038175  , -0.5833572 , ..., -3.3580608 ,2.0390022 ,  0.35040587],[ 2.5849872 ,  3.0077088 , -0.7277829 , ..., -3.5897987 ,1.9770949 ,  0.23536308],[ 2.6270876 ,  3.041896  , -0.6236697 , ..., -3.4321103 ,2.0305746 ,  0.32144684],...[ 2.60514   ,  3.0220594 , -0.662162  , ..., -3.4848962 ,2.005591  ,  0.2877646 ],[ 2.7103314 ,  3.1272593 , -0.5570354 , ..., -3.3798256 ,2.1107705 ,  0.39291015],[ 2.6946814 ,  3.1252499 , -0.6795835 , ..., -3.5947266 ,2.0755048 ,  0.3014413 ]],[[ 2.5558703 ,  2.9715223 , -0.7014979 , ..., -3.5156498 ,1.9581441 ,  0.24554062],[ 2.6286857 ,  3.050976  , -0.68070304, ..., -3.5397975 ,2.0214138 ,  0.28145984],[ 2.6287904 ,  3.055969  , -0.71890885, ..., -3.611101  ,2.0144885 ,  0.25439233],...,[ 2.6400003 ,  3.054609  , -0.6091907 , ..., -3.4162781 ,2.0437746 ,  0.33547047],[ 2.6061623 ,  3.0307055 , -0.72088325, ..., -3.595232  ,1.9956503 ,  0.2464131 ],[ 2.594605  ,  3.007767  , -0.643249  , ..., -3.440542  ,2.0004597 ,  0.29811606]]], shape=(4, 1000, 200), dtype=float32)

sigma

(chain, draw)

float32

0.5234 0.4626 ... 0.5229 0.4867

&nbsp;

    array([[0.52344275, 0.4626054 , 0.50286233, ..., 0.50393647, 0.502044  ,0.51570404],[0.5387315 , 0.47048438, 0.52412474, ..., 0.508947  , 0.5024537 ,0.5252987 ],[0.52308893, 0.4921801 , 0.52879417, ..., 0.4936483 , 0.5051726 ,0.5414988 ],[0.5161731 , 0.55219775, 0.5220186 , ..., 0.49844283, 0.5229307 ,0.48673   ]], shape=(4, 1000), dtype=float32)

Attributes: (7)

created_at  
2026-12-25T15:21:52.432170+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

inference_library  
numpyro

inference_library_version  
0.23.0

sample_dims  
\['chain', 'draw'\]

/sample_stats(14)

Dimensions:

- chain: 4
- draw: 1000

Coordinates: (2)

chain

(chain)

int64

0 1 2 3

&nbsp;

    array([0, 1, 2, 3])

draw

(draw)

int64

0 1 2 3 4 5 ... 995 996 997 998 999

&nbsp;

    array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))

Data variables: (5)

diverging

(chain, draw)

bool

...

&nbsp;

    Array([[False, False, False, ..., False, False, False],[False, False, False, ..., False, False, False],[False, False, False, ..., False, False, False],[False, False, False, ..., False, False, False]], dtype=bool)

energy

(chain, draw)

float32

...

&nbsp;

    Array([[156.42302, 159.5292 , 158.94804, ..., 155.48125, 153.87526,154.49498],[156.05522, 158.57767, 160.8056 , ..., 154.16365, 154.11812,155.64143],[158.21436, 157.32697, 155.56807, ..., 154.05244, 157.81584,158.52995],[158.47673, 155.69502, 155.26083, ..., 154.54294, 155.05202,157.01466]], dtype=float32)

n_steps

(chain, draw)

int32

...

&nbsp;

    Array([[7, 3, 3, ..., 3, 7, 7],[3, 7, 3, ..., 7, 7, 3],[7, 3, 3, ..., 7, 3, 7],[3, 7, 7, ..., 3, 7, 7]], dtype=int32)

tree_depth

(chain, draw)

int64

3 2 2 3 3 2 2 3 ... 3 2 2 2 2 2 3 3

&nbsp;

    array([[3, 2, 2, ..., 2, 3, 3],[2, 3, 2, ..., 3, 3, 2],[3, 2, 2, ..., 3, 2, 3],[2, 3, 3, ..., 2, 3, 3]], shape=(4, 1000))

reached_max_tree_depth

(chain, draw)

bool

False False False ... False False

&nbsp;

    array([[False, False, False, ..., False, False, False],[False, False, False, ..., False, False, False],[False, False, False, ..., False, False, False],[False, False, False, ..., False, False, False]], shape=(4, 1000))

Attributes: (7)

created_at  
2026-12-25T15:21:52.445521+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

inference_library  
numpyro

inference_library_version  
0.23.0

sample_dims  
\['chain', 'draw'\]

/log_likelihood(11)

Dimensions:

- chain: 4
- draw: 1000
- obs_id: 200

Coordinates: (3)

chain

(chain)

int64

0 1 2 3

&nbsp;

    array([0, 1, 2, 3])

draw

(draw)

int64

0 1 2 3 4 5 ... 995 996 997 998 999

&nbsp;

    array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))

obs_id

(obs_id)

int64

0 1 2 3 4 5 ... 195 196 197 198 199

&nbsp;

    array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181,182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,196, 197, 198, 199])

Data variables: (1)

obs

(chain, draw, obs_id)

float32

...

&nbsp;

    Array(shape=(4, 1000, 200), dtype=float32)

Attributes: (7)

created_at  
2026-12-25T15:21:52.478792+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

inference_library  
numpyro

inference_library_version  
0.23.0

sample_dims  
\['chain', 'draw'\]

/posterior_predictive(12)

Dimensions:

- chain: 4
- draw: 1000
- obs_id: 200

Coordinates: (3)

chain

(chain)

int64

0 1 2 3

&nbsp;

    array([0, 1, 2, 3])

draw

(draw)

int64

0 1 2 3 4 5 ... 995 996 997 998 999

&nbsp;

    array([  0,   1,   2, ..., 997, 998, 999], shape=(1000,))

obs_id

(obs_id)

int64

0 1 2 3 4 5 ... 195 196 197 198 199

&nbsp;

    array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181,182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,196, 197, 198, 199])

Data variables: (2)

mu

(chain, draw, obs_id)

float32

2.696 3.126 -0.6728 ... 2.0 0.2981

&nbsp;

    array([[[ 2.6961775 ,  3.126076  , -0.672837  , ..., -3.583444  ,2.0779643 ,  0.30666128],[ 2.575244  ,  2.9794111 , -0.5921201 , ..., -3.3285146 ,1.9940336 ,  0.32875088],[ 2.5955572 ,  3.0032427 , -0.5993805 , ..., -3.3595967 ,2.0092869 ,  0.32950714],...,[ 2.6155365 ,  3.0330365 , -0.65631306, ..., -3.482976  ,2.015153  ,  0.29493573],[ 2.5942225 ,  3.0102434 , -0.66603696, ..., -3.4826868 ,1.9959657 ,  0.28184217],[ 2.663325  ,  3.0863094 , -0.6515035 , ..., -3.5152974 ,2.055055  ,  0.31224093]],[[ 2.6283495 ,  3.038175  , -0.5833572 , ..., -3.3580608 ,2.0390022 ,  0.35040587],[ 2.5849872 ,  3.0077088 , -0.7277829 , ..., -3.5897987 ,1.9770949 ,  0.23536308],[ 2.6270876 ,  3.041896  , -0.6236697 , ..., -3.4321103 ,2.0305746 ,  0.32144684],...[ 2.60514   ,  3.0220594 , -0.662162  , ..., -3.4848962 ,2.005591  ,  0.2877646 ],[ 2.7103314 ,  3.1272593 , -0.5570354 , ..., -3.3798256 ,2.1107705 ,  0.39291015],[ 2.6946814 ,  3.1252499 , -0.6795835 , ..., -3.5947266 ,2.0755048 ,  0.3014413 ]],[[ 2.5558703 ,  2.9715223 , -0.7014979 , ..., -3.5156498 ,1.9581441 ,  0.24554062],[ 2.6286857 ,  3.050976  , -0.68070304, ..., -3.5397975 ,2.0214138 ,  0.28145984],[ 2.6287904 ,  3.055969  , -0.71890885, ..., -3.611101  ,2.0144885 ,  0.25439233],...,[ 2.6400003 ,  3.054609  , -0.6091907 , ..., -3.4162781 ,2.0437746 ,  0.33547047],[ 2.6061623 ,  3.0307055 , -0.72088325, ..., -3.595232  ,1.9956503 ,  0.2464131 ],[ 2.594605  ,  3.007767  , -0.643249  , ..., -3.440542  ,2.0004597 ,  0.29811606]]], shape=(4, 1000, 200), dtype=float32)

obs

(chain, draw, obs_id)

float32

1.632 2.864 -1.682 ... 2.69 0.1573

&nbsp;

    array([[[ 1.6319185e+00,  2.8640451e+00, -1.6822590e+00, ...,-3.2011356e+00,  1.5840368e+00,  2.0549913e-01],[ 2.6301062e+00,  2.7155926e+00, -4.7838038e-01, ...,-4.1752858e+00,  1.8000045e+00, -1.9332092e-01],[ 2.1491489e+00,  3.2866738e+00, -1.6190050e+00, ...,-4.0185981e+00,  2.0522289e+00, -3.3310965e-01],...,[ 2.6638622e+00,  3.4907722e+00, -8.6027735e-01, ...,-3.2334325e+00,  2.0643258e+00, -3.3440652e-01],[ 3.5021663e+00,  2.6635098e+00, -8.7322080e-01, ...,-3.5461462e+00,  1.7263097e+00,  8.4897304e-01],[ 1.6131539e+00,  3.3263333e+00, -1.0045706e+00, ...,-4.1170602e+00,  2.4989438e+00, -7.4011564e-02]],[[ 1.7049382e+00,  2.9812875e+00, -6.4704800e-01, ...,-3.4100680e+00,  1.4292765e+00,  4.2600799e-01],[ 2.0728238e+00,  3.2080200e+00, -1.1088101e+00, ...,-3.4771028e+00,  1.4818063e+00,  1.1915697e+00],[ 3.2497077e+00,  2.6147704e+00, -9.6737331e-01, ...,-2.5980408e+00,  2.3525712e+00,  8.0947483e-01],...-3.1793456e+00,  1.8240037e+00,  1.2548681e-02],[ 2.7301311e+00,  3.1401584e+00, -5.8802250e-03, ...,-2.5734482e+00,  1.5931970e+00,  6.4165246e-01],[ 2.9847293e+00,  2.5987568e+00, -1.1054809e+00, ...,-3.3583164e+00,  2.5715983e+00, -4.1251639e-01]],[[ 2.7680950e+00,  3.3491430e+00, -5.6906211e-01, ...,-3.8383675e+00,  2.4859297e+00, -8.1888318e-01],[ 1.9809228e+00,  3.2586224e+00, -5.8235776e-01, ...,-2.6996591e+00,  7.8661162e-01,  5.2649170e-01],[ 2.1450393e+00,  2.7584472e+00,  6.4894326e-02, ...,-4.0718312e+00,  1.2477878e+00,  2.0394212e-01],...,[ 2.6781898e+00,  3.5233505e+00, -9.0548313e-01, ...,-3.0666187e+00,  2.2739379e+00,  1.8330944e+00],[ 2.7937067e+00,  3.2666740e+00, -3.9510849e-01, ...,-3.8211520e+00,  1.4399031e+00,  2.8163421e-01],[ 2.6164601e+00,  3.3657827e+00, -3.6409825e-01, ...,-3.5455296e+00,  2.6904583e+00,  1.5731235e-01]]],shape=(4, 1000, 200), dtype=float32)

Attributes: (7)

created_at  
2026-12-25T15:21:52.479737+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

inference_library  
numpyro

inference_library_version  
0.23.0

sample_dims  
\['chain', 'draw'\]

/observed_data(9)

Dimensions:

- obs_id: 200

Coordinates: (1)

obs_id

(obs_id)

int64

0 1 2 3 4 5 ... 195 196 197 198 199

&nbsp;

    array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181,182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,196, 197, 198, 199])

Data variables: (1)

obs

(obs_id)

float32

...

&nbsp;

    Array([ 2.742764  ,  3.2240124 , -1.2084742 , -0.2528302 , -1.3925847 ,-1.3410337 , -0.64593136, -1.5819023 ,  0.8758637 ,  0.26972294,1.1086681 ,  0.51811683,  4.5124183 ,  1.571614  ,  1.6862582 ,0.1860224 , -0.29288322,  1.4810104 , -0.00716895, -0.4464231 ,0.38803288,  2.938089  ,  0.25584933,  2.5749986 ,  1.7998674 ,2.5234728 ,  2.0113518 ,  4.6634536 ,  2.8968422 , -0.32725602,-0.72250086, -1.3821993 ,  0.6732113 ,  2.000924  , -0.8321568 ,-3.7395945 ,  2.7584012 , -1.023542  ,  1.9131086 , -0.28099382,1.8010254 ,  2.4822056 , -0.6799267 ,  0.622056  , -1.1555524 ,-2.8446186 ,  5.724256  ,  1.9664619 ,  3.400959  ,  2.1327004 ,0.6029938 ,  3.7810204 ,  1.7469655 ,  1.2370732 ,  0.5412804 ,3.255218  ,  0.23039715,  2.7853327 , -1.2726691 ,  2.0470853 ,2.1112542 , -0.1560517 ,  2.804999  , -0.25442648,  3.127898  ,-1.2342213 ,  1.8752155 , -0.4708479 ,  4.4667435 , -0.56225514,0.39363042,  1.0384179 , -0.26363677,  2.185968  ,  4.260909  ,1.0939902 ,  2.8539205 ,  0.93975306, -0.5961809 ,  2.5981734 ,1.2199502 ,  1.409002  , -2.0023139 , -0.70322037,  4.6684465 ,-1.6650791 ,  2.214218  ,  2.0517237 ,  1.9885173 ,  2.5577607 ,-0.6583276 ,  3.611163  ,  1.5627029 ,  1.6097945 ,  1.3978229 ,5.2646613 ,  1.0452502 ,  1.526221  ,  3.6656227 , -2.5064192 ,3.2768688 , -1.9025177 , -0.02739286,  3.363073  ,  4.35878   ,2.2863703 ,  1.0539769 ,  4.5765686 , -0.81578654,  4.056923  ,-1.3923409 , -1.2350636 , -1.7121638 ,  2.98325   , -1.6918842 ,2.4353366 ,  3.3700204 , -0.71588045, -0.16466266,  3.2275896 ,3.716981  , -3.8540113 ,  3.6152585 , -0.38077474,  3.0558183 ,3.6140323 ,  3.1503408 ,  4.005527  ,  1.3465911 , -0.6830428 ,-4.437378  ,  1.0506909 ,  2.3560243 ,  3.2065215 ,  4.9075737 ,0.7406266 ,  4.641954  ,  0.7303615 ,  0.62250197, -4.0692406 ,0.91501695,  4.7329965 , -1.437398  ,  4.920312  , -2.5090928 ,2.2876394 ,  2.4878078 , -0.23456341, -3.0940344 ,  3.8954246 ,1.8024235 ,  3.0463085 , -1.8283396 , -0.44839785,  0.9852707 ,-1.2349836 , -0.4242192 , -1.7633691 ,  1.5663512 ,  0.30108893,1.77883   ,  3.1442723 ,  3.1172764 , -1.9094908 ,  1.6873009 ,2.419853  ,  3.2869868 , -1.384567  ,  1.9322264 , -0.03946517,3.7795756 ,  4.4873586 ,  3.437411  , -0.82756597, -1.5570538 ,0.14776236, -4.299455  , -1.5241239 ,  0.15145987, -3.4262857 ,1.7982384 ,  2.652543  ,  2.490383  , -1.2475885 ,  0.56993186,0.9342685 , -0.47170556,  1.390348  , -2.6193361 , -2.079153  ,3.071331  ,  1.5554376 , -0.698561  ,  2.9627657 ,  2.3755035 ,-0.65143317,  1.7733188 , -2.530884  ,  2.153729  ,  0.05284655],      dtype=float32)

Attributes: (7)

created_at  
2026-12-25T15:21:52.480350+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

inference_library  
numpyro

inference_library_version  
0.23.0

sample_dims  
\[\]

/constant_data(9)

Dimensions:

- obs_id: 200

Coordinates: (1)

obs_id

(obs_id)

int64

0 1 2 3 4 5 ... 195 196 197 198 199

&nbsp;

    array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,  40,  41,42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,  53,  54,  55,56,  57,  58,  59,  60,  61,  62,  63,  64,  65,  66,  67,  68,  69,70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,  81,  82,  83,84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167,168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181,182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,196, 197, 198, 199])

Data variables: (1)

x

(obs_id)

float32

0.7633 0.9652 ... 0.473 -0.3588

&nbsp;

    array([ 7.6330549e-01,  9.6519029e-01, -8.1881851e-01, -5.3296536e-01,-1.1465169e+00, -7.3873949e-01, -3.6470887e-01, -1.1755302e+00,-5.4079376e-02,  7.9208925e-02, -2.9953393e-01, -2.8058091e-01,1.5005984e+00,  3.5572526e-01,  5.6054485e-01, -1.7186749e-01,-8.7756449e-01,  5.9984845e-01, -3.2946214e-01, -8.3871448e-01,-1.5319212e-01,  8.4223622e-01, -3.7616643e-01,  6.6122764e-01,-1.8693369e-02,  2.1742266e-01,  9.0124452e-01,  1.4392164e+00,9.7168148e-01, -1.0291464e+00, -5.7986909e-01, -1.5047553e+00,-1.8691857e-01,  5.4207814e-01, -7.8805447e-01, -2.4350393e+00,1.1039215e+00, -8.5266852e-01,  6.2202382e-01, -4.6298096e-01,9.3299724e-02,  8.1488234e-01, -5.7672757e-01, -1.0372612e-01,-8.9764106e-01, -2.0478196e+00,  2.0428586e+00,  5.2598757e-01,1.0528455e+00, -1.6441000e-01, -1.5914914e-01,  1.3469764e+00,3.5688597e-01, -2.7405253e-01, -3.4572941e-01,  1.3214653e+00,-4.6230870e-01,  9.3153739e-01, -8.7372446e-01,  1.5732999e-01,4.9470681e-01, -8.3511865e-01,  4.2744312e-01, -1.3175234e+00,8.1672466e-01, -1.1763327e+00,  2.1369646e-01, -4.7967875e-01,1.7329930e+00, -3.9013150e-01, -5.2204865e-01,  9.8774746e-02,-6.5784770e-01,  3.2235485e-01,  1.4468746e+00,  1.8807177e-01,4.6891111e-01, -3.3901036e-01, -1.0906919e+00,  5.4245257e-01,...8.9647198e-01,  9.6051800e-01,  9.5379728e-01,  1.3775998e+00,7.0314325e-02, -9.5647162e-01, -2.3931878e+00,  1.9741343e-01,4.6126762e-01,  8.0700618e-01,  1.5408850e+00,  3.4575313e-02,1.4518014e+00, -1.6087575e-01, -1.5377346e-01, -1.8480469e+00,-3.3362724e-02,  1.7700317e+00, -8.0880958e-01,  1.7240351e+00,-1.6436154e+00,  7.7449667e-01,  9.4166815e-01, -3.3213577e-01,-2.2107701e+00,  1.7575581e+00,  4.3247014e-01,  1.1537170e+00,-1.6007067e+00, -5.8111572e-01,  2.2904824e-02, -6.5626597e-01,-7.6593220e-01, -1.0780607e+00,  1.6430217e-01, -1.7511366e-01,5.1257756e-02,  8.4719563e-01,  1.0454656e+00, -1.0887145e+00,1.3599393e-01,  9.0417403e-01,  8.7720507e-01, -6.8943238e-01,9.1073817e-01, -4.4566539e-01,  1.0712022e+00,  1.7088251e+00,1.0269907e+00, -4.2117384e-01, -1.2936881e+00, -6.9155610e-01,-2.0154123e+00, -1.0174936e+00, -6.4054316e-01, -1.8581233e+00,5.5551589e-01,  9.3832207e-01,  9.4991922e-01, -1.0469910e+00,-1.6507497e-01, -1.1965559e-01, -5.7413930e-01,  9.6617885e-02,-1.7859480e+00, -1.5810722e+00,  6.4121532e-01,  7.5838104e-02,-4.5132107e-01,  9.2723227e-01,  4.0965918e-01, -4.2436370e-01,2.2126806e-01, -2.1856697e+00,  4.7298616e-01, -3.5883600e-01],dtype=float32)

Attributes: (7)

created_at  
2026-12-25T15:21:52.480769+00:00

creation_library  
ArviZ

creation_library_version  
1.4.0

creation_library_language  
Python

inference_library  
numpyro

inference_library_version  
0.23.0

sample_dims  
\[\]

The tree has the groups `posterior`, `sample_stats`, `log_likelihood`, `posterior_predictive`, `observed_data` and `constant_data`, and its `sample_stats` hold [diverging](../../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.diverging), [energy](../../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.energy), `n_steps`, `tree_depth` and `reached_max_tree_depth`, the same variables that a fit with `numpyro.infer.NUTS` gives.

The next figure checks the convergence with `az.plot_trace_dist`. The left column shows the marginal posterior of each parameter and the right column shows the trace, with one color for each of the four chains. The title gives the number of divergent transitions.

``` python
var_names = ["a", "b", "sigma"]
nuts_divergences = int(nuts_idata["sample_stats"]["diverging"].sum())

pc = az.plot_trace_dist(
    nuts_idata, var_names=var_names, compact=False, figure_kwargs={"figsize": (12, 7)}
)
pc.viz["figure"].item().suptitle(
    f"BlackRo NUTS trace ({nuts_divergences} divergences)", fontweight="bold"
);
```

![](getting_started_files/figure-html/_src-getting_started-cell-8-output-1.png)

The fit has $`0`$ divergences. The four densities of each parameter lie on top of each other, and the traces show no trend: all chains move in the same range, about $`0.90`$ to $`1.18`$ for `a`, $`1.95`$ to $`2.22`$ for `b` and $`0.43`$ to $`0.62`$ for `sigma`. The sampler has converged, so we go on to the next one.

## MCLMC

[`blackro.mclmc`](../../reference/mcmc.mclmc.md) is BlackJAX's microcanonical Langevin Monte Carlo with its own adaptation. MCLMC has no accept/reject step, so every step is cheap, and its draws carry a small bias that the `desired_energy_var` parameter controls. The adaptation is also the burn-in, so the sampler needs standardized data, as we have here. The run and the conversion are the same as for NUTS. MCLMC has no [num_steps](../../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.num_steps) or [energy](../../reference/mcmc.KernelState.md#blackro.mcmc.KernelState.energy), so we ask for no extra fields.

``` python
mclmc_mcmc = MCMC(
    blackro.mclmc(model), num_warmup=1_000, num_samples=1_000, num_chains=4, progress_bar=False
)

rng_key, rng_subkey = random.split(rng_key)
mclmc_mcmc.run(rng_subkey, x, y)

mclmc_idata = az.from_numpyro(mclmc_mcmc)
```

## Any other BlackJAX sampler

A BlackJAX algorithm has an entry of the same name (the README lists the few that have none), and the parameters go in by BlackJAX's names. As an example we take [`blackro.hmc`](../../reference/mcmc.hmc.md). Its trajectory has a fixed number of steps, which we set to `num_integration_steps=2`, and the window adaptation tunes the step size and the mass matrix. A sampler without a tuner in BlackJAX, such as [blackro.mala](../../reference/mcmc.mala.md#blackro.mcmc.mala), takes fixed parameters instead, and any other adaptation can be passed as `adaptation`.

``` python
hmc_mcmc = MCMC(
    blackro.hmc(model, num_integration_steps=2),
    num_warmup=1_000,
    num_samples=1_000,
    num_chains=4,
    progress_bar=False,
)

rng_key, rng_subkey = random.split(rng_key)
hmc_mcmc.run(rng_subkey, x, y, extra_fields=("num_steps", "energy"))

hmc_idata = az.from_numpyro(hmc_mcmc)
```

## Comparison

We now fit the same model with NumPyro's own NUTS as the reference.

``` python
numpyro_mcmc = MCMC(
    numpyro.infer.NUTS(model),
    num_warmup=1_000,
    num_samples=1_000,
    num_chains=4,
    progress_bar=False,
)

rng_key, rng_subkey = random.split(rng_key)
numpyro_mcmc.run(rng_subkey, x, y)

numpyro_idata = az.from_numpyro(numpyro_mcmc)
```

The next figure compares the four posteriors of $`a`$, $`b`$ and $`\sigma`$. The three parameters have different values, so we plot each posterior minus the true value of its parameter. The dashed line at zero is then the true value for all three. The points are the posterior means, the thick lines are the $`50\%`$ HDI and the thin lines are the $`94\%`$ HDI. The legend gives the number of divergences of each fit.

``` python
idatas = {
    "BlackRo NUTS": nuts_idata,
    "BlackRo MCLMC": mclmc_idata,
    "BlackRo HMC": hmc_idata,
    "NumPyro NUTS": numpyro_idata,
}
true_values = {"a": a_true, "b": b_true, "sigma": sigma_true}

# Posterior minus the true value, one dataset per sampler
errors = {}

for name, idata in idatas.items():
    divergences = int(idata["sample_stats"]["diverging"].sum())
    posterior = idata["posterior"].to_dataset()[var_names]
    errors[f"{name} ({divergences} divergences)"] = posterior.map(
        lambda da: da - true_values[da.name]
    )

pc = az.plot_forest(
    errors,
    combined=True,
    figure_kwargs={"figsize": (12, 6)},
)

ax = pc.viz["plot"].sel(column="forest").item()
ax.axvline(0.0, color="black", linestyle="--")
ax.set(xlabel=r"posterior minus true value (mean, $50\%$ HDI and $94\%$ HDI)")
pc.viz["plot"].sel(column="labels").item().set(xlabel="", xticks=[])

pc.add_legend("model", title="sampler", loc="outside right upper", fontsize=10)
pc.viz["figure"].item().suptitle(
    "Posteriors of the four samplers (dashed line: true value)", fontweight="bold"
);
```

![](getting_started_files/figure-html/_src-getting_started-cell-12-output-1.png)

The four samplers give the same posterior, and none of them has a divergence. For every parameter the four means and the four intervals lie on top of each other. The posterior means are above the true values by about $`0.04`$ for `a`, $`0.08`$ for `b` and $`0.01`$ for `sigma`. The $`94\%`$ HDI contains the true value for `a` and `sigma`, and for `b` it starts just above it. All four samplers agree on this offset, NumPyro's NUTS included, so it comes from the noise of this one simulated data set and not from a sampler.

The next table gives the posterior mean and standard deviation of each parameter on its original scale, with the bulk effective sample size (`ess_bulk`) and the $`\hat{R}`$ statistic (`r_hat`) of each fit.

``` python
pd.concat(
    {
        name: az.summary(idata, var_names=var_names)[["mean", "sd", "ess_bulk", "r_hat"]]
        for name, idata in idatas.items()
    },
    names=["sampler", "parameter"],
).round({"mean": 3, "sd": 3, "ess_bulk": 0, "r_hat": 2})
```

|               |           | mean  | sd    | ess_bulk | r_hat |
|---------------|-----------|-------|-------|----------|-------|
| sampler       | parameter |       |       |          |       |
| BlackRo NUTS  | a         | 1.036 | 0.036 | 3564.0   | 1.0   |
|               | b         | 2.078 | 0.037 | 3453.0   | 1.0   |
|               | sigma     | 0.514 | 0.026 | 3601.0   | 1.0   |
| BlackRo MCLMC | a         | 1.038 | 0.036 | 1797.0   | 1.0   |
|               | b         | 2.078 | 0.036 | 1619.0   | 1.0   |
|               | sigma     | 0.513 | 0.026 | 1242.0   | 1.0   |
| BlackRo HMC   | a         | 1.037 | 0.037 | 3013.0   | 1.0   |
|               | b         | 2.078 | 0.036 | 3766.0   | 1.0   |
|               | sigma     | 0.514 | 0.025 | 3195.0   | 1.0   |
| NumPyro NUTS  | a         | 1.036 | 0.036 | 3787.0   | 1.0   |
|               | b         | 2.078 | 0.036 | 3799.0   | 1.0   |
|               | sigma     | 0.514 | 0.026 | 3683.0   | 1.0   |

The posterior means agree to within $`0.002`$: `a` is between $`1.036`$ and $`1.038`$, `b` is $`2.078`$ in all four fits, and `sigma` is $`0.513`$ or $`0.514`$. The standard deviations agree to within $`0.002`$ as well. Every `r_hat` is $`1.0`$. The $`4{,}000`$ draws of each fit give a bulk effective sample size between $`3{,}013`$ and $`3{,}799`$ for the two NUTS fits and for HMC. For MCLMC it is between $`1{,}242`$ and $`1{,}797`$, because consecutive MCLMC draws are more correlated.

## Posterior predictive check

The last check uses the posterior predictive draws of the BlackRo NUTS fit. The next figure shows the observations against the posterior predictive mean and the $`94\%`$ HDI of the posterior predictive distribution, over the covariate $`x`$. `az.plot_lm` reads all of it from the tree. The title gives the share of observations inside the band.

``` python
# Share of observations inside the band, for the title
obs = nuts_idata["observed_data"]["obs"]
obs_hdi = az.hdi(nuts_idata["posterior_predictive"]["obs"])
inside = (obs >= obs_hdi.sel(ci_bound="lower")) & (obs <= obs_hdi.sel(ci_bound="upper"))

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
    figure_kwargs={"figsize": (10, 6)},
)

ax = pc.get_viz("plot", "x")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set(xlabel="x", ylabel="y")
ax.set_title(
    rf"{100 * float(inside.mean()):.1f}$\%$ of the observations are inside the $94\%$ HDI",
    fontweight="bold",
);
```

![](getting_started_files/figure-html/_src-getting_started-cell-14-output-1.png)

The posterior predictive mean is a straight line through the observations, and the band is about $`2`$ units wide everywhere. It contains $`94.5\%`$ of the observations, which matches its nominal $`94\%`$. The model reproduces the data, as it must for data that we simulated from it.

## Beyond MCMC: the log evidence with sequential Monte Carlo

Not every BlackJAX algorithm produces a chain. Variational inference, sequential Monte Carlo (SMC) and nested sampling have entries of the same form as the samplers above, for example [`blackro.adaptive_tempered_smc`](../../reference/smc.adaptive_tempered_smc.md). Such an entry returns an object with a `run` method, which takes a key and the arguments of the model.

Adaptive tempered SMC starts with draws from the prior, the **particles**, and moves them to the posterior through a sequence of intermediate distributions. On the way it estimates the **log evidence**, the logarithm of the probability of the data under the model, which MCMC does not give. `run` is a traceable JAX function, so we compile it with `jax.jit`.

``` python
smc = blackro.adaptive_tempered_smc(model, num_particles=4_000)

rng_key, rng_subkey = random.split(rng_key)
smc_result = jax.jit(smc.run)(rng_subkey, x, y)

# A run that did not reach the posterior returns marked draws, so we check before we use them
assert bool(smc_result.converged)
```

The result holds the posterior draws on the sites of the model, as `mcmc.get_samples()` does. These draws have no chains, so ArviZ takes them through [`blackro.inference_adapter`](../../reference/util.inference_adapter.md), and the tree has one [sample](../../reference/mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel.sample) dimension. The draws of `mcmc.get_samples()` go through the same adapter, so ArviZ can compare both runs in one call.

The next figure shows the two posteriors of each parameter with `az.plot_dist`. The horizontal line in the same color is the $`94\%`$ HDI, and the point on it is the posterior mean, with its value above. The dashed line is the true value. The title of the figure gives the log evidence and the number of tempering steps.

``` python
# Both runs have 4_000 draws along the one dimension `sample`
draws = {
    "BlackRo NUTS": nuts_mcmc.get_samples(),
    "BlackRo adaptive tempered SMC": smc_result.samples,
}

pc = az.plot_dist(
    {
        name: az.from_numpyro(blackro.inference_adapter(model, samples, model_args=(x, y)))
        for name, samples in draws.items()
    },
    var_names=var_names,
    sample_dims="sample",
    kind="kde",
    visuals={"point_estimate_text": {"round_to": 3}},
    figure_kwargs={"figsize": (12, 5)},
)

az.add_lines(pc, values=true_values, visuals={"ref_line": {"color": "black", "zorder": 3}})
pc.add_legend("model", title="algorithm", loc="outside right upper", fontsize=10)
pc.viz["figure"].item().suptitle(
    "SMC and NUTS posteriors (dashed line: true value)\n"
    f"log evidence {float(smc_result.log_evidence):.2f}, "
    f"{int(smc_result.num_iterations)} tempering steps",
    fontweight="bold",
);
```

![](getting_started_files/figure-html/_src-getting_started-cell-16-output-1.png)

The run reached the posterior in $`13`$ tempering steps, and the log evidence is $`-160.38`$. The two posteriors lie on top of each other for all three parameters. The posterior means differ by at most $`0.001`$: `a` is $`1.037`$ with SMC and $`1.036`$ with NUTS, and `b` and `sigma` are $`2.078`$ and $`0.514`$ with both. So SMC gives the same posterior as NUTS here, and the log evidence in addition. One value of the log evidence says little on its own: it is the number to compare between two models of the same data.

## Next steps

- The [API reference](../../reference/index.md) lists the entries by family. The limits of an algorithm are in the `Notes` of its entry.
- [Spline regression](spline_regression.md) compares NUTS, MCLMC, Pathfinder, multi-path Pathfinder and stochastic variational inference on a larger model.
- [`BlackJAXKernel`](../../reference/mcmc.BlackJAXKernel.md) documents the contract of the kernel behind every MCMC entry, with examples of other adaptations and of cross-chain adaptations.
- [`sgld`](../../reference/sgmcmc.sgld.md) and the other stochastic gradient samplers run on a model with a subsampled plate.
- [`meanfield_vi`](../../reference/vi.meanfield_vi.md) and the other variational entries also give a NumPyro guide, for `Predictive` and `az.from_numpyro_svi`.
- [`nss`](../../reference/ns.nss.md) estimates the log evidence with nested sampling.
