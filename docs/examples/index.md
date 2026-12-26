# Examples

![](thumbnails/getting_started.png)

Getting started

Fit a linear regression with BlackJAX NUTS, MCLMC and HMC through the MCMC class of NumPyro, compare the posteriors with the NUTS sampler of NumPyro, and estimate the log evidence with sequential Monte Carlo.

![](thumbnails/low_rank_adaptation.png)

Low-rank mass matrix adaptation in the style of nutpie

Tune NUTS with the low-rank mass matrix adaptation of nutpie through BlackRo, on a model with crossed varying intercepts and a strongly correlated posterior, and compare it with the diagonal and the dense window adaptation.

![](thumbnails/pathfinder_initialization.png)

Pathfinder initialization for NUTS

Start NUTS from a Pathfinder fit in two ways, and measure on a hierarchical Poisson regression with correlated covariates what the start and the metric of Pathfinder change, for warmup budgets from 50 to 1,000 steps.

![](thumbnails/spline_regression.png)

Spline regression: MCMC and variational inference

Fit a Bayesian spline regression with BlackJAX NUTS, MCLMC, Pathfinder, multi-path Pathfinder and stochastic variational inference, and compare the five posteriors with ArviZ.
