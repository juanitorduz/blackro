# API Reference

## MCMC

One entry per BlackJAX sampler. Each returns a kernel for numpyro.infer.MCMC.

[mcmc.nuts()](mcmc.nuts.md#blackro.mcmc.nuts)  
Run `blackjax.nuts`, the No-U-Turn sampler, on a NumPyro model.

[mcmc.hmc()](mcmc.hmc.md#blackro.mcmc.hmc)  
Run `blackjax.hmc`, Hamiltonian Monte Carlo with a fixed trajectory, on a NumPyro model.

[mcmc.mclmc()](mcmc.mclmc.md#blackro.mcmc.mclmc)  
Run `blackjax.mclmc`, microcanonical Langevin Monte Carlo, on a NumPyro model.

[mcmc.adjusted_mclmc()](mcmc.adjusted_mclmc.md#blackro.mcmc.adjusted_mclmc)  
Run `blackjax.adjusted_mclmc`, MCLMC with a Metropolis step, on a NumPyro model.

[mcmc.adjusted_mclmc_dynamic()](mcmc.adjusted_mclmc_dynamic.md#blackro.mcmc.adjusted_mclmc_dynamic)  
Run `blackjax.adjusted_mclmc_dynamic` on a NumPyro model.

[mcmc.mhmc()](mcmc.mhmc.md#blackro.mcmc.mhmc)  
Run `blackjax.mhmc`, multinomial HMC, on a NumPyro model.

[mcmc.dhmc()](mcmc.dhmc.md#blackro.mcmc.dhmc)  
Run `blackjax.dhmc`, dynamic HMC, with random trajectory lengths, on a NumPyro model.

[mcmc.dmhmc()](mcmc.dmhmc.md#blackro.mcmc.dmhmc)  
Run `blackjax.dmhmc`, dynamic multinomial HMC, on a NumPyro model.

[mcmc.rmhmc()](mcmc.rmhmc.md#blackro.mcmc.rmhmc)  
Run `blackjax.rmhmc`, Riemannian manifold HMC, on a NumPyro model.

[mcmc.ghmc()](mcmc.ghmc.md#blackro.mcmc.ghmc)  
Run `blackjax.ghmc`, generalized HMC, with persistent momentum, on a NumPyro model.

[mcmc.mala()](mcmc.mala.md#blackro.mcmc.mala)  
Run `blackjax.mala`, the Metropolis-adjusted Langevin algorithm, on a NumPyro model.

[mcmc.barker()](mcmc.barker.md#blackro.mcmc.barker)  
Run `blackjax.barker`, the Barker proposal, on a NumPyro model.

[mcmc.rmh()](mcmc.rmh.md#blackro.mcmc.rmh)  
Run `blackjax.rmh`, random walk Metropolis-Hastings, on a NumPyro model.

[mcmc.irmh()](mcmc.irmh.md#blackro.mcmc.irmh)  
Run `blackjax.irmh`, independent Metropolis-Hastings, on a NumPyro model.

[mcmc.additive_step_random_walk()](mcmc.additive_step_random_walk.md#blackro.mcmc.additive_step_random_walk)  
Run `blackjax.additive_step_random_walk` on a NumPyro model.

[mcmc.slice_sampling()](mcmc.slice_sampling.md#blackro.mcmc.slice_sampling)  
Run `blackjax.slice_sampling`, hit-and-run slice sampling, on a NumPyro model.

[mcmc.coordinate_slice()](mcmc.coordinate_slice.md#blackro.mcmc.coordinate_slice)  
Run `blackjax.coordinate_slice` on a NumPyro model.

[mcmc.gist_step_size()](mcmc.gist_step_size.md#blackro.mcmc.gist_step_size)  
Run `blackjax.gist_step_size`, GIST with a self-tuned step size, on a NumPyro model.

[mcmc.gist_trajectory_length()](mcmc.gist_trajectory_length.md#blackro.mcmc.gist_trajectory_length)  
Run `blackjax.gist_trajectory_length` on a NumPyro model.

[mcmc.elliptical_slice()](mcmc.elliptical_slice.md#blackro.mcmc.elliptical_slice)  
Run `blackjax.elliptical_slice` on a NumPyro model. Needs double precision.

[mcmc.mgrad_gaussian()](mcmc.mgrad_gaussian.md#blackro.mcmc.mgrad_gaussian)  
Run `blackjax.mgrad_gaussian` on a NumPyro model.

[mcmc.laplace_hmc()](mcmc.laplace_hmc.md#blackro.mcmc.laplace_hmc)  
Run `blackjax.laplace_hmc` on a NumPyro model.

[mcmc.laplace_mhmc()](mcmc.laplace_mhmc.md#blackro.mcmc.laplace_mhmc)  
Run `blackjax.laplace_mhmc` on a NumPyro model.

[mcmc.laplace_dhmc()](mcmc.laplace_dhmc.md#blackro.mcmc.laplace_dhmc)  
Run `blackjax.laplace_dhmc` on a NumPyro model.

[mcmc.laplace_dmhmc()](mcmc.laplace_dmhmc.md#blackro.mcmc.laplace_dmhmc)  
Run `blackjax.laplace_dmhmc` on a NumPyro model.

## The kernel

The NumPyro kernel behind every MCMC entry, for a sampler or an adaptation without one.

[mcmc.BlackJAXKernel](mcmc.BlackJAXKernel.md#blackro.mcmc.BlackJAXKernel)  
Run any BlackJAX MCMC sampler with `numpyro.infer.MCMC`.

[mcmc.KernelState](mcmc.KernelState.md#blackro.mcmc.KernelState)  
State that `numpyro.infer.MCMC` carries from step to step.

## Adaptation

BlackJAX tuners whose call shape does not fit the kernel as they are.

[adaptation.mclmc_adaptation()](adaptation.mclmc_adaptation.md#blackro.adaptation.mclmc_adaptation)  
Tune `L`, the step size and the diagonal preconditioner of `blackjax.mclmc`.

[adaptation.adjusted_mclmc_adaptation()](adaptation.adjusted_mclmc_adaptation.md#blackro.adaptation.adjusted_mclmc_adaptation)  
Tune the step size, the preconditioner and the number of steps of `blackjax.adjusted_mclmc`.

[adaptation.adjusted_mclmc_dynamic_adaptation()](adaptation.adjusted_mclmc_dynamic_adaptation.md#blackro.adaptation.adjusted_mclmc_dynamic_adaptation)  
Tune the step size, the preconditioner and the steps of `blackjax.adjusted_mclmc_dynamic`.

[adaptation.chees_adaptation()](adaptation.chees_adaptation.md#blackro.adaptation.chees_adaptation)  
Tune the step size and the trajectory length of `blackjax.dhmc` with ChEES, on all chains.

## Stochastic gradient MCMC

BlackJAX's stochastic gradient samplers, with the minibatch picked by the model.

[sgmcmc.sgld()](sgmcmc.sgld.md#blackro.sgmcmc.sgld)  
Run `blackjax.sgld`, stochastic gradient Langevin dynamics, on a NumPyro model.

[sgmcmc.sghmc()](sgmcmc.sghmc.md#blackro.sgmcmc.sghmc)  
Run `blackjax.sghmc`, stochastic gradient Hamiltonian Monte Carlo, on a NumPyro model.

[sgmcmc.sgnht()](sgmcmc.sgnht.md#blackro.sgmcmc.sgnht)  
Run `blackjax.sgnht`, the stochastic gradient Nosé-Hoover thermostat, on a NumPyro model.

[sgmcmc.csgld()](sgmcmc.csgld.md#blackro.sgmcmc.csgld)  
Run `blackjax.csgld`, contour stochastic gradient Langevin dynamics, on a NumPyro model.

[sgmcmc.keyed_minibatch()](sgmcmc.keyed_minibatch.md#blackro.sgmcmc.keyed_minibatch)  
Turn a BlackJAX stochastic gradient sampler into a plain `SamplingAlgorithm`.

## Variational inference

BlackJAX's approximations behind an object with run, a NumPyro guide and a result.

[vi.meanfield_vi()](vi.meanfield_vi.md#blackro.vi.meanfield_vi)  
Mean-field variational inference, `blackjax.meanfield_vi` on a model.

[vi.fullrank_vi()](vi.fullrank_vi.md#blackro.vi.fullrank_vi)  
Full-rank variational inference, `blackjax.fullrank_vi` on a model.

[vi.pathfinder()](vi.pathfinder.md#blackro.vi.pathfinder)  
Pathfinder, `blackjax.pathfinder` on a model.

[vi.multipathfinder()](vi.multipathfinder.md#blackro.vi.multipathfinder)  
Multi-path Pathfinder, `blackjax.multipathfinder` on a model.

[vi.svgd()](vi.svgd.md#blackro.vi.svgd)  
Stein variational gradient descent, `blackjax.svgd` on a model.

[vi.VI](vi.VI.md#blackro.vi.VI)  
Run a variational approximation on a NumPyro model.

[vi.VIResult](vi.VIResult.md#blackro.vi.VIResult)  
Result of [run](../reference/vi.VI.md#blackro.vi.VI.run); every leaf is an array.

## Sequential Monte Carlo

BlackJAX's tempering algorithms, with posterior draws and the log evidence.

[smc.tempered_smc()](smc.tempered_smc.md#blackro.smc.tempered_smc)  
Run `blackjax.tempered_smc` on a NumPyro model: tempered SMC with a fixed schedule.

[smc.adaptive_tempered_smc()](smc.adaptive_tempered_smc.md#blackro.smc.adaptive_tempered_smc)  
Run `blackjax.adaptive_tempered_smc` on a NumPyro model: the schedule follows the ESS.

[smc.persistent_sampling_smc()](smc.persistent_sampling_smc.md#blackro.smc.persistent_sampling_smc)  
Run `blackjax.persistent_sampling_smc` on a NumPyro model, with a fixed schedule.

[smc.adaptive_persistent_sampling_smc()](smc.adaptive_persistent_sampling_smc.md#blackro.smc.adaptive_persistent_sampling_smc)  
Run `blackjax.adaptive_persistent_sampling_smc` on a NumPyro model.

[smc.inner_kernel_tuning()](smc.inner_kernel_tuning.md#blackro.smc.inner_kernel_tuning)  
Run `blackjax.inner_kernel_tuning` on a NumPyro model.

[smc.pretuning()](smc.pretuning.md#blackro.smc.pretuning)  
Run `blackjax.pretuning` on a NumPyro model.

[smc.SMC](smc.SMC.md#blackro.smc.SMC)  
A tempering algorithm of BlackJAX on a NumPyro model, ready to run.

[smc.SMCResult](smc.SMCResult.md#blackro.smc.SMCResult)  
Result of [run](../reference/smc.SMC.md#blackro.smc.SMC.run); every leaf is an array.

## Nested sampling

BlackJAX's nested samplers, with posterior draws and the log evidence.

[ns.nss()](ns.nss.md#blackro.ns.nss)  
Nested slice sampling, `blackjax.nss`, on a NumPyro model.

[ns.nsswig()](ns.nsswig.md#blackro.ns.nsswig)  
Nested slice-within-Gibbs sampling, `blackjax.nsswig`, on a NumPyro model.

[ns.NS](ns.NS.md#blackro.ns.NS)  
A nested sampler of BlackJAX on a NumPyro model, ready to run.

[ns.NSResult](ns.NSResult.md#blackro.ns.NSResult)  
Result of [run](../reference/ns.NS.md#blackro.ns.NS.run); every leaf is an array.

## Utilities

The way to ArviZ, the inputs of the particle samplers, and the checks the entries share.

[util.inference_adapter()](util.inference_adapter.md#blackro.util.inference_adapter)  
Wrap the draws of one run that is not MCMC for `arviz.from_numpyro`.

[util.prior_and_likelihood()](util.prior_and_likelihood.md#blackro.util.prior_and_likelihood)  
Split a model into what BlackJAX's SMC and nested samplers consume.

[util.minibatch_model()](util.minibatch_model.md#blackro.util.minibatch_model)  
Return the model to evaluate with a fresh key, or one that raises when that is unsafe.

[util.mark_unconverged()](util.mark_unconverged.md#blackro.util.mark_unconverged)  
Return `value`, or a mark of the same type when a run did not converge.

[util.keywords()](util.keywords.md#blackro.util.keywords)  
Read the keywords that a BlackJAX function takes.

[util.check_keywords()](util.check_keywords.md#blackro.util.check_keywords)  
Fail for a keyword that an entry does not take, and for a required one that is missing.

## Types

Type aliases of the signatures.

[typing.Model](typing.Model.md#blackro.typing.Model)  
A NumPyro model.

[typing.InitStrategy](typing.InitStrategy.md#blackro.typing.InitStrategy)  
A NumPyro initialization strategy, for example `numpyro.infer.init_to_uniform`.

[typing.Position](typing.Position.md#blackro.typing.Position)  
One unconstrained value per latent site, keyed by the name of the site.

[typing.Sites](typing.Sites.md#blackro.typing.Sites)  
Values of the sites of a model, keyed by name, as `mcmc.get_samples()` returns them.

[typing.LogDensityFn](typing.LogDensityFn.md#blackro.typing.LogDensityFn)  
A log density, called with a [Position](../reference/typing.Position.md#blackro.typing.Position); a stochastic one also takes a PRNG key.

[typing.Algorithm](typing.Algorithm.md#blackro.typing.Algorithm)  
Builds a BlackJAX sampler, called as `algorithm(logdensity_fn, **parameters)`.

[typing.Adaptation](typing.Adaptation.md#blackro.typing.Adaptation)  
Builds a BlackJAX adaptation, called as `adaptation(logdensity_fn)`.

[typing.ResamplingFn](typing.ResamplingFn.md#blackro.typing.ResamplingFn)  
A function of `blackjax.smc.resampling`, called as `resample(rng_key, weights, num_samples)`.

[typing.StepFn](typing.StepFn.md#blackro.typing.StepFn)  
A BlackJAX kernel, called as `step(rng_key, state, logdensity_fn, **parameters)`.

[typing.InitFn](typing.InitFn.md#blackro.typing.InitFn)  
Builds the first state of a BlackJAX kernel, called as `init(position, logdensity_fn)`.

## Names

Names and constants shared with NumPyro and BlackJAX.

[names.Field](names.Field.md#blackro.names.Field)  
NumPyro names of [KernelState](../reference/mcmc.KernelState.md#blackro.mcmc.KernelState).

[names.Info](names.Info.md#blackro.names.Info)  
BlackJAX names of the diagnostics that the package reads from a sampler's `info`.

[names.State](names.State.md#blackro.names.State)  
BlackJAX names of the sampler state that the package reads by name.

[names.SiteType](names.SiteType.md#blackro.names.SiteType)  
NumPyro site types that the package matches in a model trace.

[names.Parameter](names.Parameter.md#blackro.names.Parameter)  
BlackJAX parameter names that the MCMC entries route, set or read by name.

[names.Tempering](names.Tempering.md#blackro.names.Tempering)  
BlackJAX names and BlackRo defaults of the entries of `blackro.smc`.

[names.DEFAULT](names.DEFAULT.md#blackro.names.DEFAULT)  
Value of `adaptation` that selects the default tuner of an MCMC entry.

[names.SAMPLE_DIM](names.SAMPLE_DIM.md#blackro.names.SAMPLE_DIM)  
Name of the one sample dimension of a run that is not MCMC, as ArviZ names it for SVI.

[names.POSTPROCESS_SEED](names.POSTPROCESS_SEED.md#blackro.names.POSTPROCESS_SEED)  
Seed of the subsampled plates when a position is mapped back to the sites of the model.

[names.ADAPTATION_NUM_STEPS](names.ADAPTATION_NUM_STEPS.md#blackro.names.ADAPTATION_NUM_STEPS)  
Default budget of `run` in the tuners of `blackro.adaptation`, as in BlackJAX's own tuners.

[names.SMC_MIN_PARTICLES](names.SMC_MIN_PARTICLES.md#blackro.names.SMC_MIN_PARTICLES)  
Smallest number of particles whose weights can be compared.

[names.SAME_MATRIX_TOLERANCE](names.SAME_MATRIX_TOLERANCE.md#blackro.names.SAME_MATRIX_TOLERANCE)  
Largest relative difference at which `covariance` and `cov_svd` of [mgrad_gaussian](../reference/mcmc.mgrad_gaussian.md#blackro.mcmc.mgrad_gaussian) agree.

[names.NS_LIVE_PER_DELETE](names.NS_LIVE_PER_DELETE.md#blackro.names.NS_LIVE_PER_DELETE)  
Live points per deleted point in the default `num_delete` of the nested sampling entries.

[names.NS_MIN_INNER_STEPS](names.NS_MIN_INNER_STEPS.md#blackro.names.NS_MIN_INNER_STEPS)  
Floor of the default `num_inner_steps` of the nested sampling entries, as BlackJAX advises.

[names.NS_INNER_STEPS_PER_DIMENSION](names.NS_INNER_STEPS_PER_DIMENSION.md#blackro.names.NS_INNER_STEPS_PER_DIMENSION)  
Default `num_inner_steps` of the nested sampling entries per dimension, as BlackJAX advises.

[names.NS_VOLUME_PATHS](names.NS_VOLUME_PATHS.md#blackro.names.NS_VOLUME_PATHS)  
Simulated sequences of prior volumes per nested sampling run, BlackJAX's default of `shape`.

[names.MCLMC_PRECONDITIONER_DIVISOR](names.MCLMC_PRECONDITIONER_DIVISOR.md#blackro.names.MCLMC_PRECONDITIONER_DIVISOR)  
With a preconditioner, BlackJAX's MCLMC tuner adds one step per three of its second stage.

[names.ADJUSTED_MCLMC_MIN_STEPS](names.ADJUSTED_MCLMC_MIN_STEPS.md#blackro.names.ADJUSTED_MCLMC_MIN_STEPS)  
Smallest `target_num_integration_steps` of the adjusted MCLMC tuner, BlackJAX's `_AVG_FLOOR`.
