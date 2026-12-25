# mcmc.BlackJAXKernel

Run any BlackJAX MCMC sampler with `numpyro.infer.MCMC`.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L157-L495)

``` python
mcmc.BlackJAXKernel(
    model,
    algorithm,
    adaptation=None,
    *,
    cross_chain=False,
    init_strategy=init_to_uniform,
    validate_grad=True,
    **parameters,
)
```

`num_warmup` of `MCMC` is the budget of the adaptation. Without an adaptation it is ordinary burn-in.

## Parameters

`model: Callable[…, Any]`  
NumPyro model.

`algorithm: Callable[…, SamplingAlgorithm]`  
Called as `algorithm(logdensity_fn, **parameters)`, returns a BlackJAX `SamplingAlgorithm`. The MCMC samplers in the `blackjax` namespace have this shape.

`adaptation: Callable[…, AdaptationAlgorithm] | None = None`  
Called as `adaptation(logdensity_fn)`, returns a BlackJAX `AdaptationAlgorithm`, for example `partial(blackjax.window_adaptation, blackjax.nuts)`.

`cross_chain: bool = False`  
Hand all chains to one adaptation (MEADS, ChEES). Needs `chain_method="vectorized"`. All chains then share the tuned values.

`init_strategy: Callable[…, Any] = init_to_uniform`  
NumPyro initialization strategy.

`validate_grad: bool = True`  
Whether the starting point must have finite gradients. Set it to `False` for a gradient-free sampler on a model that JAX cannot differentiate in reverse mode.

`**parameters: Any`  
Fixed parameters of `algorithm`, under BlackJAX's names. A parameter that the adaptation also returns raises `TypeError`. A setting the adaptation does not return, such as `integrator`, must be given both here and to the adaptation.

## Notes

- **Fixed parameters need a sensible start.** With a hand-set step size, pass `init_params` near the mode to `MCMC.run`: a step size that fits the mode is too large in the tails, and a chain that starts there can stay frozen.
- **Warmup draws are not available.** `collect_warmup=True` returns copies of the state after the adaptation. NumPyro's progress bar does not show the adaptation; `with blackjax.progress_bar(): mcmc.run(...)` does, and it needs the extra `blackjax[progress]`.
- **Parallel chains on a CPU.** Call `numpyro.set_host_device_count(n)` before importing `blackjax` or `blackro`: BlackJAX starts the JAX backend at import, and the call has no effect after that. `chain_method="vectorized"` needs no such call.
- **Compilation.** The adaptation and the sampling loop are two compiled programs, so a run compiles about twice as long as NumPyro's own NUTS. Chains of one run share them. Every call of `MCMC.run` compiles the adaptation again, also with the same data and with `jit_model_args=True`.
- **The whole adaptation is compiled.** A tuner that converts a traced value in Python cannot run here, for example `blackjax.mclmc_lrd_warmup`.
- **Continuation.** To continue from `mcmc.last_state`, use the same kernel object or pickle the whole `MCMC` object: static settings and the model's density are on the kernel, not in the state. A fresh kernel raises with `num_warmup=0`. With `num_warmup > 0` it does not raise: it runs its own adaptation and continues the saved state with its own static settings.
- **Cross-chain adaptations need starts near the posterior.** From the default starts, MEADS can fail in every chain and ChEES can leave single chains stuck. Pass `init_params` that are near the posterior and differ across chains.
- **Chain methods agree in distribution.** Draw by draw they can differ after a long warmup, as with NumPyro's own NUTS.
- **`param` sites keep the value of the first run** on a kernel, as in NumPyro's HMC.
- **`numpyro.prng_key()` in a model** gives one fixed draw for an exact sampler, as with NumPyro's own kernels.
- **A sampler must keep one position per latent site.** `blackjax.orbital_hmc` and the Laplace samplers do not, so they raise here. The Laplace samplers have entries that add the missing sites, for example [laplace_hmc()](../reference/mcmc.laplace_hmc.md#blackro.mcmc.laplace_hmc).

## Examples

A sampler with fixed parameters:

``` python
kernel = BlackJAXKernel(model, blackjax.slice_sampling, width=0.2)
mcmc = MCMC(kernel, num_warmup=1_000, num_samples=1_000)
mcmc.run(random.key(0), x, y)
```

Another adaptation for NUTS. BlackJAX's window, low-rank, staged and Pathfinder adaptations fit through `functools.partial`:

``` python
low_rank = partial(blackjax.window_adaptation_low_rank, blackjax.nuts)
kernel = BlackJAXKernel(model, blackjax.nuts, low_rank)
```

MEADS fits the same way. It tunes all chains together, and their number is divisible by 4:

``` python
meads = partial(blackjax.meads_adaptation, num_chains=32)
kernel = BlackJAXKernel(model, blackjax.ghmc, meads, cross_chain=True)
mcmc = MCMC(
    kernel, num_warmup=1_000, num_samples=500, num_chains=32, chain_method="vectorized"
)
mcmc.run(random.key(0), x, y, init_params=starts_near_the_posterior)
```

ChEES, another cross-chain adaptation, takes more arguments than the others, so [chees_adaptation()](../reference/adaptation.chees_adaptation.md#blackro.adaptation.chees_adaptation) wraps it:

``` python
chees = partial(blackro.chees_adaptation, num_chains=32, step_size=0.1, optim=optax.adam(0.02))
kernel = BlackJAXKernel(model, blackjax.dhmc, chees, cross_chain=True)
mcmc = MCMC(
    kernel, num_warmup=1_000, num_samples=500, num_chains=32, chain_method="vectorized"
)
mcmc.run(random.key(0), x, y, init_params=starts_near_the_posterior)
```

## Methods

| Name | Description |
|----|----|
| [\_\_getstate\_\_()](#blackro.mcmc.BlackJAXKernel.__getstate__) | Leave the compiled adaptation out of pickles. |
| [init()](#blackro.mcmc.BlackJAXKernel.init) | Initialize the model, run the adaptation and return the first state. |
| [postprocess_fn()](#blackro.mcmc.BlackJAXKernel.postprocess_fn) | Return the map from the unconstrained position to the sites of the model. |
| [sample()](#blackro.mcmc.BlackJAXKernel.sample) | Advance every chain by one step, or skip while the warmup budget is spent. |

### \_\_getstate\_\_()

Leave the compiled adaptation out of pickles.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L493-L495)

``` python
__getstate__()
```

### init()

Initialize the model, run the adaptation and return the first state.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L321-L433)

``` python
init(
    rng_key,
    num_warmup,
    init_params,
    model_args,
    model_kwargs,
)
```

#### Parameters

`rng_key: Array`  
One PRNG key, or one key per chain with `chain_method="vectorized"`.

`num_warmup: int`  
Number of steps the adaptation may spend.

`init_params: dict[str, Array] | None`  
Unconstrained starting position, or `None` to use `init_strategy`.

`model_args: tuple[Any, …]`  
Positional arguments of the model.

`model_kwargs: dict[str, Any] | None`  
Keyword arguments of the model.

#### Returns

`KernelState`  
The state after the adaptation, with `skip` set to `num_warmup`.

#### Raises

`ValueError`  
If `cross_chain=True`, an adaptation runs and the keys are not batched, or if the sampler does not keep one position per latent site.

`AttributeError`  
If the state of the sampler has no `position`.

### postprocess_fn()

Return the map from the unconstrained position to the sites of the model.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L471-L491)

``` python
postprocess_fn(
    model_args,
    model_kwargs,
)
```

#### Parameters

`model_args: tuple[Any, …]`  
Positional arguments of the model.

`model_kwargs: dict[str, Any] | None`  
Keyword arguments of the model.

#### Returns

`Callable`  
Maps one unconstrained position to the constrained latent sites and the deterministic sites.

### sample()

Advance every chain by one step, or skip while the warmup budget is spent.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/mcmc.py#L435-L469)

``` python
sample(
    state,
    model_args,
    model_kwargs,
)
```

#### Parameters

`state: KernelState`  
Current state.

`model_args: tuple[Any, …]`  
Positional arguments of the model.

`model_kwargs: dict[str, Any] | None`  
Keyword arguments of the model.

#### Returns

`KernelState`  
The next state.
