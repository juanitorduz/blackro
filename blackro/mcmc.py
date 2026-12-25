"""The NumPyro kernel that runs any BlackJAX sampler, and its two presets.

The contract of the kernel, in the order a run meets it:

- **Samplers and adaptations are BlackJAX's own.** A sampler is called as
  `algorithm(logdensity_fn, **parameters)` and returns a `blackjax.base.SamplingAlgorithm`. An
  adaptation is called as `adaptation(logdensity_fn)` and returns a
  `blackjax.base.AdaptationAlgorithm`. Parameters keep BlackJAX's names.
- **`num_warmup` is the budget of the adaptation.** The adaptation runs inside `init`, and the
  loop of `numpyro.infer.MCMC` then skips `num_warmup` iterations. Without an adaptation,
  `num_warmup` is ordinary burn-in.
- **A parameter is given once.** A parameter that the user fixes and the adaptation also returns
  raises `TypeError`. A setting that the adaptation does not return, such as `integrator`, goes to
  both the sampler and the adaptation.
- **Tuned arrays live in the state, one set per chain,** or one set that all chains share with
  `cross_chain=True`. Everything else that an adaptation returns is a static setting and stays
  on the kernel.
- **NumPyro names outside, BlackJAX names inside.** `MCMC`, `Predictive` and ArviZ read `z`,
  `diverging` and the other NumPyro names of `KernelState`; the BlackJAX objects are in `state`,
  `info` and `parameters`.
- **One density per kernel.** `MCMC` compiles the sampling loop once, so every chain and every
  later run uses the log density that the first `init` built, with its values of `param` sites.
  What follows from the model arguments of a run, such as the bounds of a support or a
  subsampled plate, is read again in every `init`.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
from blackjax.base import AdaptationAlgorithm, SamplingAlgorithm
from jax import Array, lax, random, vmap
from numpyro.handlers import seed
from numpyro.infer import init_to_uniform
from numpyro.infer.mcmc import MCMCKernel
from numpyro.infer.util import initialize_model, potential_energy
from numpyro.util import is_prng_key

from blackro.adaptation import mclmc_adaptation
from blackro.names import POSTPROCESS_SEED, Field, Info, SiteType, State
from blackro.sgmcmc import minibatch_model


class KernelState(NamedTuple):
    """What `numpyro.infer.MCMC` carries from step to step.

    The fields hold BlackJAX objects unchanged, so `extra_fields=("info.acceptance_rate",
    "parameters.step_size")` works. The properties give the same values under the names that
    NumPyro's own kernels use. ArviZ's NumPyro converter reads those names, so
    `extra_fields=("num_steps", "energy")` and `arviz.from_numpyro(mcmc)` work as with
    `numpyro.infer.NUTS`. A property raises `ValueError` when the sampler has no such
    quantity, for example `energy` for a slice sampler.

    Attributes
    ----------
    state
        State of the BlackJAX sampler. Its `position` has one entry per latent site.
    info
        What BlackJAX returned with the last step (zeros before the first step).
    parameters
        Tuned parameters of this chain, all arrays. Empty without an adaptation.
    skip
        Loop iterations still to skip, because the adaptation already spent the warmup.
    rng_key
        Key of the next step.
    """

    state: Any
    info: Any
    parameters: dict[str, Any]
    skip: Array
    rng_key: Array

    @property
    def z(self) -> dict[str, Array]:
        """Unconstrained position."""
        return self.state.position

    @property
    def diverging(self) -> Array:
        """Whether the last step diverged (`False` for samplers without the concept)."""
        if hasattr(self.info, Info.NONANS):  # MCLMC reports the opposite: no failure
            return ~getattr(self.info, Info.NONANS)
        return getattr(self.info, Info.IS_DIVERGENT, jnp.zeros(jnp.shape(self.skip), bool))

    @property
    def potential_energy(self) -> Array:
        """Minus the log density in the sampler state; ArviZ stores its negative as `lp`.

        `blackjax.elliptical_slice` and `blackjax.mgrad_gaussian` keep only the non-Gaussian
        factor of the density in their state, so for them this is not the joint density.
        """
        return -_read(self.state, State.LOGDENSITY, Field.POTENTIAL_ENERGY)

    @property
    def energy(self) -> Array:
        """Hamiltonian energy that BlackJAX reports for the last transition (HMC family).

        For `blackjax.hmc` this is the energy of the proposal, also when the step is rejected.
        NumPyro reports the energy of the state the chain keeps, so the energy diagnostics of a
        badly tuned `hmc` run look worse here than with `numpyro.infer.HMC`.
        """
        return _read(self.info, Info.ENERGY, Field.ENERGY)

    @property
    def num_steps(self) -> Array:
        """Integration steps of the last transition; ArviZ derives `tree_depth` from it."""
        return _read(self.info, Info.NUM_INTEGRATION_STEPS, Field.NUM_STEPS)

    @property
    def accept_prob(self) -> Array:
        """Acceptance rate of the last transition."""
        return _read(self.info, Info.ACCEPTANCE_RATE, Field.ACCEPT_PROB)

    @property
    def adapt_state(self) -> dict[str, Any]:
        """The tuned parameters, so that `extra_fields=("adapt_state.step_size",)` works."""
        return self.parameters


class BlackJAXKernel(MCMCKernel):
    """Run any BlackJAX MCMC sampler with `numpyro.infer.MCMC`.

    `num_warmup` of `MCMC` is the budget of the adaptation. Without an adaptation it is
    ordinary burn-in.

    Parameters
    ----------
    model
        NumPyro model.
    algorithm
        Called as `algorithm(logdensity_fn, **parameters)`, returns a BlackJAX
        `SamplingAlgorithm`. The MCMC samplers in the `blackjax` namespace have this shape.
    adaptation
        Called as `adaptation(logdensity_fn)`, returns a BlackJAX `AdaptationAlgorithm`, for
        example `partial(blackjax.window_adaptation, blackjax.nuts)`.
    cross_chain
        Hand all chains to one adaptation (MEADS, ChEES). Needs `chain_method="vectorized"`.
        All chains then share the tuned values.
    init_strategy
        NumPyro initialization strategy.
    validate_grad
        Whether the starting point must have finite gradients. Set it to `False` for a
        gradient-free sampler on a model that JAX cannot differentiate in reverse mode.
    **parameters
        Fixed parameters of `algorithm`, under BlackJAX's names. A parameter that the
        adaptation also returns raises `TypeError`. A setting the adaptation does not return,
        such as `integrator`, must be given both here and to the adaptation.

    Notes
    -----
    - **Fixed parameters need a sensible start.** With a hand-set step size, pass `init_params`
      near the mode to `MCMC.run`: a step size that fits the mode is too large in the tails,
      and a chain that starts there can stay frozen.
    - **Warmup draws are not available.** `collect_warmup=True` returns copies of the state
      after the adaptation. NumPyro's progress bar does not show the adaptation;
      `with blackjax.progress_bar(): mcmc.run(...)` does, and it needs the extra
      `blackjax[progress]`.
    - **Parallel chains on a CPU.** Call `numpyro.set_host_device_count(n)` before importing
      `blackjax` or `blackro`: BlackJAX starts the JAX backend at import, and the call has no
      effect after that. `chain_method="vectorized"` needs no such call.
    - **Compilation.** The adaptation and the sampling loop are two compiled programs, so a
      run compiles about twice as long as NumPyro's own NUTS. Chains of one run share them.
      Every call of `MCMC.run` compiles the adaptation again, also with the same data and
      with `jit_model_args=True`.
    - **The whole adaptation is compiled.** A tuner that converts a traced value in Python
      cannot run here, for example `blackjax.mclmc_lrd_warmup`.
    - **Continuation.** To continue from `mcmc.last_state`, use the same kernel object or
      pickle the whole `MCMC` object: static settings and the model's density are on the
      kernel, not in the state. A fresh kernel raises with `num_warmup=0`. With
      `num_warmup > 0` it does not raise: it runs its own adaptation and continues the saved
      state with its own static settings.
    - **Cross-chain adaptations need starts near the posterior.** From the default starts,
      MEADS can fail in every chain and ChEES can leave single chains stuck. Pass `init_params`
      that are near the posterior and differ across chains.
    - **Chain methods agree in distribution.** Draw by draw they can differ after a long
      warmup, as with NumPyro's own NUTS.
    - **`param` sites keep the value of the first run** on a kernel, as in NumPyro's HMC.
    - **`numpyro.prng_key()` in a model** gives one fixed draw for an exact sampler, as with
      NumPyro's own kernels.
    - `blackjax.orbital_hmc` and the Laplace samplers do not return one position per latent
      site, so they raise.

    Examples
    --------
    A sampler with fixed parameters:

    ```python
    kernel = BlackJAXKernel(model, blackjax.slice_sampling, width=0.2)
    mcmc = MCMC(kernel, num_warmup=1_000, num_samples=1_000)
    mcmc.run(random.key(0), x, y)
    ```

    Another adaptation for NUTS. BlackJAX's window, low-rank, staged and Pathfinder adaptations
    fit through `functools.partial`:

    ```python
    low_rank = partial(blackjax.window_adaptation_low_rank, blackjax.nuts)
    kernel = BlackJAXKernel(model, blackjax.nuts, low_rank)
    ```

    MEADS fits the same way. It tunes all chains together, and their number is divisible by 4:

    ```python
    meads = partial(blackjax.meads_adaptation, num_chains=32)
    kernel = BlackJAXKernel(model, blackjax.ghmc, meads, cross_chain=True)
    mcmc = MCMC(
        kernel, num_warmup=1_000, num_samples=500, num_chains=32, chain_method="vectorized"
    )
    mcmc.run(random.key(0), x, y, init_params=starts_near_the_posterior)
    ```

    A cross-chain adaptation. ChEES takes more arguments than the other adaptations, so it
    needs a small function:

    ```python
    def chees(logdensity_fn):
        tuner = blackjax.chees_adaptation(logdensity_fn, num_chains=32)

        def run(rng_key, positions, num_steps):
            return tuner.run(rng_key, positions, 0.1, optax.adam(0.02), num_steps)

        return AdaptationAlgorithm(run)


    kernel = BlackJAXKernel(model, blackjax.dhmc, chees, cross_chain=True)
    mcmc = MCMC(
        kernel, num_warmup=1_000, num_samples=500, num_chains=32, chain_method="vectorized"
    )
    ```
    """

    sample_field = Field.Z
    default_fields = (Field.Z, Field.DIVERGING)

    def __init__(
        self,
        model: Callable[..., Any],
        algorithm: Callable[..., SamplingAlgorithm],
        adaptation: Callable[..., AdaptationAlgorithm] | None = None,
        *,
        cross_chain: bool = False,
        init_strategy: Callable[..., Any] = init_to_uniform,
        validate_grad: bool = True,
        **parameters: Any,
    ) -> None:
        self.model = model
        self._algorithm = algorithm
        self._adaptation = adaptation
        self._cross_chain = cross_chain
        self._init_strategy = init_strategy
        self._validate_grad = validate_grad
        self._parameters = parameters
        # Set by `init`. NumPyro's `MCMC` reads `_sample_fn` to see whether `init` has run.
        self._static: dict[str, Any] = {}
        self._warmup: tuple[Any, ...] = (None,)
        self._potential_fn_gen: Any = None
        self._fixed_sites: dict[str, Any] = {}
        self._postprocess_fn_gen: Any = None
        self._stochastic_model: Any = None
        self._sample_fn: Any = None

    def _logdensity_fn(
        self, model_args: tuple[Any, ...], model_kwargs: dict[str, Any] | None
    ) -> Callable[..., Array]:
        """Return the log density for these model arguments; with a key it is a random estimate."""
        model_kwargs = model_kwargs or {}
        potential_fn = self._potential_fn_gen(*model_args, **model_kwargs)

        def logdensity_fn(z: dict[str, Array], rng_key: Array | None = None) -> Array:
            if rng_key is None:
                return -potential_fn(z)
            # `potential_fn` pins `numpyro.prng_key()` to a constant, so evaluate the model itself.
            model = seed(self._stochastic_model, rng_key)
            return -potential_energy(model, model_args, model_kwargs, z)

        return logdensity_fn

    def _build(
        self,
        tuned: dict[str, Any],
        model_args: tuple[Any, ...],
        model_kwargs: dict[str, Any] | None,
    ) -> SamplingAlgorithm:
        """Build the BlackJAX sampler; a parameter given twice is a `TypeError`."""
        logdensity_fn = self._logdensity_fn(model_args, model_kwargs)
        return self._algorithm(logdensity_fn, **self._parameters, **self._static, **tuned)

    def init(
        self,
        rng_key: Array,
        num_warmup: int,
        init_params: dict[str, Array] | None,
        model_args: tuple[Any, ...],
        model_kwargs: dict[str, Any] | None,
    ) -> KernelState:
        """Initialize the model, run the adaptation and return the first state.

        Parameters
        ----------
        rng_key
            One PRNG key, or one key per chain with `chain_method="vectorized"`.
        num_warmup
            Number of steps the adaptation may spend.
        init_params
            Unconstrained starting position, or `None` to use `init_strategy`.
        model_args
            Positional arguments of the model.
        model_kwargs
            Keyword arguments of the model.

        Returns
        -------
        KernelState
            The state after the adaptation, with `skip` set to `num_warmup`.

        Raises
        ------
        ValueError
            If `cross_chain=True`, an adaptation runs and the keys are not batched, or if the
            sampler does not keep one position per latent site.
        AttributeError
            If the state of the sampler has no `position`.
        """
        batched = not is_prng_key(rng_key)
        adapt = self._adaptation is not None and num_warmup > 0
        if self._cross_chain and adapt and not batched:
            msg = 'cross_chain=True needs num_chains > 1 and chain_method="vectorized"'
            raise ValueError(msg)
        split = partial(random.split, num=3)
        keys = vmap(split, out_axes=1)(rng_key) if batched else split(rng_key)
        key_model, key_warmup, key_chain = keys
        model_info = initialize_model(
            key_model,
            self.model,
            init_strategy=self._init_strategy,
            dynamic_args=True,
            model_args=model_args,
            model_kwargs=model_kwargs,
            validate_grad=self._validate_grad,
        )
        # `MCMC` compiles `sample` once, so every chain and every later run must use the density
        # of the first `init`, which holds the values of `param` sites.
        if self._potential_fn_gen is None:
            self._potential_fn_gen = model_info.potential_fn
            self._fixed_sites = {
                name: {"type": site["type"], "value": site["value"]}
                for name, site in model_info.model_trace.items()
                if site["type"] in (SiteType.PARAM, SiteType.MUTABLE)
            }
        # Supports and plates follow the model arguments of this run, so the map back to the
        # sites and the minibatch check are built again, as NumPyro's HMC does for the former.
        self._postprocess_fn_gen = model_info.postprocess_fn
        trace_of_this_run = {**model_info.model_trace, **self._fixed_sites}
        self._stochastic_model = minibatch_model(self.model, trace_of_this_run)
        self._sample_fn = self.sample
        z = model_info.param_info.z if init_params is None else init_params

        def warmup(key: Array, z: dict[str, Array]) -> tuple[Any, dict[str, Any]]:
            if self._adaptation is None or not adapt:
                return self._build({}, model_args, model_kwargs).init(z, key), {}
            adaptation: Any = self._adaptation(self._logdensity_fn(model_args, model_kwargs))
            (state, parameters), _ = adaptation.run(key, z, num_steps=num_warmup)
            tuned = {k: v for k, v in parameters.items() if _is_array(v)}
            self._static = {k: v for k, v in parameters.items() if not _is_array(v)}
            return state, tuned

        def start(state: Any, tuned: dict[str, Any], key: Array) -> KernelState:
            step = self._build(tuned, model_args, model_kwargs).step
            stepped, info = jax.eval_shape(step, key, state)
            # Some samplers start with Python numbers in the state: give them the step's dtypes.
            state = jax.tree.map(lambda leaf, new: jnp.asarray(leaf, new.dtype), state, stepped)
            info = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), info)
            if hasattr(info, Info.NONANS):  # MCLMC: zeros would read as "the step failed"
                info = info._replace(**{Info.NONANS: ~getattr(info, Info.NONANS)})
            return KernelState(state, info, tuned, jnp.asarray(num_warmup if adapt else 0), key)

        def run(key_warmup: Array, z: dict[str, Array], key_chain: Array) -> KernelState:
            if not batched:
                return start(*warmup(key_warmup, z), key_chain)
            if self._cross_chain and adapt:
                state, tuned = warmup(key_warmup[0], z)
                in_axes = (0, None, 0)
                return vmap(start, in_axes, axis_size=len(key_chain))(state, tuned, key_chain)
            return vmap(lambda kw, z, kc: start(*warmup(kw, z), kc))(key_warmup, z, key_chain)

        # Compiled, so that XLA drops the per-step adaptation history nobody reads, and so that
        # a value that depends on the data can only leave the adaptation as an array.
        # Sequential chains call `init` once each with the same argument objects: they share one
        # compiled function. `MCMC.run` builds new objects, so a new run compiles again. The
        # stored arguments keep their ids alive.
        run_id = (id(model_args), id(model_kwargs), num_warmup, batched)
        if self._warmup[0] != run_id:
            self._static = {}
            self._warmup = (run_id, jax.jit(run), model_args, model_kwargs)
        state = self._warmup[1](key_warmup, z, key_chain)
        if jax.tree.structure(state.z) != jax.tree.structure(model_info.param_info.z):
            sites = sorted(model_info.param_info.z)
            msg = f"the sampler must keep one position per latent site {sites}, got {state.z}"
            raise ValueError(msg)
        return state

    def sample(
        self,
        state: KernelState,
        model_args: tuple[Any, ...],
        model_kwargs: dict[str, Any] | None,
    ) -> KernelState:
        """Advance every chain by one step, or skip while the warmup budget is spent.

        Parameters
        ----------
        state
            Current state.
        model_args
            Positional arguments of the model.
        model_kwargs
            Keyword arguments of the model.

        Returns
        -------
        KernelState
            The next state.
        """

        def step(state: KernelState) -> KernelState:
            rng_key, key_step = random.split(state.rng_key)
            algorithm = self._build(state.parameters, model_args, model_kwargs)
            new_state, info = algorithm.step(key_step, state.state)
            return state._replace(state=new_state, info=info, rng_key=rng_key)

        def skip(state: KernelState) -> KernelState:
            return state._replace(skip=state.skip - 1)

        # The condition stays outside `vmap`: inside, it would run both branches every time.
        step = step if is_prng_key(state.rng_key) else vmap(step)
        return lax.cond(jnp.any(state.skip > 0), skip, step, state)

    def postprocess_fn(
        self, model_args: tuple[Any, ...], model_kwargs: dict[str, Any] | None
    ) -> Callable[..., dict[str, Array]]:
        """Return the map from the unconstrained position to the sites of the model.

        Parameters
        ----------
        model_args
            Positional arguments of the model.
        model_kwargs
            Keyword arguments of the model.

        Returns
        -------
        Callable
            Maps one unconstrained position to the constrained latent sites and the
            deterministic sites.
        """
        constrain = self._postprocess_fn_gen(*model_args, **(model_kwargs or {}))
        # Keys for subsampled plates only: a missing latent site must stay an error.
        return seed(constrain, POSTPROCESS_SEED, hide_types=[SiteType.SAMPLE])

    def __getstate__(self) -> dict[str, Any]:
        """Leave the compiled adaptation out of pickles."""
        return {**self.__dict__, "_warmup": (None,)}


class NUTS(BlackJAXKernel):
    """BlackJAX NUTS with Stan-style window adaptation.

    Parameters
    ----------
    model
        NumPyro model.
    target_acceptance_rate
        NumPyro calls this `target_accept_prob`.
    is_mass_matrix_diagonal
        `False` adapts a full mass matrix. NumPyro calls the opposite `dense_mass`.
    max_num_doublings
        NumPyro calls this `max_tree_depth`.
    init_strategy
        NumPyro initialization strategy.

    Notes
    -----
    `MCMC` must run with `num_warmup > 0`. For fixed parameters use
    `BlackJAXKernel(model, blackjax.nuts, step_size=..., inverse_mass_matrix=...)`.

    Examples
    --------
    ```python
    mcmc = MCMC(NUTS(model), num_warmup=1_000, num_samples=1_000, num_chains=4)
    mcmc.run(random.key(0), x, y, extra_fields=("num_steps", "energy"))
    mcmc.print_summary()
    idata = arviz.from_numpyro(mcmc)
    ```
    """

    def __init__(
        self,
        model: Callable[..., Any],
        *,
        target_acceptance_rate: float = 0.8,
        is_mass_matrix_diagonal: bool = True,
        max_num_doublings: int = 10,
        init_strategy: Callable[..., Any] = init_to_uniform,
    ) -> None:
        adaptation = partial(
            blackjax.window_adaptation,
            blackjax.nuts,
            target_acceptance_rate=target_acceptance_rate,
            is_mass_matrix_diagonal=is_mass_matrix_diagonal,
            max_num_doublings=max_num_doublings,
        )
        super().__init__(model, blackjax.nuts, adaptation, init_strategy=init_strategy)
        # ArviZ reads this attribute of a NumPyro kernel to flag saturated trees.
        self._max_tree_depth = max_num_doublings


class MCLMC(BlackJAXKernel):
    """BlackJAX microcanonical Langevin Monte Carlo with its own adaptation.

    MCLMC has no accept/reject step, so its draws carry a small bias that `desired_energy_var`
    controls. It needs at least two latent dimensions.

    Parameters
    ----------
    model
        NumPyro model.
    desired_energy_var
        Energy variance per dimension that the adaptation aims for.
    init_strategy
        NumPyro initialization strategy.

    Notes
    -----
    - `MCMC` must run with `num_warmup > 0`.
    - **The adaptation is also the burn-in.** Standardize the data or start near the mode
      (`init_strategy=init_to_value(...)`). On unstandardized data the adaptation can collapse:
      every draw is then reported as divergent.
    - **Zero divergences do not mean that the chain converged.** With a short `num_warmup`, or
      with posterior scales that differ by orders of magnitude, the draws can be wrong while no
      step fails. Check `r_hat` and the effective sample size over several chains.
    """

    def __init__(
        self,
        model: Callable[..., Any],
        *,
        desired_energy_var: float = 5e-4,
        init_strategy: Callable[..., Any] = init_to_uniform,
    ) -> None:
        adaptation = partial(mclmc_adaptation, desired_energy_var=desired_energy_var)
        super().__init__(model, blackjax.mclmc, adaptation, init_strategy=init_strategy)


def _read(source: Any, name: str, field: str) -> Any:
    """Read a BlackJAX attribute for a NumPyro field.

    NumPyro's field collection turns an `AttributeError` into an unrelated `TypeError`, so a
    quantity that the sampler does not have raises `ValueError` with the name of the field.
    """
    try:
        return getattr(source, name)
    except AttributeError:
        msg = f"{field!r} is not available: {type(source).__name__} has no {name!r}"
        raise ValueError(msg) from None


def _is_array(value: Any) -> bool:
    return all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(value))
