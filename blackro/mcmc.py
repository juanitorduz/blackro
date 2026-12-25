"""The NumPyro kernel that runs any BlackJAX sampler, and one entry per BlackJAX sampler.

`blackro.<name>(model, ...)` stands for `blackjax.<name>(logdensity_fn, ...)` and returns a
`BlackJAXKernel` for `numpyro.infer.MCMC`. The rules of every entry:

- **BlackJAX's arguments keep BlackJAX's names,** and everything after the model is a keyword.
- **`adaptation` is `"default"`, `None` or a function.** `nuts`, `hmc`, `mclmc`,
  `adjusted_mclmc` and `adjusted_mclmc_dynamic` have a default tuner. Every other entry starts
  with `adaptation=None` and takes fixed parameters. A function `logdensity_fn ->
  AdaptationAlgorithm` is any adaptation, as for `BlackJAXKernel`.
- **With the default tuner, a keyword goes to every place that names it.** The options of the
  tuner go to the tuner, the parameters of the sampler to the sampler, and a keyword that both
  take, such as `integrator`, to both. A parameter that the tuner sets cannot be given.
- **A wrong call fails when the entry is built:** a keyword that BlackJAX does not have, a
  required parameter that is missing, a parameter that the tuner sets, an unknown `adaptation`.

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

import inspect
from collections.abc import Callable, Sequence
from functools import partial
from types import FunctionType
from typing import Any, Literal, NamedTuple

import blackjax
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from blackjax.base import AdaptationAlgorithm, SamplingAlgorithm
from blackjax.mcmc.laplace_marginal import laplace_marginal_factory
from jax import Array, lax, random, vmap
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import block_diag
from numpyro.handlers import seed, trace
from numpyro.infer import init_to_uniform
from numpyro.infer.inspect import get_dependencies
from numpyro.infer.mcmc import MCMCKernel
from numpyro.infer.util import initialize_model, potential_energy
from numpyro.util import is_prng_key

from blackro.adaptation import (
    adjusted_mclmc_adaptation,
    adjusted_mclmc_dynamic_adaptation,
    mclmc_adaptation,
)
from blackro.names import (
    DEFAULT,
    POSTPROCESS_SEED,
    SAME_MATRIX_TOLERANCE,
    Field,
    Info,
    Parameter,
    SiteType,
    State,
)
from blackro.util import check_keywords, keywords, minibatch_model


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
        """Whether the last step diverged.

        A sampler without the concept reports a state whose log density is not finite, as can
        happen to BlackJAX's slice samplers in single precision. A lost chain shows the flag
        in some of its later draws, not in all.
        """
        if hasattr(self.info, Info.NONANS):  # MCLMC reports the opposite: no failure
            return ~getattr(self.info, Info.NONANS)
        if hasattr(self.info, Info.IS_DIVERGENT):
            return getattr(self.info, Info.IS_DIVERGENT)
        logdensity = getattr(self.state, State.LOGDENSITY, jnp.zeros(jnp.shape(self.skip)))
        return ~jnp.isfinite(logdensity)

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
    - **A sampler must keep one position per latent site.** `blackjax.orbital_hmc` and the
      Laplace samplers do not, so they raise here. The Laplace samplers have entries that add
      the missing sites, for example `~~blackro.mcmc.laplace_hmc()`.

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

    ChEES, another cross-chain adaptation, takes more arguments than the others, so
    `~~blackro.adaptation.chees_adaptation()` wraps it:

    ```python
    chees = partial(blackro.chees_adaptation, num_chains=32, step_size=0.1, optim=optax.adam(0.02))
    kernel = BlackJAXKernel(model, blackjax.dhmc, chees, cross_chain=True)
    mcmc = MCMC(
        kernel, num_warmup=1_000, num_samples=500, num_chains=32, chain_method="vectorized"
    )
    mcmc.run(random.key(0), x, y, init_params=starts_near_the_posterior)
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
        # ArviZ reads this attribute of a NumPyro kernel to flag saturated trees; `nuts` sets it.
        self._max_tree_depth: int | None = None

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
            # Keys for subsampled plates only: a latent site that `z` lacks must stay an error.
            model = seed(self._stochastic_model, rng_key, hide_types=[SiteType.SAMPLE])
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
            if jax.tree.structure(state) == jax.tree.structure(z):
                # BlackJAX's state of `sgld` and of `sghmc` is the position itself.
                state = self._build(tuned, model_args, model_kwargs).init(state, key)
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
        if self._max_tree_depth is not None:
            # An adaptation of the caller can return the depth; `_static` holds it then.
            depth = self._static.get(Parameter.MAX_NUM_DOUBLINGS, self._max_tree_depth)
            self._max_tree_depth = depth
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


class _Tuner(NamedTuple):
    """The default adaptation of an entry, and what follows from it for the keywords.

    A keyword of the entry goes to every place that names it: to the tuner, to the sampler, or
    to both, as `integrator` does. Two groups are exceptions, and they are declared here.

    Attributes
    ----------
    adaptation
        Called as `adaptation(logdensity_fn, **keywords)`.
    passed_on
        Keywords of the sampler that the tuner hands to its own kernel and returns. They go to
        the tuner only: the sampler gets them back from it.
    tuned
        Parameters of the sampler that the tuner sets. A call that fixes one of them raises.
    """

    adaptation: Callable[..., AdaptationAlgorithm]
    passed_on: frozenset[str]
    tuned: frozenset[str]


_WINDOW_TUNED = frozenset({Parameter.STEP_SIZE, Parameter.INVERSE_MASS_MATRIX})
_NUTS = _Tuner(
    partial(blackjax.window_adaptation, blackjax.nuts),
    frozenset({Parameter.MAX_NUM_DOUBLINGS}),
    _WINDOW_TUNED,
)
_HMC = _Tuner(
    partial(blackjax.window_adaptation, blackjax.hmc),
    frozenset({Parameter.NUM_INTEGRATION_STEPS}),
    _WINDOW_TUNED,
)
_MCLMC = _Tuner(mclmc_adaptation, frozenset(), _WINDOW_TUNED | {Parameter.L})
_STEPS = _WINDOW_TUNED | {Parameter.INTEGRATION_STEPS_PARAMS}
# `num_integration_steps` is BlackJAX's deprecated way to give the steps to the sampler.
_ADJUSTED_MCLMC = _Tuner(
    adjusted_mclmc_adaptation, frozenset(), _STEPS | {Parameter.NUM_INTEGRATION_STEPS}
)
_ADJUSTED_MCLMC_DYNAMIC = _Tuner(
    adjusted_mclmc_dynamic_adaptation, frozenset(), _STEPS | {Parameter.INTEGRATION_STEPS_FN}
)


def nuts(
    model: Callable[..., Any],
    *,
    adaptation: Literal["default"] | Callable[..., AdaptationAlgorithm] | None = "default",
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.nuts`, the No-U-Turn sampler, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `"default"` for BlackJAX's Stan-style window adaptation, `None` for fixed parameters,
        or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation
        of your own.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Under BlackJAX's names. With the default adaptation: the options of
        `blackjax.window_adaptation` (`target_acceptance_rate`, `is_mass_matrix_diagonal`,
        `initial_step_size`, `initial_inverse_mass_matrix`, `imm_shrinkage_to_previous`,
        `adaptation_info_fn`), and `max_num_doublings`, `divergence_threshold` and
        `integrator` of `blackjax.nuts`. Otherwise the parameters of `blackjax.nuts`, of which
        `step_size` and `inverse_mass_matrix` are required with `adaptation=None`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, for example NumPyro's `target_accept_prob`; if
        the default adaptation sets it, as `step_size`; or if a required one is missing.
    ValueError
        If `adaptation` is something else, or `cross_chain=True` with the default adaptation.

    Notes
    -----
    - **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the step size.
    - **Where a keyword goes with the default adaptation.** `integrator` goes to the
      adaptation and to the sampler, so both use the same one. `max_num_doublings` goes to the
      adaptation, which returns it. `divergence_threshold` reaches the sampler only: the
      window adaptation has no place for it and tunes with BlackJAX's default.

    Examples
    --------
    ```python
    mcmc = MCMC(blackro.nuts(model), num_warmup=1_000, num_samples=1_000, num_chains=4)
    mcmc.run(random.key(0), x, y, extra_fields=("num_steps", "energy"))
    mcmc.print_summary()
    idata = arviz.from_numpyro(mcmc)
    ```

    Options of the adaptation and of the sampler in one call:

    ```python
    kernel = blackro.nuts(
        model, target_acceptance_rate=0.9, is_mass_matrix_diagonal=False, max_num_doublings=8
    )
    ```

    Fixed parameters:

    ```python
    kernel = blackro.nuts(model, adaptation=None, step_size=0.5, inverse_mass_matrix=jnp.ones(3))
    ```
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    kernel = _entry(nuts, _NUTS, *options)
    default = inspect.signature(blackjax.nuts.differentiable).parameters
    # ArviZ reads this attribute of a NumPyro kernel to flag saturated trees.
    kernel._max_tree_depth = parameters.get(
        Parameter.MAX_NUM_DOUBLINGS, default[Parameter.MAX_NUM_DOUBLINGS].default
    )
    return kernel


def hmc(
    model: Callable[..., Any],
    *,
    adaptation: Literal["default"] | Callable[..., AdaptationAlgorithm] | None = "default",
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.hmc`, Hamiltonian Monte Carlo with a fixed trajectory, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `"default"` for BlackJAX's Stan-style window adaptation, `None` for fixed parameters,
        or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation
        of your own.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Under BlackJAX's names. `num_integration_steps` is required. With the default
        adaptation: the options of `blackjax.window_adaptation` (see `~~blackro.mcmc.nuts()`),
        and `divergence_threshold`, `integrator` and `build_proposal` of `blackjax.hmc`.
        Otherwise the parameters of `blackjax.hmc`, of which `step_size` and
        `inverse_mass_matrix` are also required with `adaptation=None`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    - **With the default adaptation the chain can stand still, with no divergence and an
      acceptance rate near 1.** The adaptation sets the step size and the caller the number of
      steps. Where their product is near a full period of the posterior (2 pi in the tuned
      metric), the trajectory returns to its start. On the regression model of the tests,
      8 steps gave an effective sample size as low as 6, and 2, 3 and 6 steps none below 300.
      Check the effective sample size, change `num_integration_steps`, or use
      `~~blackro.mcmc.nuts()`.
    - **Where a keyword goes with the default adaptation.** `integrator` goes to the
      adaptation and to the sampler. `num_integration_steps` goes to the adaptation, which
      returns it. `divergence_threshold` and `build_proposal` reach the sampler only.
    - `energy` is the energy of the proposal, also when the step is rejected.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(hmc, _HMC, *options)


def mclmc(
    model: Callable[..., Any],
    *,
    adaptation: Literal["default"] | Callable[..., AdaptationAlgorithm] | None = "default",
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.mclmc`, microcanonical Langevin Monte Carlo, on a NumPyro model.

    MCLMC has no accept/reject step, so its draws carry a small bias that `desired_energy_var`
    controls. It needs at least two latent dimensions.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `"default"` for `~~blackro.adaptation.mclmc_adaptation()`, `None` for fixed parameters,
        or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation
        of your own.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Under BlackJAX's names. With the default adaptation: the options of
        `~~blackro.adaptation.mclmc_adaptation()`, such as `desired_energy_var`, and
        `integrator` and `desired_energy_var_max_ratio` of `blackjax.mclmc`. Otherwise the
        parameters of `blackjax.mclmc`, of which `L` and `step_size` are required with
        `adaptation=None`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    - **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the parameters.
    - **The adaptation is also the burn-in.** Standardize the data or start near the mode
      (`init_strategy=init_to_value(...)`). On unstandardized data the adaptation can collapse.
      A step size of exactly zero or NaN is reported as a divergence at every draw. A tiny
      positive step size is not: in double precision a chain stood still at a step size of
      1e-15 with no divergence.
    - **Zero divergences do not mean that the chain moved or converged.** With a short
      `num_warmup`, or with posterior scales that differ by orders of magnitude, the draws can
      be wrong while no step fails. Check `r_hat` and the effective sample size over several
      chains.
    - **Where a keyword goes with the default adaptation.** `integrator` goes to the
      adaptation and to the sampler. `desired_energy_var_max_ratio` reaches the sampler only,
      and BlackJAX measures it against its own energy variance of 5e-4, not against the
      `desired_energy_var` of the same call: with a ratio of 4 the sampler rejected 4% of the
      steps at a `desired_energy_var` of 5e-4 and 48% at 5e-2, and reported no divergence.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(mclmc, _MCLMC, *options)


def adjusted_mclmc(
    model: Callable[..., Any],
    *,
    adaptation: Literal["default"] | Callable[..., AdaptationAlgorithm] | None = "default",
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.adjusted_mclmc`, MCLMC with a Metropolis step, on a NumPyro model.

    The sampler takes a fixed number of integration steps per transition, and the accept/reject
    step removes the bias of `~~blackro.mcmc.mclmc()`.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `"default"` for `~~blackro.adaptation.adjusted_mclmc_adaptation()`, `None` for fixed
        parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation
        of your own.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Under BlackJAX's names. With the default adaptation: `target`, the acceptance rate to
        tune for, which is required (BlackJAX's own callers use 0.9); the other options of
        `~~blackro.adaptation.adjusted_mclmc_adaptation()`, such as
        `target_num_integration_steps`; and `integrator`, `divergence_threshold` and
        `L_proposal_factor` of `blackjax.adjusted_mclmc`. Otherwise the parameters of
        `blackjax.adjusted_mclmc`, of which `step_size` is required with `adaptation=None`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    - **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the parameters.
    - **Standardize the data.** On a regression whose covariate had mean 50, the adaptation
      spent 45,323 integration steps per transition where the target was 2, and a compiled
      loop cannot be interrupted.
    - **Zero divergences do not mean that the chain moved.** A failed adaptation is reported
      as a divergence at every draw only when its step size is zero or NaN. With 10 warmup
      steps some chains kept one value for the whole run with no divergence. Check `r_hat`
      and the effective sample size over several chains.
    - **Where a keyword goes with the default adaptation.** `integrator` and
      `L_proposal_factor` go to the adaptation and to the sampler, so both run the same
      kernel. `divergence_threshold` reaches the sampler only: BlackJAX's tuner does not read
      the flag. The adaptation sets the number of integration steps, so
      `integration_steps_params` and `num_integration_steps` cannot be given.
    - **`target_num_integration_steps` must be a whole number** for this sampler. For another
      value use `~~blackro.mcmc.adjusted_mclmc_dynamic()`.

    Examples
    --------
    ```python
    kernel = blackro.adjusted_mclmc(model, target=0.9, target_num_integration_steps=3)
    mcmc = MCMC(kernel, num_warmup=1_000, num_samples=1_000)
    mcmc.run(random.key(0), x, y)
    ```
    """
    steps = {Parameter.INTEGRATION_STEPS_PARAMS, Parameter.NUM_INTEGRATION_STEPS}
    if adaptation is None and not steps & parameters.keys():
        # BlackJAX takes either name, so its signature marks neither as required.
        check_keywords(adjusted_mclmc.__name__, (), (), [Parameter.INTEGRATION_STEPS_PARAMS])
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(adjusted_mclmc, _ADJUSTED_MCLMC, *options)


def adjusted_mclmc_dynamic(
    model: Callable[..., Any],
    *,
    adaptation: Literal["default"] | Callable[..., AdaptationAlgorithm] | None = "default",
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.adjusted_mclmc_dynamic` on a NumPyro model.

    The sampler is MCLMC with a Metropolis step and a number of integration steps that is drawn
    at every transition.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `"default"` for `~~blackro.adaptation.adjusted_mclmc_dynamic_adaptation()`, `None` for
        fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"` and an adaptation
        of your own.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Under BlackJAX's names. With the default adaptation: `target`, the acceptance rate to
        tune for, which is required (BlackJAX's own callers use 0.9); the other options of
        `~~blackro.adaptation.adjusted_mclmc_dynamic_adaptation()`; and `integrator`,
        `divergence_threshold`, `L_proposal_factor` and `next_random_arg_fn` of
        `blackjax.adjusted_mclmc_dynamic`. Otherwise the parameters of
        `blackjax.adjusted_mclmc_dynamic`, of which `step_size` is required with
        `adaptation=None`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    - **`MCMC` must run with `num_warmup > 0`** when an adaptation sets the parameters.
    - **Standardize the data, and check that the chain moved,** as for
      `~~blackro.mcmc.adjusted_mclmc()`.
    - **Where a keyword goes with the default adaptation.** `integrator` and
      `L_proposal_factor` go to the adaptation and to the sampler. The adaptation sets how the
      number of integration steps is drawn, so `integration_steps_fn` and
      `integration_steps_params` cannot be given. `divergence_threshold` and
      `next_random_arg_fn` reach the sampler only.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(adjusted_mclmc_dynamic, _ADJUSTED_MCLMC_DYNAMIC, *options)


def mhmc(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.mhmc`, multinomial HMC, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.mhmc` under BlackJAX's names: `step_size`, `inverse_mass_matrix`
        and `num_integration_steps` (required), `divergence_threshold`, `integrator` and
        `build_proposal`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(mhmc, None, *options)


def dhmc(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.dhmc`, dynamic HMC, with random trajectory lengths, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.dhmc` under BlackJAX's names: `step_size` and `inverse_mass_matrix`
        (required), `divergence_threshold`, `integrator`, `next_random_arg_fn`,
        `integration_steps_fn`, `integration_steps_params` and `build_proposal`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    `~~blackro.adaptation.chees_adaptation()` tunes this sampler over many chains: pass it
    as `adaptation` with `cross_chain=True`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(dhmc, None, *options)


def dmhmc(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.dmhmc`, dynamic multinomial HMC, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.dmhmc` under BlackJAX's names: `step_size` and
        `inverse_mass_matrix` (required), `divergence_threshold`, `integrator`,
        `next_random_arg_fn`, `integration_steps_fn`, `integration_steps_params` and
        `build_proposal`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(dmhmc, None, *options)


def rmhmc(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.rmhmc`, Riemannian manifold HMC, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.rmhmc` under BlackJAX's names: `step_size`, `mass_matrix` and
        `num_integration_steps` (required), `divergence_threshold` and `integrator`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(rmhmc, None, *options)


def ghmc(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.ghmc`, generalized HMC, with persistent momentum, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.ghmc` under BlackJAX's names: `step_size`,
        `momentum_inverse_scale`, `alpha` and `delta` (required), `divergence_threshold` and
        `noise_fn`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    `blackjax.meads_adaptation` tunes this sampler over many chains: pass it as `adaptation`
    with `cross_chain=True`, as the examples of `~~blackro.mcmc.BlackJAXKernel` show.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(ghmc, None, *options)


def mala(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.mala`, the Metropolis-adjusted Langevin algorithm, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.mala` under BlackJAX's names: `step_size` (required).

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(mala, None, *options)


def barker(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.barker`, the Barker proposal, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.barker` under BlackJAX's names: `step_size` (required) and
        `inverse_mass_matrix`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(barker, None, *options)


def rmh(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.rmh`, random walk Metropolis-Hastings, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.rmh` under BlackJAX's names: `proposal_generator` (required) and
        `proposal_logdensity_fn`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(rmh, None, *options)


def irmh(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.irmh`, independent Metropolis-Hastings, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.irmh` under BlackJAX's names: `proposal_distribution` (required)
        and `proposal_logdensity_fn`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(irmh, None, *options)


def additive_step_random_walk(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.additive_step_random_walk` on a NumPyro model.

    The sampler is random walk Metropolis with an additive step.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.additive_step_random_walk` under BlackJAX's names: `random_step`
        (required), for example `blackjax.mcmc.random_walk.normal(sigma)`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(additive_step_random_walk, None, *options)


def slice_sampling(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.slice_sampling`, hit-and-run slice sampling, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.slice_sampling` under BlackJAX's names: `proposal_generator`,
        `width`, `interval`, `max_expansions` and `max_shrinkage`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    - The sampler needs no gradient. On a model that JAX cannot differentiate in reverse mode,
      pass `validate_grad=False`.
    - **A chain can be lost in single precision.** In one run of 20,000 draws the log density
      of the state became minus infinity at draw 18,862 and the chain never came back; the
      same key in double precision was fine. A draw whose state has no finite log density is
      reported as `diverging`: 15 of the 1,138 draws after the loss were.
    - **A negative `width` did not return in 90 seconds:** BlackJAX does not check it, and a
      compiled loop cannot be interrupted.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(slice_sampling, None, *options)


def coordinate_slice(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.coordinate_slice` on a NumPyro model.

    The sampler is slice sampling of one coordinate at a time.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.coordinate_slice` under BlackJAX's names: `max_expansions`,
        `initial_widths`, `interval`, `coordinate_order`, `axis_proposal` and `max_shrinkage`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    A chain can be lost in single precision, as for `~~blackro.mcmc.slice_sampling()`. A draw
    whose state has no finite log density is reported as `diverging`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(coordinate_slice, None, *options)


def gist_step_size(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.gist_step_size`, GIST with a self-tuned step size, on a NumPyro model.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.gist_step_size` under BlackJAX's names: `inverse_mass_matrix` and
        `initial_step_size` (required), `num_integration_steps`, `criterion`, `max_search_steps`,
        `divergence_threshold` and `integrator`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(gist_step_size, None, *options)


def gist_trajectory_length(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.gist_trajectory_length` on a NumPyro model.

    The sampler is GIST with a self-tuned trajectory length.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.gist_trajectory_length` under BlackJAX's names:
        `inverse_mass_matrix` and `step_size` (required), `path_fraction`, `max_num_steps`,
        `divergence_threshold` and `integrator`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(gist_trajectory_length, None, *options)


def laplace_hmc(
    model: Callable[..., Any],
    *,
    latent: str | Sequence[str],
    theta_init: dict[str, Array] | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_hmc` on a NumPyro model.

    HMC runs on some latent sites, and a Laplace approximation
    marginalizes the others.

    Parameters
    ----------
    model
        NumPyro model.
    latent
        Names of the latent sites that the Laplace approximation marginalizes. The sampler
        runs on the other latent sites.
    theta_init
        Start of the inner optimizer, one unconstrained value per site in `latent`. Zeros
        when `None`.
    optimizer_kwargs
        Options of the inner L-BFGS optimizer, for example `{"maxiter": 50}`. BlackJAX takes
        them as loose keywords.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.laplace_hmc` under BlackJAX's names: `step_size`,
        `inverse_mass_matrix` and `num_integration_steps` (required), `divergence_threshold`,
        `integrator` and `build_proposal`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    - **The chain holds the other sites only.** `inverse_mass_matrix` has one entry per
      unconstrained value of the sites that are not in `latent`.
    - **The draws of the sites in `latent` come from a Gaussian approximation,** one draw per
      step from BlackJAX's `sample_theta`. Each site matches the posterior where its
      conditional is close to Gaussian. A quantity computed from many of them can still be
      off: on a model with 30 Poisson counts their mean was 0.5 posterior standard deviations
      off. With a Gaussian likelihood the approximation is exact.
    - **Do not use `Predictive` to get the sites in `latent`.** It would draw them from the
      prior. They are in `mcmc.get_samples()`.
    - **`info.lbfgs_converged` reads 0 on ordinary models.** BlackJAX sets it when the gradient
      norm is at most `gtol`, 1e-8 by default, which the inner optimizer rarely reaches.
      `info.lbfgs_hit_maxiter` shows whether it ran out of iterations.
    - **A misspelled key inside `optimizer_kwargs` gives no error:** BlackJAX takes any key
      there.
    - `potential_energy` is not available: the state has no log density of all sites.

    Examples
    --------
    ```python
    kernel = blackro.laplace_hmc(
        model,
        latent=["t"],
        step_size=0.25,
        inverse_mass_matrix=jnp.ones(2) * 0.05,
        num_integration_steps=8,
    )
    mcmc = MCMC(kernel, num_warmup=500, num_samples=2_000)
    mcmc.run(random.key(0), y)
    ```
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _laplace_entry(laplace_hmc, latent, theta_init, optimizer_kwargs, *options)


def laplace_mhmc(
    model: Callable[..., Any],
    *,
    latent: str | Sequence[str],
    theta_init: dict[str, Array] | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_mhmc` on a NumPyro model.

    Multinomial HMC runs on some latent sites, and a Laplace approximation
    marginalizes the others.

    Parameters
    ----------
    model
        NumPyro model.
    latent
        Names of the latent sites that the Laplace approximation marginalizes. The sampler
        runs on the other latent sites.
    theta_init
        Start of the inner optimizer, one unconstrained value per site in `latent`. Zeros
        when `None`.
    optimizer_kwargs
        Options of the inner L-BFGS optimizer, for example `{"maxiter": 50}`. BlackJAX takes
        them as loose keywords.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.laplace_mhmc` under BlackJAX's names: `step_size`,
        `inverse_mass_matrix` and `num_integration_steps` (required), `divergence_threshold`,
        `integrator` and `build_proposal`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    The limits are those of `~~blackro.mcmc.laplace_hmc()`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _laplace_entry(laplace_mhmc, latent, theta_init, optimizer_kwargs, *options)


def laplace_dhmc(
    model: Callable[..., Any],
    *,
    latent: str | Sequence[str],
    theta_init: dict[str, Array] | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_dhmc` on a NumPyro model.

    Dynamic HMC runs on some latent sites, and a Laplace approximation
    marginalizes the others.

    Parameters
    ----------
    model
        NumPyro model.
    latent
        Names of the latent sites that the Laplace approximation marginalizes. The sampler
        runs on the other latent sites.
    theta_init
        Start of the inner optimizer, one unconstrained value per site in `latent`. Zeros
        when `None`.
    optimizer_kwargs
        Options of the inner L-BFGS optimizer, for example `{"maxiter": 50}`. BlackJAX takes
        them as loose keywords.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.laplace_dhmc` under BlackJAX's names: `step_size` and
        `inverse_mass_matrix` (required), `divergence_threshold`, `integrator`,
        `next_random_arg_fn`, `integration_steps_fn`, `integration_steps_params` and
        `build_proposal`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    The limits are those of `~~blackro.mcmc.laplace_hmc()`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _laplace_entry(laplace_dhmc, latent, theta_init, optimizer_kwargs, *options)


def laplace_dmhmc(
    model: Callable[..., Any],
    *,
    latent: str | Sequence[str],
    theta_init: dict[str, Array] | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_dmhmc` on a NumPyro model.

    Dynamic multinomial HMC runs on some latent sites, and a Laplace approximation
    marginalizes the others.

    Parameters
    ----------
    model
        NumPyro model.
    latent
        Names of the latent sites that the Laplace approximation marginalizes. The sampler
        runs on the other latent sites.
    theta_init
        Start of the inner optimizer, one unconstrained value per site in `latent`. Zeros
        when `None`.
    optimizer_kwargs
        Options of the inner L-BFGS optimizer, for example `{"maxiter": 50}`. BlackJAX takes
        them as loose keywords.
    adaptation
        `None` for fixed parameters, or a function `logdensity_fn -> AdaptationAlgorithm`.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.laplace_dmhmc` under BlackJAX's names: `step_size` and
        `inverse_mass_matrix` (required), `divergence_threshold`, `integrator`,
        `next_random_arg_fn`, `integration_steps_fn`, `integration_steps_params` and
        `build_proposal`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Notes
    -----
    The limits are those of `~~blackro.mcmc.laplace_hmc()`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _laplace_entry(laplace_dmhmc, latent, theta_init, optimizer_kwargs, *options)


def elliptical_slice(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.elliptical_slice` on a NumPyro model. Needs double precision.

    Elliptical slice sampling moves on ellipses of a reference Gaussian and has no parameter to
    tune. BlackJAX takes the Gaussian and the factor of the density that is not Gaussian. The
    entry builds that factor: the log density of the model minus the log density of the
    Gaussian. So any Gaussian gives the posterior, and a Gaussian near the posterior mixes
    fastest.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None`, or a function `logdensity_fn -> AdaptationAlgorithm` that returns `mean` and
        `cov`. BlackJAX has no tuner for this sampler.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients. The sampler needs none.
    **parameters
        `mean` and `cov` of the reference Gaussian, as in BlackJAX: a vector and a matrix over
        the unconstrained position, flattened with `jax.flatten_util.ravel_pytree` (sites in
        alphabetical order). Give both or neither. Without them, and without an adaptation
        that returns them, the Gaussian is the prior, which is read from the model in the
        first run.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not `mean` or `cov`, or only one of the two is given.

    Notes
    -----
    - **The run raises `ValueError` in single precision.** BlackJAX's slice loop compares the
      log density with a sum that rounds back to it when the log density is large, and then
      never ends. A compiled loop cannot be interrupted. With the prior as the Gaussian the
      log density that counts is the log likelihood, which grows with the data. On a linear
      model with three covariates and four group intercepts, started at the prior mean, the
      loop stopped returning in 1 of 16 chains on 2,000 rows and in 6 of 8 on 20,000, and in
      none in double precision; on a regression with three sites every chain returned. Call
      `jax.config.update("jax_enable_x64", True)` first.
    - **An adaptation must return the Gaussian that it built its state with.** BlackJAX keeps
      the log density of the state, and with another Gaussian the slice loop did not return
      in 150 seconds.
    - **Reading the prior needs fixed normal priors.** Every latent site must have a `Normal`
      or `MultivariateNormal` prior whose parameters do not depend on another latent site.
      Any other model raises in the first run and needs `mean` and `cov`.
    - **A narrow Gaussian needs a start inside it.** Pass `init_params`.
    - `potential_energy` is minus the factor that is not Gaussian, not the joint density.
    """
    name = elliptical_slice.__name__
    declared = keywords(blackjax.elliptical_slice.differentiable)
    check_keywords(name, parameters, declared, declared if parameters else ())
    _fixed_or_function(name, adaptation)
    options: dict[str, Any] = dict(cross_chain=cross_chain, init_strategy=init_strategy)
    return _GaussianKernel(
        model,
        _elliptical_slice,
        adaptation,
        validate_grad=validate_grad,
        **options,
        **parameters,
    )


def mgrad_gaussian(
    model: Callable[..., Any],
    *,
    adaptation: Callable[..., AdaptationAlgorithm] | None = None,
    init_strategy: Callable[..., Any] = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.mgrad_gaussian` on a NumPyro model.

    The marginal sampler for latent Gaussian models proposes with the gradient of the factor
    of the density that is not Gaussian. The entry builds that factor as
    `~~blackro.mcmc.elliptical_slice()` does.

    Parameters
    ----------
    model
        NumPyro model.
    adaptation
        `None`, or a function `logdensity_fn -> AdaptationAlgorithm`. BlackJAX has no tuner
        for this sampler.
    init_strategy
        NumPyro initialization strategy.
    cross_chain
        Hand all chains to one adaptation. Needs `chain_method="vectorized"`.
    validate_grad
        Whether the starting point must have finite gradients.
    **parameters
        Parameters of `blackjax.mgrad_gaussian` under BlackJAX's names: `step_size`, and the
        reference Gaussian as `covariance` or `cov_svd`. `mean` is zero when left out, and
        BlackJAX needs `covariance` next to it. They are over the unconstrained position,
        flattened with `jax.flatten_util.ravel_pytree` (sites in alphabetical order). Without
        a covariance the Gaussian is the prior, which is read from the model in the first run.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or `mean` comes without `covariance`.
    ValueError
        If `covariance` and `cov_svd` are both given and their difference is more than a
        thousandth of the norm of `covariance`.

    Notes
    -----
    - **`covariance` and `cov_svd` must be the same matrix.** BlackJAX samples with `cov_svd`
      and the entry subtracts the Gaussian of `covariance`, so two matrices give a wrong
      posterior. The check when the entry is built compares norms: it does not see a
      difference in a direction of small variance, and it does not see what an adaptation
      returns.
    - **The step size is found by hand.** BlackJAX's default of 1 fits a density on the scale
      of its Gaussian. On the regression model of the tests the sampler matched at 0.003 to
      0.005 and accepted less than 1% of the proposals a decade above. Aim for an acceptance
      rate near one half.
    - **The chain needs a start near the mode.** Pass `init_params`.
    - **The covariance is dense:** BlackJAX decomposes it, at a cost cubic in the dimension.
    - **Reading the prior needs fixed normal priors,** as for
      `~~blackro.mcmc.elliptical_slice()`.
    - `potential_energy` is minus the factor that is not Gaussian, not the joint density.
    """
    name = mgrad_gaussian.__name__
    check_keywords(name, parameters, keywords(blackjax.mgrad_gaussian.differentiable))
    if Parameter.MEAN in parameters and Parameter.COVARIANCE not in parameters:
        # BlackJAX shifts the density by the mean with `covariance`, also next to `cov_svd`.
        msg = f"{name}() needs covariance next to mean"
        raise TypeError(msg)
    covariance, svd = parameters.get(Parameter.COVARIANCE), parameters.get(Parameter.COV_SVD)
    if covariance is not None and svd is not None:
        # BlackJAX samples with `cov_svd`, and the entry subtracts the Gaussian of `covariance`.
        u, gamma, u_t = svd
        covariance = jnp.asarray(covariance)
        difference = jnp.linalg.norm((u * gamma) @ u_t - covariance)
        if difference > SAME_MATRIX_TOLERANCE * jnp.linalg.norm(covariance):
            msg = f"{name}() needs covariance and cov_svd of the same matrix"
            raise ValueError(msg)
    _fixed_or_function(name, adaptation)
    options: dict[str, Any] = dict(cross_chain=cross_chain, init_strategy=init_strategy)
    return _GaussianKernel(
        model,
        _mgrad_gaussian,
        adaptation,
        validate_grad=validate_grad,
        **options,
        **parameters,
    )


class _GaussianKernel(BlackJAXKernel):
    """Kernel of the two samplers that take a reference Gaussian.

    Without a Gaussian from the caller, the first `init` reads the prior from the model. Later
    runs keep it, as they keep the density: any fixed Gaussian gives the posterior.
    """

    def init(
        self,
        rng_key: Array,
        num_warmup: int,
        init_params: dict[str, Array] | None,
        model_args: tuple[Any, ...],
        model_kwargs: dict[str, Any] | None,
    ) -> KernelState:
        names = (Parameter.MEAN, Parameter.COV, Parameter.COVARIANCE, Parameter.COV_SVD)
        given = any(self._parameters.get(name) is not None for name in names)
        if self._potential_fn_gen is None and not given:
            try:
                prior = _gaussian_prior(self.model, model_args, model_kwargs or {})
            except (ValueError, NotImplementedError):
                # An adaptation can still return the Gaussian for a model without one.
                if self._adaptation is None:
                    raise
            else:
                self._algorithm = partial(self._algorithm, prior=prior)
        return super().init(rng_key, num_warmup, init_params, model_args, model_kwargs)


class _LaplaceState(NamedTuple):
    """State of a Laplace entry.

    Attributes
    ----------
    position
        Every latent site: the sampled sites from BlackJAX's chain, and one draw of the
        marginalized sites from the Laplace approximation of this step.
    chain
        BlackJAX's state, whose position holds the sampled sites only.
    """

    position: dict[str, Array]
    chain: Any


def _entry(
    entry: FunctionType,
    tuner: _Tuner | None,
    model: Callable[..., Any],
    adaptation: Any,
    init_strategy: Callable[..., Any],
    cross_chain: bool,
    validate_grad: bool,
    parameters: dict[str, Any],
) -> BlackJAXKernel:
    """Check the call of an entry and build its kernel.

    The BlackJAX sampler is the one with the name of the entry.
    """
    name = entry.__name__
    algorithm = getattr(blackjax, name)
    sampler = keywords(algorithm.differentiable)
    options: dict[str, Any] = dict(init_strategy=init_strategy, validate_grad=validate_grad)
    if tuner is None or adaptation != DEFAULT:
        _fixed_or_function(name, adaptation, default=tuner is not None)
        required = [k for k, needed in sampler.items() if needed and adaptation is None]
        check_keywords(name, parameters, sampler, required)
        return BlackJAXKernel(
            model,
            algorithm,
            adaptation,
            cross_chain=cross_chain,
            **options,
            **parameters,
        )
    if cross_chain:
        msg = (
            f'{name}(): adaptation="default" tunes every chain on its own, '
            "so cross_chain=True needs an adaptation of your own"
        )
        raise ValueError(msg)
    fixed = sorted(tuner.tuned & parameters.keys())
    if fixed:
        msg = f"{name}(): the default adaptation sets {fixed}; pass adaptation=None to fix them"
        raise TypeError(msg)
    options_of_tuner = keywords(tuner.adaptation)
    to_tuner = options_of_tuner.keys() | tuner.passed_on
    required = {k for k, needed in (sampler | options_of_tuner).items() if needed} - tuner.tuned
    check_keywords(name, parameters, (sampler.keys() | to_tuner) - tuner.tuned, required)
    tuning = {k: v for k, v in parameters.items() if k in to_tuner}
    sampling = {k: v for k, v in parameters.items() if k in sampler and k not in tuner.passed_on}
    tune = partial(tuner.adaptation, **tuning)
    # The tuner checks its options when it is built: a wrong value fails here, not in the run.
    tune(lambda position: jnp.zeros(()))
    return BlackJAXKernel(model, algorithm, tune, **options, **sampling)


def _fixed_or_function(name: str, adaptation: Any, default: bool = False) -> None:
    """Raise `ValueError` unless `adaptation` is `None` or a function."""
    if adaptation is None or callable(adaptation):
        return
    if default:
        msg = f'{name}(): adaptation must be "default", None or a function, got {adaptation!r}'
    else:
        msg = f"{name}() has no default adaptation: pass None or a function, got {adaptation!r}"
    raise ValueError(msg)


def _laplace_entry(
    entry: FunctionType,
    latent: str | Sequence[str],
    theta_init: dict[str, Array] | None,
    optimizer_kwargs: dict[str, Any] | None,
    model: Callable[..., Any],
    adaptation: Callable[..., AdaptationAlgorithm] | None,
    init_strategy: Callable[..., Any],
    cross_chain: bool,
    validate_grad: bool,
    parameters: dict[str, Any],
) -> BlackJAXKernel:
    """Check the call of a Laplace entry and build its kernel."""
    name = entry.__name__
    constructor = getattr(blackjax, name)
    # BlackJAX's constructor takes the joint density and `theta_init` first.
    declared = keywords(constructor.differentiable, skip=2)
    required = [k for k, needed in declared.items() if needed and adaptation is None]
    check_keywords(name, parameters, declared, required)
    _fixed_or_function(name, adaptation)
    latent = (latent,) if isinstance(latent, str) else tuple(latent)
    if not latent:
        msg = f"{name}() needs the names of the sites to marginalize in latent"
        raise ValueError(msg)
    # A start for another site would replace the sampled value of that site in every draw.
    if theta_init is not None and (
        not isinstance(theta_init, dict) or set(theta_init) != set(latent)
    ):
        given = sorted(theta_init) if isinstance(theta_init, dict) else type(theta_init).__name__
        msg = (
            f"{name}() takes theta_init as a dictionary with one start per site in "
            f"latent={list(latent)}, got {given}"
        )
        raise ValueError(msg)
    algorithm = partial(_laplace, constructor, latent, theta_init, optimizer_kwargs or {})
    options: dict[str, Any] = dict(cross_chain=cross_chain, init_strategy=init_strategy)
    return BlackJAXKernel(
        model,
        algorithm,
        adaptation,
        validate_grad=validate_grad,
        **options,
        **parameters,
    )


def _laplace(
    constructor: Callable[..., SamplingAlgorithm],
    latent: tuple[str, ...],
    theta_init: dict[str, Array] | None,
    optimizer_kwargs: dict[str, Any],
    logdensity_fn: Callable[..., Array],
    **parameters: Any,
) -> SamplingAlgorithm:
    """Build a Laplace sampler whose state has one position per latent site.

    BlackJAX's chain holds the sites that are not in `latent`. Every step adds one draw of the
    sites in `latent` from BlackJAX's `sample_theta`.
    """

    def log_joint_fn(theta: dict[str, Array], phi: dict[str, Array]) -> Array:
        return logdensity_fn({**theta, **phi})

    def build(
        position: dict[str, Array],
    ) -> tuple[SamplingAlgorithm, Callable[..., Any]]:
        if set(latent) - set(position) or len(latent) == len(position):
            sites = sorted(position)
            msg = f"latent={list(latent)} must name some, not all, of the latent sites {sites}"
            raise ValueError(msg)
        start = theta_init
        if start is None:
            start = {name: jnp.zeros_like(position[name]) for name in latent}
        # `sample_theta` uses the joint density and the shape of the start only.
        sample_theta = laplace_marginal_factory(log_joint_fn, start).sample_theta
        return constructor(log_joint_fn, start, **parameters, **optimizer_kwargs), sample_theta

    def init(position: dict[str, Array], rng_key: Array) -> _LaplaceState:
        sampler, _ = build(position)
        phi = {name: value for name, value in position.items() if name not in latent}
        # The dynamic samplers need the key, and the static ones ignore it.
        chain: Any = sampler.init(phi, rng_key)
        return _LaplaceState({**chain.position, **chain.theta_star}, chain)

    def step(rng_key: Array, state: _LaplaceState) -> tuple[_LaplaceState, Any]:
        key_step, key_theta = random.split(rng_key)
        sampler, sample_theta = build(state.position)
        stepped: tuple[Any, Any] = sampler.step(key_step, state.chain)
        chain, info = stepped
        theta = sample_theta(key_theta, chain.position, chain.theta_star)
        return _LaplaceState({**chain.position, **theta}, chain), info

    return SamplingAlgorithm(init, step)  # ty: ignore[invalid-argument-type]


def _gaussian_prior(
    model: Callable[..., Any], model_args: tuple[Any, ...], model_kwargs: dict[str, Any]
) -> tuple[Array, Array]:
    """Read the mean and the covariance of a Gaussian prior from a model.

    Every latent site must have a `Normal` or `MultivariateNormal` prior whose parameters do
    not depend on another latent site. The prior is then one Gaussian, and its support is the
    real line, so the unconstrained position has the same Gaussian. The order is that of
    `ravel_pytree` on the position.
    """
    model_trace = trace(seed(model, POSTPROCESS_SEED)).get_trace(*model_args, **model_kwargs)
    parents: Any = get_dependencies(model, model_args, model_kwargs)["prior_dependencies"]
    means, blocks = {}, {}
    for name, site in model_trace.items():
        if site["type"] != SiteType.SAMPLE or site["is_observed"]:
            continue
        base = site["fn"]
        while isinstance(base, (dist.Independent, dist.ExpandedDistribution)):
            base = base.base_dist
        shape = jnp.shape(site["value"])
        others = sorted(set(parents[name]) - {name})
        if others:
            problem = f"a prior that depends on the latent sites {others}"
        elif site["scale"] is not None:
            problem = "a rescaled log density"
        elif isinstance(base, dist.Normal):
            problem = None
            blocks[name] = jnp.diag(jnp.broadcast_to(site["fn"].variance, shape).ravel())
        elif isinstance(base, dist.MultivariateNormal):
            problem = None
            covariances = jnp.broadcast_to(base.covariance_matrix, (*shape, shape[-1]))
            blocks[name] = block_diag(*covariances.reshape(-1, shape[-1], shape[-1]))
        else:
            problem = f"a {type(base).__name__} prior"
        if problem:
            msg = (
                f"site {name!r} has {problem}, so the prior is not a fixed Gaussian: "
                "pass the mean and the covariance of a reference Gaussian"
            )
            raise ValueError(msg)
        means[name] = jnp.broadcast_to(site["fn"].mean, shape)
    return ravel_pytree(means)[0], block_diag(*(blocks[name] for name in sorted(blocks)))


def _remainder(
    logdensity_fn: Callable[..., Array], mean: Array, covariance: Array
) -> Callable[..., Array]:
    """Return the log density minus the log density of the Gaussian: what BlackJAX asks for."""
    reference = dist.MultivariateNormal(mean, covariance_matrix=covariance)
    return lambda z: logdensity_fn(z) - reference.log_prob(ravel_pytree(z)[0])


def _elliptical_slice(
    logdensity_fn: Callable[..., Array],
    *,
    prior: tuple[Array, Array] | None = None,
    mean: Any = None,
    cov: Any = None,
) -> SamplingAlgorithm:
    """Build `blackjax.elliptical_slice` on the full log density; it raises in single precision."""
    # The Gaussian of the caller or of the adaptation comes before the prior.
    if mean is None and cov is None and prior is not None:
        mean, cov = prior
    if mean is None or cov is None:
        msg = "elliptical_slice needs mean and cov: from the call, or from the adaptation"
        raise ValueError(msg)
    algorithm = blackjax.elliptical_slice(_remainder(logdensity_fn, mean, cov), mean=mean, cov=cov)

    def double(state: Any) -> Any:
        if jnp.finfo(state.logdensity.dtype).bits < jnp.finfo(jnp.float64).bits:
            msg = (
                "elliptical_slice needs double precision: in single precision the slice loop of "
                'BlackJAX can run without end. Call jax.config.update("jax_enable_x64", True) '
                "before any JAX computation."
            )
            raise ValueError(msg)
        return state

    def init(position: dict[str, Array], rng_key: Array | None = None) -> Any:
        return double(algorithm.init(position))

    def step(rng_key: Array, state: Any) -> tuple[Any, Any]:
        return algorithm.step(rng_key, double(state))

    return SamplingAlgorithm(init, step)  # ty: ignore[invalid-argument-type]


def _mgrad_gaussian(
    logdensity_fn: Callable[..., Array],
    *,
    prior: tuple[Array, Array] | None = None,
    **parameters: Any,
) -> SamplingAlgorithm:
    """Build `blackjax.mgrad_gaussian` on the full log density."""
    covariance: Any = parameters.get(Parameter.COVARIANCE)
    svd: Any = parameters.get(Parameter.COV_SVD)
    # The Gaussian of the caller or of the adaptation comes before the prior.
    if covariance is None and svd is None and prior is not None:
        covariance = prior[1]
        parameters = {**parameters, Parameter.MEAN: prior[0], Parameter.COVARIANCE: covariance}
    if covariance is None and svd is None:
        msg = "mgrad_gaussian needs covariance or cov_svd: from the call, or from the adaptation"
        raise ValueError(msg)
    if covariance is None:
        u, gamma, u_t = svd
        covariance = (u * gamma) @ u_t
    mean = parameters.get(Parameter.MEAN)
    # BlackJAX reads a missing mean as zero.
    mean = jnp.zeros(covariance.shape[-1]) if mean is None else mean
    return blackjax.mgrad_gaussian(_remainder(logdensity_fn, mean, covariance), **parameters)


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
