#   Copyright 2026 - 2027 Juan Camilo Orduz (juanitorduz)
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""A NumPyro kernel for any BlackJAX sampler, and one entry per BlackJAX MCMC sampler.

`blackro.<name>(model, ...)` returns a `~~blackro.mcmc.BlackJAXKernel` that runs `blackjax.<name>`
in `numpyro.infer.MCMC`.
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
from blackjax.base import SamplingAlgorithm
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
from blackro.typing import (
    Adaptation,
    Algorithm,
    InitStrategy,
    LogDensityFn,
    Model,
    Position,
    PyTree,
    Sites,
)
from blackro.util import check_keywords, keywords, minibatch_model


class KernelState(NamedTuple):
    """State that `numpyro.infer.MCMC` carries from step to step.

    The fields hold BlackJAX's objects, for example
    `extra_fields=("info.acceptance_rate", "parameters.step_size")`. The properties give the
    same values under NumPyro's names, which ArviZ's converter reads, for example
    `extra_fields=("num_steps", "energy")`.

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

    state: PyTree
    info: PyTree
    parameters: dict[str, Any]
    skip: Array
    rng_key: Array

    @property
    def z(self) -> Position:
        """Unconstrained position.

        Returns
        -------
        Position
            One unconstrained value per latent site.
        """
        return self.state.position

    @property
    def diverging(self) -> Array:
        """Whether the last step diverged.

        For a sampler without divergences, such as a slice sampler, the flag marks a state
        whose log density is not finite.

        Returns
        -------
        Array
            Boolean scalar.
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

        For `blackjax.elliptical_slice` and `blackjax.mgrad_gaussian` this is not the full
        density, because their state leaves out the reference Gaussian.

        Returns
        -------
        Array
            Scalar.

        Raises
        ------
        ValueError
            If the state of the sampler has no log density.
        """
        return -_read(self.state, State.LOGDENSITY, Field.POTENTIAL_ENERGY)

    @property
    def energy(self) -> Array:
        """Hamiltonian energy that BlackJAX reports for the last transition (HMC family).

        For `blackjax.hmc` this is the energy of the proposal, also when the step is rejected.
        `numpyro.infer.HMC` reports the energy of the state that the chain keeps.

        Returns
        -------
        Array
            Scalar.

        Raises
        ------
        ValueError
            If the sampler reports no energy, for example a slice sampler.
        """
        return _read(self.info, Info.ENERGY, Field.ENERGY)

    @property
    def num_steps(self) -> Array:
        """Integration steps of the last transition; ArviZ derives `tree_depth` from it.

        Returns
        -------
        Array
            Integer scalar.

        Raises
        ------
        ValueError
            If the sampler reports no integration steps.
        """
        return _read(self.info, Info.NUM_INTEGRATION_STEPS, Field.NUM_STEPS)

    @property
    def accept_prob(self) -> Array:
        """Acceptance rate of the last transition.

        Returns
        -------
        Array
            Scalar between 0 and 1.

        Raises
        ------
        ValueError
            If the sampler reports no acceptance rate.
        """
        return _read(self.info, Info.ACCEPTANCE_RATE, Field.ACCEPT_PROB)

    @property
    def adapt_state(self) -> dict[str, Any]:
        """Tuned parameters under NumPyro's name, as in `extra_fields=("adapt_state.step_size",)`.

        Returns
        -------
        dict
            The field `parameters`.
        """
        return self.parameters


class BlackJAXKernel(MCMCKernel):
    """Run any BlackJAX MCMC sampler with `numpyro.infer.MCMC`.

    `num_warmup` of `MCMC` is the number of steps that the adaptation spends. Without an
    adaptation it is burn-in.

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
    - With a hand-set step size, pass `init_params` near the mode to `MCMC.run`. A step size
      that fits the mode is too large in the tails, and a chain that starts there can freeze.
    - `collect_warmup=True` returns copies of the state after the adaptation. NumPyro's
      progress bar does not cover the adaptation. `with blackjax.progress_bar(): mcmc.run(...)`
      does, and needs the extra `blackjax[progress]`.
    - For parallel chains on a CPU, call `numpyro.set_host_device_count(n)` before you import
      `blackjax` or `blackro`, because BlackJAX starts the JAX backend at import.
    - The adaptation and the sampling loop are two compiled programs. The chains of a run share
      them, and every call of `MCMC.run` compiles the adaptation again.
    - An adaptation that converts a traced value in Python cannot run here, for example
      `blackjax.mclmc_lrd_warmup`.
    - A dense inverse mass matrix from an adaptation (`is_mass_matrix_diagonal=False`,
      `blackjax.pathfinder_adaptation`) is factored at every draw, at a cost cubic in the
      dimension of the model. The window adaptation also factors it at every warmup step. For
      a model of a few hundred dimensions or more, use `blackjax.window_adaptation_low_rank`.
    - To continue from `mcmc.last_state`, use the same kernel object or pickle the whole `MCMC`
      object, because the kernel holds the static settings and the density of the model. A
      fresh kernel raises with `num_warmup=0`. With `num_warmup > 0` it runs its own adaptation
      and continues the saved state with its own static settings.
    - MEADS and ChEES need `init_params` that are near the posterior and differ across chains.
    - As in NumPyro's own kernels, `param` sites keep the value of the first run, and
      `numpyro.prng_key()` in a model gives an exact sampler one fixed draw.
    - The sampler must keep one position per latent site. `blackjax.orbital_hmc` does not, so
      it raises. The Laplace samplers have entries that add the missing sites, for example
      `~~blackro.mcmc.laplace_hmc()`.

    Examples
    --------
    A sampler with fixed parameters:

    ```python
    kernel = BlackJAXKernel(model, blackjax.slice_sampling, width=0.2)
    mcmc = MCMC(kernel, num_warmup=1_000, num_samples=1_000)
    mcmc.run(random.key(0), x, y)
    ```

    NUTS with another adaptation. The window, staged and Pathfinder adaptations of BlackJAX are
    passed the same way:

    ```python
    low_rank = partial(blackjax.window_adaptation_low_rank, blackjax.nuts)
    kernel = BlackJAXKernel(model, blackjax.nuts, low_rank)
    ```

    MEADS tunes all chains together. Their number must be divisible by 4:

    ```python
    meads = partial(blackjax.meads_adaptation, num_chains=32)
    kernel = BlackJAXKernel(model, blackjax.ghmc, meads, cross_chain=True)
    mcmc = MCMC(
        kernel, num_warmup=1_000, num_samples=500, num_chains=32, chain_method="vectorized"
    )
    mcmc.run(random.key(0), x, y, init_params=starts_near_the_posterior)
    ```

    ChEES goes through `~~blackro.adaptation.chees_adaptation()`:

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
        model: Model,
        algorithm: Algorithm,
        adaptation: Adaptation | None = None,
        *,
        cross_chain: bool = False,
        init_strategy: InitStrategy = init_to_uniform,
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
    ) -> LogDensityFn:
        """Return the log density for these model arguments; with a key it is a random estimate."""
        model_kwargs = model_kwargs or {}
        potential_fn = self._potential_fn_gen(*model_args, **model_kwargs)

        def logdensity_fn(z: Position, rng_key: Array | None = None) -> Array:
            if rng_key is None:
                return -potential_fn(z)
            # `potential_fn` pins `numpyro.prng_key()` to a constant, so evaluate the model.
            # Seed the plates only: a latent site that `z` lacks must stay an error.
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
        # `sample` builds the sampler at every draw. What the constructor computes from fixed
        # values (the factors of a dense matrix) is evaluated once, when the step is compiled.
        with jax.ensure_compile_time_eval():
            return self._algorithm(logdensity_fn, **self._parameters, **self._static, **tuned)

    def init(
        self,
        rng_key: Array,
        num_warmup: int,
        init_params: Position | None,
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
        TypeError
            If a parameter is missing, or if the adaptation also returns it.
        RuntimeError
            If NumPyro finds no start with a finite log density and gradient.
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
        # `MCMC` compiles `sample` once, so chains and later runs reuse the first density.
        if self._potential_fn_gen is None:
            self._potential_fn_gen = model_info.potential_fn
            self._fixed_sites = {
                name: {"type": site["type"], "value": site["value"]}
                for name, site in model_info.model_trace.items()
                if site["type"] in (SiteType.PARAM, SiteType.MUTABLE)
            }
        # Supports and plates depend on the model arguments, so read them again in every run.
        self._postprocess_fn_gen = model_info.postprocess_fn
        trace_of_this_run = {**model_info.model_trace, **self._fixed_sites}
        self._stochastic_model = minibatch_model(self.model, trace_of_this_run)
        self._sample_fn = self.sample
        z = model_info.param_info.z if init_params is None else init_params

        def warmup(key: Array, z: Position) -> tuple[PyTree, dict[str, Any]]:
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

        def start(state: PyTree, tuned: dict[str, Any], key: Array) -> KernelState:
            step = self._build(tuned, model_args, model_kwargs).step
            stepped, info = jax.eval_shape(step, key, state)
            # Some samplers start with Python numbers in the state: use the dtypes of the step.
            state = jax.tree.map(lambda leaf, new: jnp.asarray(leaf, new.dtype), state, stepped)
            info = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), info)
            if hasattr(info, Info.NONANS):  # MCLMC: zeros would read as "the step failed"
                info = info._replace(**{Info.NONANS: ~getattr(info, Info.NONANS)})
            return KernelState(state, info, tuned, jnp.asarray(num_warmup if adapt else 0), key)

        def run(key_warmup: Array, z: Position, key_chain: Array) -> KernelState:
            if not batched:
                return start(*warmup(key_warmup, z), key_chain)
            if self._cross_chain and adapt:
                state, tuned = warmup(key_warmup[0], z)
                in_axes = (0, None, 0)  # one state and key per chain, shared tuned values
                return vmap(start, in_axes, axis_size=len(key_chain))(state, tuned, key_chain)
            return vmap(lambda kw, z, kc: start(*warmup(kw, z), kc))(key_warmup, z, key_chain)

        # Compiled, so a value that depends on the data can only leave as an array.
        # Sequential chains pass the same argument objects, so they share it by their ids.
        run_id = (id(model_args), id(model_kwargs), num_warmup, batched)
        if self._warmup[0] != run_id:
            self._static = {}
            # Storing the arguments keeps their ids unique.
            self._warmup = (run_id, jax.jit(run), model_args, model_kwargs)
        state = self._warmup[1](key_warmup, z, key_chain)
        if self._max_tree_depth is not None:
            # An adaptation of the caller can return the depth.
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
    ) -> Callable[[Position], Sites]:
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
        # Seed the plates only: a missing latent site must stay an error.
        return seed(constrain, POSTPROCESS_SEED, hide_types=[SiteType.SAMPLE])

    def __getstate__(self) -> dict[str, Any]:
        """Leave the compiled adaptation out of pickles."""
        return {**self.__dict__, "_warmup": (None,)}


class _Tuner(NamedTuple):
    """The default adaptation of an entry.

    A keyword of the entry goes to every function that names it: the tuner, the sampler or
    both. The two fields after the tuner are the exceptions.

    Attributes
    ----------
    adaptation
        Called as `adaptation(logdensity_fn, **keywords)`.
    passed_on
        Keywords of the sampler that go to the tuner only, which returns them.
    tuned
        Parameters of the sampler that the tuner sets. A call that fixes one of them raises.
    """

    adaptation: Adaptation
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
    model: Model,
    *,
    adaptation: Literal["default"] | Adaptation | None = "default",
    init_strategy: InitStrategy = init_to_uniform,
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
        If a keyword is not one of BlackJAX's, a required one is missing, or the default
        adaptation sets it, for example `step_size`.
    ValueError
        If `adaptation` is something else, or `cross_chain=True` with the default adaptation.

    Notes
    -----
    - `MCMC` must run with `num_warmup > 0` when an adaptation sets the step size.
    - With the default adaptation, `integrator` goes to the adaptation and to the sampler.
      `divergence_threshold` goes to the sampler only, and the window adaptation tunes with
      BlackJAX's default.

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
    kernel._max_tree_depth = parameters.get(
        Parameter.MAX_NUM_DOUBLINGS, default[Parameter.MAX_NUM_DOUBLINGS].default
    )
    return kernel


def hmc(
    model: Model,
    *,
    adaptation: Literal["default"] | Adaptation | None = "default",
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, a required one is missing, or the default
        adaptation sets it.
    ValueError
        If `adaptation` is something else, or `cross_chain=True` with the default adaptation.

    Notes
    -----
    - The chain can stand still with an acceptance rate near 1 when `num_integration_steps`
      times the tuned step size is close to a full period of the posterior (2 pi in the tuned
      metric), because the trajectory then ends where it started. Check the effective sample
      size, and change `num_integration_steps` or use `~~blackro.mcmc.nuts()`.
    - With the default adaptation, `integrator` goes to the adaptation and to the sampler, and
      `divergence_threshold` and `build_proposal` go to the sampler only.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(hmc, _HMC, *options)


def mclmc(
    model: Model,
    *,
    adaptation: Literal["default"] | Adaptation | None = "default",
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, a required one is missing, or the default
        adaptation sets it.
    ValueError
        If `adaptation` is something else, or `cross_chain=True` with the default adaptation, or
        if the default adaptation rejects the value of an option.

    Notes
    -----
    - `MCMC` must run with `num_warmup > 0` when an adaptation sets the parameters.
    - The adaptation is also the burn-in, so standardize the data or start near the mode
      (`init_strategy=init_to_value(...)`). On unstandardized data the adaptation can collapse.
      A step size of zero or NaN is reported as a divergence at every draw, and a tiny one is
      not reported. Check `r_hat` and the effective sample size over several chains.
    - With the default adaptation, `integrator` goes to the adaptation and to the sampler.
      `desired_energy_var_max_ratio` goes to the sampler only, where BlackJAX multiplies it by
      its own energy variance of 5e-4 and not by the `desired_energy_var` of the call. A step
      that it rejects repeats the last draw and is not reported as a divergence.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(mclmc, _MCLMC, *options)


def adjusted_mclmc(
    model: Model,
    *,
    adaptation: Literal["default"] | Adaptation | None = "default",
    init_strategy: InitStrategy = init_to_uniform,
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
        `blackjax.adjusted_mclmc`, of which `step_size` and `integration_steps_params`, for
        example `(3,)`, are required with `adaptation=None`.

    Returns
    -------
    BlackJAXKernel
        A kernel for `numpyro.infer.MCMC`.

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, a required one is missing, or the default
        adaptation sets it.
    ValueError
        If `adaptation` is something else, or `cross_chain=True` with the default adaptation, or
        if the default adaptation rejects the value of an option.

    Notes
    -----
    - `MCMC` must run with `num_warmup > 0` when an adaptation sets the parameters.
    - Standardize the data. Without it, the adaptation can take tens of thousands of
      integration steps per transition, and a compiled loop cannot be interrupted.
    - A failed adaptation is reported as a divergence at every draw when its step size is zero
      or NaN. A tiny step size is not reported, so check `r_hat` and the effective sample size
      over several chains.
    - With the default adaptation, `integrator` and `L_proposal_factor` go to the adaptation and
      to the sampler, and `divergence_threshold` goes to the sampler only.
    - `target_num_integration_steps` must be a whole number for this sampler. For another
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
    model: Model,
    *,
    adaptation: Literal["default"] | Adaptation | None = "default",
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, a required one is missing, or the default
        adaptation sets it.
    ValueError
        If `adaptation` is something else, or `cross_chain=True` with the default adaptation, or
        if the default adaptation rejects the value of an option.

    Notes
    -----
    - `MCMC` must run with `num_warmup > 0` when an adaptation sets the parameters.
    - Standardize the data and check the effective sample size, as for
      `~~blackro.mcmc.adjusted_mclmc()`.
    - With the default adaptation, `integrator` and `L_proposal_factor` go to the adaptation and
      to the sampler. `divergence_threshold` and `next_random_arg_fn` go to the sampler only.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(adjusted_mclmc_dynamic, _ADJUSTED_MCLMC_DYNAMIC, *options)


def mhmc(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(mhmc, None, *options)


def dhmc(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.

    Notes
    -----
    `~~blackro.adaptation.chees_adaptation()` tunes this sampler over many chains. Pass it as
    `adaptation` with `cross_chain=True`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(dhmc, None, *options)


def dmhmc(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(dmhmc, None, *options)


def rmhmc(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(rmhmc, None, *options)


def ghmc(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.

    Notes
    -----
    `blackjax.meads_adaptation` tunes this sampler over many chains. Pass it as `adaptation`
    with `cross_chain=True`, as in the examples of `~~blackro.mcmc.BlackJAXKernel`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(ghmc, None, *options)


def mala(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(mala, None, *options)


def barker(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(barker, None, *options)


def rmh(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(rmh, None, *options)


def irmh(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(irmh, None, *options)


def additive_step_random_walk(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(additive_step_random_walk, None, *options)


def slice_sampling(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.

    Notes
    -----
    - The sampler needs no gradient. On a model that JAX cannot differentiate in reverse mode,
      pass `validate_grad=False`.
    - In single precision a chain can get stuck at a point without a finite log density. Some of
      its later draws are then reported as `diverging`.
    - `width` must be positive. BlackJAX does not check it, and a negative value can loop
      without end.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(slice_sampling, None, *options)


def coordinate_slice(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.

    Notes
    -----
    In single precision a chain can get stuck, as for `~~blackro.mcmc.slice_sampling()`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(coordinate_slice, None, *options)


def gist_step_size(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(gist_step_size, None, *options)


def gist_trajectory_length(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _entry(gist_trajectory_length, None, *options)


def laplace_hmc(
    model: Model,
    *,
    latent: str | Sequence[str],
    theta_init: Position | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_hmc` on a NumPyro model.

    HMC runs on some latent sites, and a Laplace approximation marginalizes the others.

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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function, `latent` is empty, or `theta_init` does
        not have one start per site in `latent`.

    Notes
    -----
    - `inverse_mass_matrix` has one entry per unconstrained value of the sites that are not in
      `latent`.
    - The draws of the sites in `latent` come from the Laplace approximation, one per step, and
      are in `mcmc.get_samples()`. Each site matches the posterior where its conditional is
      close to Gaussian. A quantity computed from many of them, such as their mean, can still
      be biased. With a Gaussian likelihood the approximation is exact.
    - `info.lbfgs_hit_maxiter` shows whether the inner optimizer ran out of iterations.
      `info.lbfgs_converged` is usually 0, because the optimizer rarely reaches BlackJAX's
      default gradient tolerance of 1e-8.
    - BlackJAX ignores an unknown key in `optimizer_kwargs`.
    - `potential_energy` is not available, because the state has no log density of all sites.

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
    model: Model,
    *,
    latent: str | Sequence[str],
    theta_init: Position | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_mhmc` on a NumPyro model.

    Multinomial HMC runs on some latent sites, and a Laplace approximation marginalizes the
    others.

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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function, `latent` is empty, or `theta_init` does
        not have one start per site in `latent`.

    Notes
    -----
    The limits are those of `~~blackro.mcmc.laplace_hmc()`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _laplace_entry(laplace_mhmc, latent, theta_init, optimizer_kwargs, *options)


def laplace_dhmc(
    model: Model,
    *,
    latent: str | Sequence[str],
    theta_init: Position | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_dhmc` on a NumPyro model.

    Dynamic HMC runs on some latent sites, and a Laplace approximation marginalizes the others.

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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function, `latent` is empty, or `theta_init` does
        not have one start per site in `latent`.

    Notes
    -----
    The limits are those of `~~blackro.mcmc.laplace_hmc()`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _laplace_entry(laplace_dhmc, latent, theta_init, optimizer_kwargs, *options)


def laplace_dmhmc(
    model: Model,
    *,
    latent: str | Sequence[str],
    theta_init: Position | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.laplace_dmhmc` on a NumPyro model.

    Dynamic multinomial HMC runs on some latent sites, and a Laplace approximation marginalizes
    the others.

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

    Raises
    ------
    TypeError
        If a keyword is not one of BlackJAX's, or a required one is missing.
    ValueError
        If `adaptation` is neither `None` nor a function, `latent` is empty, or `theta_init` does
        not have one start per site in `latent`.

    Notes
    -----
    The limits are those of `~~blackro.mcmc.laplace_hmc()`.
    """
    options = (model, adaptation, init_strategy, cross_chain, validate_grad, parameters)
    return _laplace_entry(laplace_dmhmc, latent, theta_init, optimizer_kwargs, *options)


def elliptical_slice(
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.elliptical_slice` on a NumPyro model. Needs double precision.

    Elliptical slice sampling moves on ellipses of a reference Gaussian and has no parameter to
    tune. BlackJAX takes the Gaussian and the rest of the log density, which the entry computes
    as the log density of the model minus that of the Gaussian. Any Gaussian gives the
    posterior, and one near the posterior mixes fastest.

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
    ValueError
        If `adaptation` is neither `None` nor a function.

    Notes
    -----
    - The run raises `ValueError` in single precision, where BlackJAX's slice loop can run
      without end: a large log density absorbs the small term that the loop compares with. Call
      `jax.config.update("jax_enable_x64", True)` first.
    - An adaptation must return the Gaussian that it built its state with. With another one the
      slice loop can also run without end.
    - Without `mean` and `cov`, every latent site must have a `Normal` or `MultivariateNormal`
      prior whose parameters do not depend on another latent site. Any other model raises in
      the first run.
    - A narrow Gaussian needs a start inside it. Pass `init_params`.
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
    model: Model,
    *,
    adaptation: Adaptation | None = None,
    init_strategy: InitStrategy = init_to_uniform,
    cross_chain: bool = False,
    validate_grad: bool = True,
    **parameters: Any,
) -> BlackJAXKernel:
    """Run `blackjax.mgrad_gaussian` on a NumPyro model.

    The marginal sampler for latent Gaussian models splits the log density into a reference
    Gaussian and the rest, as in `~~blackro.mcmc.elliptical_slice()`, and proposes with the
    gradient of the rest.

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
        If `covariance` and `cov_svd` differ by more than a thousandth of the norm of
        `covariance`, or if `adaptation` is neither `None` nor a function.

    Notes
    -----
    - `covariance` and `cov_svd` must be the same matrix, or the posterior is wrong. The check
      compares norms, so it can miss a difference in a direction of small variance, and it does
      not see what an adaptation returns.
    - Tune `step_size` by hand to an acceptance rate near one half. BlackJAX's default of 1
      fits a density on the scale of its Gaussian and is often far too large.
    - The chain needs a start near the mode. Pass `init_params`.
    - The covariance is dense, and BlackJAX decomposes it at a cost cubic in the dimension.
    - Without a covariance the priors must be fixed normal priors, as for
      `~~blackro.mcmc.elliptical_slice()`.
    """
    name = mgrad_gaussian.__name__
    check_keywords(name, parameters, keywords(blackjax.mgrad_gaussian.differentiable))
    if Parameter.MEAN in parameters and Parameter.COVARIANCE not in parameters:
        # BlackJAX shifts the density by the mean with `covariance`, also next to `cov_svd`.
        msg = f"{name}() needs covariance next to mean"
        raise TypeError(msg)
    covariance, svd = parameters.get(Parameter.COVARIANCE), parameters.get(Parameter.COV_SVD)
    if covariance is not None and svd is not None:
        # BlackJAX samples with `cov_svd`, and `_remainder` subtracts `covariance`.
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

    Without a Gaussian from the caller, the first `init` reads the prior from the model.
    """

    def init(
        self,
        rng_key: Array,
        num_warmup: int,
        init_params: Position | None,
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

    position: Position
    chain: PyTree


def _entry(
    entry: FunctionType,
    tuner: _Tuner | None,
    model: Model,
    adaptation: Literal["default"] | Adaptation | None,
    init_strategy: InitStrategy,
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
        adaptation = _fixed_or_function(name, adaptation, default=tuner is not None)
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
    # The tuner checks its options when it is built, so build it once here.
    tune(lambda position: jnp.zeros(()))
    return BlackJAXKernel(model, algorithm, tune, **options, **sampling)


def _fixed_or_function(
    name: str, adaptation: Literal["default"] | Adaptation | None, default: bool = False
) -> Adaptation | None:
    """Return `adaptation`, or raise `ValueError` when it is neither `None` nor a function."""
    if adaptation is None or callable(adaptation):
        return adaptation
    if default:
        msg = f'{name}(): adaptation must be "default", None or a function, got {adaptation!r}'
    else:
        msg = f"{name}() has no default adaptation: pass None or a function, got {adaptation!r}"
    raise ValueError(msg)


def _laplace_entry(
    entry: FunctionType,
    latent: str | Sequence[str],
    theta_init: Position | None,
    optimizer_kwargs: dict[str, Any] | None,
    model: Model,
    adaptation: Adaptation | None,
    init_strategy: InitStrategy,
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
    constructor: Algorithm,
    latent: tuple[str, ...],
    theta_init: Position | None,
    optimizer_kwargs: dict[str, Any],
    logdensity_fn: LogDensityFn,
    **parameters: Any,
) -> SamplingAlgorithm:
    """Build a Laplace sampler whose state has one position per latent site.

    BlackJAX's chain holds the sites that are not in `latent`. Every step adds one draw of the
    sites in `latent` from BlackJAX's `sample_theta`.
    """

    def log_joint_fn(theta: Position, phi: Position) -> Array:
        return logdensity_fn({**theta, **phi})

    def build(
        position: Position,
    ) -> tuple[SamplingAlgorithm, Callable[..., Position]]:
        # HMC needs at least one site of its own.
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

    def init(position: Position, rng_key: Array) -> _LaplaceState:
        sampler, _ = build(position)
        phi = {name: value for name, value in position.items() if name not in latent}
        # The dynamic samplers need the key, and the static ones ignore it.
        chain: Any = sampler.init(phi, rng_key)
        return _LaplaceState({**chain.position, **chain.theta_star}, chain)

    def step(rng_key: Array, state: _LaplaceState) -> tuple[_LaplaceState, PyTree]:
        key_step, key_theta = random.split(rng_key)
        sampler, sample_theta = build(state.position)
        stepped: tuple[Any, Any] = sampler.step(key_step, state.chain)
        chain, info = stepped
        theta = sample_theta(key_theta, chain.position, chain.theta_star)
        return _LaplaceState({**chain.position, **theta}, chain), info

    return SamplingAlgorithm(init, step)  # ty: ignore[invalid-argument-type]


def _gaussian_prior(
    model: Model, model_args: tuple[Any, ...], model_kwargs: dict[str, Any]
) -> tuple[Array, Array]:
    """Read the mean and the covariance of a Gaussian prior from a model.

    The order is that of `ravel_pytree` on the position: the sites sorted by name.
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


def _remainder(logdensity_fn: LogDensityFn, mean: Array, covariance: Array) -> LogDensityFn:
    """Return the log density minus the log density of the Gaussian."""
    reference = dist.MultivariateNormal(mean, covariance_matrix=covariance)
    return lambda z: logdensity_fn(z) - reference.log_prob(ravel_pytree(z)[0])


def _elliptical_slice(
    logdensity_fn: LogDensityFn,
    *,
    prior: tuple[Array, Array] | None = None,
    mean: Array | None = None,
    cov: Array | None = None,
) -> SamplingAlgorithm:
    """Build `blackjax.elliptical_slice` on the full log density; it raises in single precision."""
    # The Gaussian of the caller or of the adaptation comes before the prior.
    if mean is None and cov is None and prior is not None:
        mean, cov = prior
    if mean is None or cov is None:
        msg = "elliptical_slice needs mean and cov: from the call, or from the adaptation"
        raise ValueError(msg)
    algorithm = blackjax.elliptical_slice(_remainder(logdensity_fn, mean, cov), mean=mean, cov=cov)

    def double(state: PyTree) -> PyTree:
        if jnp.finfo(state.logdensity.dtype).bits < jnp.finfo(jnp.float64).bits:
            msg = (
                "elliptical_slice needs double precision: in single precision the slice loop of "
                'BlackJAX can run without end. Call jax.config.update("jax_enable_x64", True) '
                "before any JAX computation."
            )
            raise ValueError(msg)
        return state

    def init(position: Position, rng_key: Array | None = None) -> PyTree:
        return double(algorithm.init(position))

    def step(rng_key: Array, state: PyTree) -> tuple[PyTree, PyTree]:
        return algorithm.step(rng_key, double(state))

    return SamplingAlgorithm(init, step)  # ty: ignore[invalid-argument-type]


def _mgrad_gaussian(
    logdensity_fn: LogDensityFn,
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


def _read(source: PyTree, name: str, field: str) -> Array:
    """Read a BlackJAX attribute for a NumPyro field.

    A missing one raises `ValueError`, because NumPyro turns an `AttributeError` into an
    unrelated `TypeError`.
    """
    try:
        return getattr(source, name)
    except AttributeError:
        msg = f"{field!r} is not available: {type(source).__name__} has no {name!r}"
        raise ValueError(msg) from None


def _is_array(value: object) -> bool:
    """Tell whether every leaf of a tuned value is a JAX array."""
    return all(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(value))
