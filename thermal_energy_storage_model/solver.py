"""Core solver implementation for the 1D stratified thermal storage model."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from itertools import accumulate
from typing import cast

import numpy as np

from ._kernels import (
    convective_adjustment,
    implicit_coefficients,
    implicit_solve,
    solve_tdma,
    tvd_correction,
    tvd_fluxes,
)
from .config import StorageConfig
from .diffusors import DiffusorModel, PointDiffusor, UniformDiffusor
from .fluids import ConstantFluidProperties, FluidProperties, WaterProperties
from .geometry import CylinderGeometry, GeometryModel
from .losses import ConstantAmbientLoss, LossModel
from .ports import HeatExchangerPort
from .presets import StoragePresets
from .state import StorageInputs, StorageOutputs, StorageState

# ---------------------------------------------------------------------------
# Core model
# ---------------------------------------------------------------------------

# Largest grid for which WaterProperties are evaluated on Python floats
# instead of NumPy arrays (measured break-even of the two, ~35-40 nodes).
_SCALAR_FLUID_MAX_NODES: int = 32

# Explicit solver limits per (sub-)step: Courant number <= _CFL_SAFETY (safety
# margin of the advective CFL condition, also in max_stable_dt), and the
# stability number (Courant number + conduction / heat-exchanger number,
# see ThermalStorage1D._stability_numbers) <= _STABILITY_LIMIT.
_CFL_SAFETY: float = 0.9
_STABILITY_LIMIT: float = 1.0

_HX_FLOW_DIRECTIONS = ("downward", "upward")


class _FluidState:
    """
    Fluid properties at one temperature profile (see
    :meth:`ThermalStorage1D._fluid_state`).

    Attributes
    ----------
    C_list : list[float]
        Node heat capacities ``rho(T)·V·cp(T)`` [J/K].
    cp_mean : float
        Mean of cp(T) over the nodes [J/(kg·K)] (as ``np.mean``).
    rho : list[float] or numpy.ndarray
        Densities [kg/m³].
    """

    __slots__ = ("C_list", "_C_array", "cp_mean", "rho")

    def __init__(self, C_list: list[float], cp_mean: float, rho,
                 C_array: np.ndarray | None = None) -> None:
        self.C_list = C_list
        self.cp_mean = cp_mean
        self.rho = rho
        self._C_array = C_array

    @property
    def C_array(self) -> np.ndarray:
        """Node heat capacities as an array (created on first use)."""
        if self._C_array is None:
            self._C_array = np.array(self.C_list)
        return self._C_array


class ThermalStorage1D:
    """
    1D model of a stratified hot-water thermal energy storage.

    The storage is represented as a vertical stack of N layers (nodes) of a
    cylindrical, truncated-cone or truncated-pyramid geometry. The model is
    designed for co-simulation with district-heating network solvers: each
    call of :meth:`step` advances one coupling interval from a given
    :class:`StorageState` and the boundary conditions of that interval
    (port mass flows and inlet temperatures, heat exchangers, ambient
    temperature), and returns the outlet temperatures and the new state.
    ``step()`` depends only on its arguments and the configuration, so any
    state can be stepped again (rollback, iterative coupling).

    The model supports:

        - **Arbitrary hydraulic ports** at any height, simultaneous
          charging and discharging, diffusor zones
        - **Thermal stratification** with upwind or TVD (van Leer)
          advection and buoyancy (convective adjustment)
        - **Heat losses** through wall, lid and bottom (constant, split,
          depth-dependent or transient ground loss models)
        - **Heat conduction** between layers with an effective thermal
          conductivity
        - **Heat exchangers** (ε-NTU, lumped or segmented) and an optional
          **headspace** above the water surface
        - **Explicit or implicit** time integration; the explicit solver
          sub-steps automatically to stay within its stability limit

    Physical model
    --------------
    Energy balance for node i (i = 0 top, i = N-1 bottom), with C_i the
    node heat capacity:

        C_i · dT_i/dt = Q_adv,i + Q_port,i + Q_cond,i + Q_loss,i + Q_hx,i

    The port mass flows S_i (positive = inflow) define the flow across
    interface j between nodes j-1 and j, F_j = S_0 + ... + S_{j-1}
    (positive downward, F_0 = F_N = 0). Advection carries the upwind
    temperature across each interface; inflow enters with its inlet
    temperature, outflow leaves with the node temperature:

        Q_adv,i  = cp · (F_i · T_up,i − F_{i+1} · T_up,i+1)
        Q_port,i = cp · (max(S_i, 0) · T_in,i + min(S_i, 0) · T_i)
        Q_cond,i = K_{i-1} · (T_{i-1} − T_i) + K_i · (T_{i+1} − T_i)

    with K_j = λ_eff · A_j / Δz and λ_eff = lambda_eff_factor · lambda_fluid.
    See ``docs/physics.md`` for the TVD correction, the loss models, heat
    exchangers and the headspace.

    Parameters
    ----------
    config : StorageConfig
        Storage configuration parameters.

    Raises
    ------
    ValueError
        If configuration parameters are physically invalid.

    Examples
    --------
    Simple initialization and one timestep:

        >>> config = StorageConfig(volume=100.0, height=10.0, n_nodes=20)
        >>> storage = ThermalStorage1D(config)
        >>> state = storage.initialize(T_init=70.0)
        >>> inputs = StorageInputs.two_port(
        ...     m_dot_charge=6.0, T_charge_in=90.0,
        ...     m_dot_discharge=4.0, T_discharge_in=50.0,
        ...     height=config.height,
        ... )
        >>> outputs = storage.step(state, dt=60.0, inputs=inputs)
        >>> T_supply = outputs.port_temperatures[3]   # discharge_out (top)
        >>> T_return = outputs.port_temperatures[1]   # charge_out (bottom)

    Querying the largest timestep allowed by the CFL condition:

        >>> dt_max = storage.max_stable_dt(m_dot_max=10.0)
        >>> print(f"CFL-limited timestep: {dt_max:.0f} s")
        CFL-limited timestep: 440 s
    """

    def __init__(self, config: StorageConfig) -> None:
        self.config = config
        self._validate_config()
        self._precompute_geometry()

    @classmethod
    def from_preset(cls, preset: str, **params) -> ThermalStorage1D:
        """
        Create a storage instance from a predefined type.

        Predefined types encapsulate typical geometry and loss-model
        combinations for common storage types. The returned instance
        can be used directly without manually filling `StorageConfig`.

        Parameters
        ----------
        preset : str
            Storage type name. Available presets:

            ``"steel_tank_aboveground"``
                Above-ground steel tank (cylindrical, constant ambient temperature).
                Required parameters: *volume*, *height*.

            ``"steel_tank_buried"``
                Buried steel tank (cylindrical, ground-temperature profile).
                Required parameters: *volume*, *height*.

            ``"ptes"``
                Pit thermal energy storage
                (truncated cone, ground-temperature profile).
                Required parameters: *r_bottom*, *r_top*, *height*.

        **params
            Type-specific parameters. Forwarded directly to the
            matching `StoragePresets` method. Optional parameters
            have physically reasonable defaults.

        Returns
        -------
        ThermalStorage1D
            Fully configured storage instance.

        Raises
        ------
        ValueError
            If *preset* is unknown.

        Examples
        --------
        Above-ground steel tank:

            >>> tes = ThermalStorage1D.from_preset(
            ...     "steel_tank_aboveground",
            ...     volume=500.0, height=15.0,
            ... )

        Pit thermal energy storage:

            >>> tes = ThermalStorage1D.from_preset(
            ...     "ptes",
            ...     r_bottom=40.0, r_top=55.0, height=15.0,
            ...     burial_depth=0.5,
            ... )
        """
        # Each preset factory takes a different, preset-specific set of
        # required keyword arguments (volume/height vs. r_bottom/r_top/height),
        # so a precise common Callable signature isn't expressible here; the
        # actual argument check happens dynamically via **params below.
        preset_map: dict[str, Callable[..., StorageConfig]] = {
            "steel_tank_aboveground": StoragePresets.steel_tank_aboveground,
            "steel_tank_buried":      StoragePresets.steel_tank_buried,
            "ptes":                   StoragePresets.ptes,
        }
        if preset not in preset_map:
            raise ValueError(
                f"Unknown preset: '{preset}'. "
                f"Available presets: {sorted(preset_map)}."
            )
        config = preset_map[preset](**params)
        return cls(config)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        """Validate configuration parameters for physical plausibility."""
        cfg = self.config
        # "not x > 0" instead of "x <= 0" also rejects NaN.
        if not cfg.volume > 0:
            raise ValueError(f"volume must be positive, but is {cfg.volume}.")
        if not cfg.height > 0:
            raise ValueError(f"height must be positive, but is {cfg.height}.")
        if isinstance(cfg.n_nodes, bool) or not isinstance(cfg.n_nodes, (int, np.integer)):
            raise TypeError(
                f"n_nodes must be an integer, but is {cfg.n_nodes!r}."
            )
        if cfg.n_nodes < 2:
            raise ValueError(
                f"n_nodes must be at least 2, but is {cfg.n_nodes}."
            )
        if not cfg.rho > 0:
            raise ValueError(f"rho must be positive, but is {cfg.rho}.")
        if not cfg.cp > 0:
            raise ValueError(f"cp must be positive, but is {cfg.cp}.")
        if not cfg.lambda_fluid > 0:
            raise ValueError(
                f"lambda_fluid must be positive, but is {cfg.lambda_fluid}."
            )
        if not cfg.lambda_eff_factor >= 1.0:
            raise ValueError(
                f"lambda_eff_factor must be >= 1, but is {cfg.lambda_eff_factor}."
            )
        if not cfg.U_loss >= 0:
            raise ValueError(
                f"U_loss must be >= 0, but is {cfg.U_loss}."
            )
        if not math.isfinite(cfg.T_ambient):
            raise ValueError(f"T_ambient must be finite, but is {cfg.T_ambient}.")
        if cfg.T_ground is not None:
            if not math.isfinite(cfg.T_ground):
                raise ValueError(f"T_ground must be finite, but is {cfg.T_ground}.")
            if not cfg.z_ground_layer > 0:
                raise ValueError(
                    f"z_ground_layer must be positive, but is {cfg.z_ground_layer}."
                )
        if cfg.headspace:
            for name in ("H_headspace", "rho_headspace", "cp_headspace"):
                value = getattr(cfg, name)
                if not value > 0:
                    raise ValueError(f"{name} must be positive, but is {value}.")
            for name in ("U_roof", "h_headspace_water"):
                value = getattr(cfg, name)
                if not value >= 0:
                    raise ValueError(f"{name} must be >= 0, but is {value}.")
            if not math.isfinite(cfg.T_headspace_init):
                raise ValueError(
                    f"T_headspace_init must be finite, but is {cfg.T_headspace_init}."
                )
        if cfg.geometry is not None and not isinstance(cfg.geometry, GeometryModel):
            raise ValueError(
                "geometry must be an instance of GeometryModel."
            )
        if cfg.loss_model is not None and not isinstance(cfg.loss_model, LossModel):
            raise ValueError(
                "loss_model must be an instance of LossModel."
            )
        if cfg.fluid is not None and not isinstance(cfg.fluid, FluidProperties):
            raise ValueError(
                "fluid must be an instance of FluidProperties."
            )
        if cfg.advection_scheme not in ("upwind", "tvd"):
            raise ValueError(
                f"advection_scheme must be 'upwind' or 'tvd', "
                f"but is '{cfg.advection_scheme}'."
            )
        if cfg.solver not in ("explicit", "implicit"):
            raise ValueError(
                f"solver must be 'explicit' or 'implicit', "
                f"but is '{cfg.solver}'."
            )
        if cfg.diffusor_model is not None and not isinstance(cfg.diffusor_model, DiffusorModel):
            raise ValueError(
                "diffusor_model must be an instance of DiffusorModel."
            )

    def _precompute_geometry(self) -> None:
        """
        Precompute geometric and thermal quantities.

        All derived quantities are computed once during initialization.
        If config.geometry is set, that geometry model is used;
        otherwise a CylinderGeometry is created automatically from
        volume and height (backward compatibility).
        """
        cfg = self.config
        n = cfg.n_nodes

        # Determine geometry model
        if cfg.geometry is not None:
            geom = cfg.geometry
        else:
            geom = CylinderGeometry.from_volume(cfg.volume, cfg.height)
        self._geom: GeometryModel = geom

        self.n: int = n
        self.dz: float = geom.height / n    # uniform node height [m]

        # Per-node geometry
        self._A_cross_nodes: np.ndarray = geom.A_cross_nodes(n)
        self._V_nodes: np.ndarray = geom.V_nodes(n)
        self._V_nodes_list: list[float] = self._V_nodes.tolist()
        self._m_nodes: np.ndarray = cfg.rho * self._V_nodes
        self._m_nodes_list: list[float] = self._m_nodes.tolist()
        self._C_nodes: np.ndarray = self._m_nodes * cfg.cp

        # Representative cross-section for CFL calculation: smallest area
        # (conservative: highest flow velocity)
        self.A_cross: float = float(np.min(self._A_cross_nodes))

        # Lid area [m²]: top cross-section of the geometry
        self._A_lid: float = float(geom.A_cross(geom.height))

        # Wall area per node [m²]. With the headspace model, the water surface
        # is not in contact with the lid: the lid path runs through the
        # headspace (U_roof), so the lid is not part of the top node's loss area.
        self.A_wall: np.ndarray = geom.A_wall_nodes(n)
        if cfg.headspace:
            self.A_wall[0] = max(float(self.A_wall[0]) - self._A_lid, 0.0)

        # Effective thermal conductivity
        self._lambda_eff: float = cfg.lambda_fluid * cfg.lambda_eff_factor

        # Conduction coefficients at n-1 interfaces between nodes [W/K]
        #   K_iface[k] = λ_eff · A_iface[k] / dz
        #   A_iface[k] = mean cross-section between node k and k+1
        A_iface = 0.5 * (self._A_cross_nodes[:-1] + self._A_cross_nodes[1:])
        self._A_iface: np.ndarray = A_iface
        self._A_iface_list: list[float] = A_iface.tolist()
        self._K_cond_iface: np.ndarray = self._lambda_eff * A_iface / self.dz

        # Per-interface TVD Courant-number denominator ρ · A_iface · Δz [kg],
        # evaluated in the same operation order as the per-step formula.
        self._tvd_denominator: list[float] = [
            cfg.rho * a * self.dz for a in A_iface.tolist()
        ]

        # Backward-compatible scalar quantities (representative of mid node)
        self.m_node: float = float(np.mean(self._m_nodes))
        self._C_node: float = float(np.mean(self._C_nodes))
        self.K_cond: float = float(np.mean(self._K_cond_iface))
        self._radius: float = float(np.sqrt(geom.volume / (np.pi * geom.height)))

        # z-coordinates of node centers measured from bottom [m]
        # Index 0 = top (z near geom.height), index N-1 = bottom (z near 0)
        self._z_nodes: np.ndarray = np.linspace(
            geom.height - self.dz / 2.0,
            self.dz / 2.0,
            n,
        )

        # Determine loss model
        if cfg.loss_model is not None:
            self._loss_model: LossModel = cfg.loss_model
        else:
            self._loss_model = ConstantAmbientLoss(cfg.U_loss, cfg.T_ambient)

        # Determine fluid-property model
        if cfg.fluid is not None:
            self._fluid: FluidProperties = cfg.fluid
        else:
            self._fluid = ConstantFluidProperties(cfg.rho, cfg.cp, cfg.lambda_fluid)

        # Determine diffusor mixing model
        if cfg.diffusor_model is not None:
            self._diffusor: DiffusorModel = cfg.diffusor_model
        else:
            self._diffusor = PointDiffusor()

        # Port height -> (node, weight) pairs of the built-in diffusor models,
        # whose mapping depends only on the port height (see _port_weights).
        self._port_weight_cache: dict = {}

        # Per-step caches (see _fluid_state / _conduction_coefficients /
        # _full_charge_capacity)
        self._fluid_cache: tuple | None = None
        self._fluid_const_cache: tuple | None = None
        self._K_cond_cache: tuple = (None, [])
        self._soc_cache: tuple | None = None

        # Loss-model kind:
        #   "steady"   no internal state (base-class advance())
        #   "stateful" internal state in StorageState.loss_state
        #   "legacy"   advance() keeps the state inside the model object
        #              (former interface for custom models, see LossModel)
        loss_type = type(self._loss_model)
        if self._loss_model.initial_state(n) is not None:
            self._loss_kind = "stateful"
        elif loss_type.advance is LossModel.advance:
            self._loss_kind = "steady"
        else:
            self._loss_kind = "legacy"

        # Unbalanced port mass flows are reported once per storage (see step())
        self._mass_balance_warned: bool = False
        # Likewise ports and heat exchangers outside the tank
        self._position_warned: bool = False

    # ------------------------------------------------------------------
    # Public initialization method
    # ------------------------------------------------------------------

    def initialize(
        self,
        T_init: float | np.ndarray,
        time: float = 0.0,
    ) -> StorageState:
        """
        Create the initial storage state.

        Parameters
        ----------
        T_init : float or array-like
                        Initial temperature [°C].

                        - Scalar: uniform initial temperature for all nodes.
                        - Array of length n_nodes: custom temperature profile.
                            Index 0 = top (hot), index N-1 = bottom (cold).
        time : float, optional
                        Start time [s]. Default: 0.0.

        Returns
        -------
        StorageState
            Initial storage state, including the initial headspace
            temperature and loss-model state (e.g. ground temperatures).

        Raises
        ------
        ValueError
            If `T_init` has wrong array length or non-finite values.

        Examples
        --------
        Uniform initial profile:

            >>> storage = ThermalStorage1D(StorageConfig(volume=100.0, height=10.0))
            >>> state = storage.initialize(T_init=70.0)

        Linear stratified profile (80 °C top, 40 °C bottom):

            >>> import numpy as np
            >>> T_profile = np.linspace(80.0, 40.0, storage.n)
            >>> state = storage.initialize(T_init=T_profile)
            >>> state.T_top, state.T_bottom
            (80.0, 40.0)
        """
        # Scalar or profile, decided on the converted array: no type narrowing
        # of T_init is needed (np.isscalar() narrows only in newer NumPy stubs).
        temps = np.asarray(T_init, dtype=float)
        if temps.ndim == 0:
            temps = np.full(self.n, float(temps))
        else:
            temps = temps.copy()
            if temps.shape != (self.n,):
                raise ValueError(
                    f"T_init array must have length n_nodes={self.n}, "
                    f"but has shape {temps.shape}."
                )
        if not np.all(np.isfinite(temps)):
            raise ValueError("T_init must be finite.")

        # Optional bottom-zone correction: linear gradient from T_ground (z=0)
        # to regular profile value at z=z_ground_layer.
        # Models heat exchange with ground in diffusor zone.
        if self.config.T_ground is not None:
            T_g = float(self.config.T_ground)
            z_layer = float(self.config.z_ground_layer)
            for i in range(self.n):
                z_i = float(self._z_nodes[i])
                if z_i < z_layer:
                    frac = z_i / z_layer  # 0 = bottom, 1 = upper boundary
                    temps[i] = T_g * (1.0 - frac) + temps[i] * frac

        T_hs = self.config.T_headspace_init if self.config.headspace else None
        return StorageState(
            temperatures=temps,
            time=float(time),
            T_headspace=T_hs,
            loss_state=self._loss_model.initial_state(self.n),
        )

    # ------------------------------------------------------------------
    # Information methods
    # ------------------------------------------------------------------

    def get_stored_energy(
        self,
        state: StorageState,
        T_ref: float = 0.0,
    ) -> float:
        """
        Compute thermal energy stored in the tank.

        Parameters
        ----------
        state : StorageState
            Current storage state.
        T_ref : float, optional
            Reference temperature for energy calculation [°C]. Default: 0.0.

        Returns
        -------
        float
            Stored energy [J] = m_total · c_p · (T_mean - T_ref).

        Notes
        -----
        For relative usable heat, T_ref is typically network return
        temperature (for example 50 °C).

        For temperature-dependent fluid properties:
        E = Σ_k ρ(T_k) · V_k · cp(T_k) · (T_k − T_ref) is computed. This is
        an approximation: the fixed node volumes hold a temperature-dependent
        mass, while the port mass flows are balanced, and advection uses the
        profile-mean cp. Changes of E then match the port enthalpy flows only
        within a few percent of the throughput (exact for constant
        properties); see ``docs/physics.md``.
        """
        T = np.asarray(state.temperatures)
        C_nodes = self._fluid_state(T).C_array
        return float(np.add.reduce(C_nodes * (T - T_ref), axis=None))  # == np.sum

    def get_soc(
        self,
        state: StorageState,
        T_min: float,
        T_max: float,
    ) -> float:
        """
        Compute state of charge (SOC) of the storage.

        Parameters
        ----------
        state : StorageState
            Current storage state.
        T_min : float
            Temperature at full discharge [°C].
        T_max : float
            Temperature at full charge [°C].

        Returns
        -------
        float
            State of charge between 0 (empty) and 1 (full).

        Raises
        ------
        ValueError
            If T_max <= T_min.

        Notes
        -----
        SOC = E(T) / E_full with :meth:`get_stored_energy` relative to
        ``T_min``; ``E_full`` is the stored energy of the tank uniformly at
        ``T_max``, evaluated with the fluid properties at ``T_max``, so a
        tank uniformly at ``T_max`` has SOC = 1 also for temperature-dependent
        properties.
        """
        if T_max <= T_min:
            raise ValueError(
                f"T_max ({T_max}) must be greater than T_min ({T_min})."
            )
        E_current = self.get_stored_energy(state, T_ref=T_min)
        E_max = self._full_charge_capacity(T_max) * (T_max - T_min)
        # Same result as float(np.clip(x, 0.0, 1.0)), incl. NaN and -0.0
        return float(min(max(E_current / E_max, 0.0), 1.0))

    def _full_charge_capacity(self, T_max: float) -> float:
        """
        Heat capacity Σ ρ(T_max)·V_k·cp(T_max) of the tank at ``T_max`` [J/K].

        Cached for the most recent ``T_max`` (``get_soc`` is typically
        called with fixed limits every step). The fluid model is evaluated
        directly, not through :meth:`_fluid_state`, whose cache serves the
        temperature profile of the next step.
        """
        cached = self._soc_cache
        if cached is not None and cached[0] == T_max and cached[1] is self._fluid:
            return cached[2]
        rho = float(self._fluid.rho(T_max))
        cp = float(self._fluid.cp(T_max))
        capacity = float(np.add.reduce((rho * self._V_nodes) * cp, axis=None))
        self._soc_cache = (T_max, self._fluid, capacity)
        return capacity

    def max_stable_dt(self, m_dot_max: float) -> float:
        """
        Compute the largest timestep allowed by the advective CFL condition.

        The explicit solver additionally respects the stability limit of
        conduction, heat exchangers and the headspace coupling; with
        ``auto_substep=True`` (default) it sub-steps automatically, so this
        value is informational. The implicit solver has no such limit.

        Parameters
        ----------
        m_dot_max : float
            Maximum expected mass flow rate through a node [kg/s]: the flow
            of one loop or the net difference of several. For a port at
            mid-height whose flow splits up- and downward, the full port flow.

        Returns
        -------
        float
            Maximum stable timestep [s].
            Infinity if m_dot_max = 0.

        Notes
        -----
        CFL condition:

            CFL = v · Δt / Δz ≤ 1
            v = ṁ / (ρ · A)

        A safety factor of 0.9 is applied.
        """
        if m_dot_max <= 0.0:
            return float("inf")
        v = m_dot_max / (self.config.rho * self.A_cross)
        return 0.9 * self.dz / v

    def check_cfl(self, dt: float, m_dot_max: float) -> bool:
        """
        Check CFL stability condition.

        Parameters
        ----------
        dt : float
            Used timestep [s].
        m_dot_max : float
            Maximum mass flow rate [kg/s].

        Returns
        -------
        bool
            True if CFL <= 1 (numerically stable).
        """
        if m_dot_max <= 0.0:
            return True
        v = m_dot_max / (self.config.rho * self.A_cross)
        return (v * dt / self.dz) <= 1.0

    # ------------------------------------------------------------------
    # Core: timestep computation
    # ------------------------------------------------------------------

    def step(
        self,
        state: StorageState,
        dt: float,
        inputs: StorageInputs,
    ) -> StorageOutputs:
        """
        Perform one storage timestep over the external timestep ``dt``.

        For ``solver="explicit"`` with ``auto_substep=True`` (default), the
        step is automatically split into equal sub-steps whenever ``dt``
        would exceed the stability limit of the explicit scheme (advective
        CFL condition plus conduction, heat-exchanger and headspace coupling,
        see :meth:`_stability_numbers`); the returned state still advances by
        the full ``dt``. Outlet quantities (``port_temperatures``,
        ``hx_outlet_temperatures``) and ``Q_loss`` are returned as the mean
        over the sub-steps, which represents the external interval more
        faithfully than a single start-of-step evaluation. In all other cases
        (implicit solver, limit already satisfied, or ``auto_substep=False``)
        a single step is taken.

        ``step()`` reads only ``state``, ``dt``, ``inputs`` and the
        configuration and does not modify ``state``, so the same state can be
        stepped again (rollback, iterative coupling).

        See :meth:`_step_single` for the full description of the numerical
        scheme, parameters and outputs.

        Raises
        ------
        ValueError
            If ``dt`` is not positive and finite, the state does not match
            the storage, or an input is not finite or out of range.
        """
        self._validate_inputs(state, dt, inputs)
        cfg = self.config
        if not (cfg.solver == "explicit" and cfg.auto_substep):
            return self._step_single(state, dt, inputs)

        # The sub-step count keeps every sub-step within the stability limit;
        # _step_single need not check it again.
        n_sub = self._required_substeps(state, dt, inputs.ports, inputs.hx_ports)
        if n_sub <= 1:
            return self._step_single(state, dt, inputs, check_stability=False)

        dt_sub = dt / n_sub
        cur = state
        pt_sum: np.ndarray | None = None
        hx_sum: np.ndarray | None = None
        q_loss_sum = 0.0
        for _ in range(n_sub):
            out = self._step_single(cur, dt_sub, inputs, check_stability=False)
            cur = out.state
            pt = np.asarray(out.port_temperatures, dtype=float)
            pt_sum = pt if pt_sum is None else pt_sum + pt
            if out.hx_outlet_temperatures:
                hx = np.asarray(out.hx_outlet_temperatures, dtype=float)
                hx_sum = hx if hx_sum is None else hx_sum + hx
            q_loss_sum += out.Q_loss

        port_temperatures = (
            [float(x) for x in (pt_sum / n_sub)] if pt_sum is not None else []
        )
        hx_outlet_temperatures = (
            [float(x) for x in (hx_sum / n_sub)] if hx_sum is not None else []
        )
        # End time without the rounding of n_sub additions of dt_sub
        cur.time = state.time + dt
        return StorageOutputs(
            port_temperatures=port_temperatures,
            Q_loss=q_loss_sum / n_sub,
            state=cur,
            hx_outlet_temperatures=hx_outlet_temperatures,
            T_headspace=cur.T_headspace,
        )

    def _validate_inputs(
        self,
        state: StorageState,
        dt: float,
        inputs: StorageInputs,
    ) -> None:
        """Reject a timestep, state or boundary condition the model cannot use."""
        if not (dt > 0.0 and math.isfinite(dt)):
            raise ValueError(f"dt must be positive and finite, but is {dt}.")
        if state.temperatures.shape != (self.n,):
            raise ValueError(
                f"state.temperatures must have shape ({self.n},), "
                f"but has shape {state.temperatures.shape}."
            )
        isfinite = math.isfinite
        # NaN/inf propagate through the sum (inf - inf = NaN)
        if not isfinite(np.add.reduce(state.temperatures)):
            raise ValueError("state.temperatures must be finite.")
        if state.T_headspace is not None and not isfinite(state.T_headspace):
            raise ValueError(
                f"state.T_headspace must be finite, but is {state.T_headspace}."
            )
        for i, port in enumerate(inputs.ports):
            # One check per port in the common case: NaN/inf propagate
            # through the sum (inf - inf = NaN).
            m_dot = port.m_dot
            if isfinite(port.z + m_dot + (port.T_in if m_dot > 0.0 else 0.0)):
                continue
            if not (isfinite(port.z) and isfinite(m_dot)):
                raise ValueError(
                    f"Port {i} ({port.label!r}): z and m_dot must be finite, "
                    f"but are z={port.z}, m_dot={m_dot}."
                )
            raise ValueError(
                f"Port {i} ({port.label!r}): T_in of an inlet must be "
                f"finite, but is {port.T_in}."
            )
        for i, hx in enumerate(inputs.hx_ports):
            values = (hx.z, hx.H_hx, hx.UA, hx.m_dot_ext, hx.T_ext_in, hx.cp_ext)
            if not all(math.isfinite(v) for v in values):
                raise ValueError(
                    f"Heat exchanger {i} ({hx.label!r}): all values must be finite."
                )
            if hx.H_hx < 0.0 or hx.UA < 0.0 or hx.m_dot_ext < 0.0:
                raise ValueError(
                    f"Heat exchanger {i} ({hx.label!r}): H_hx, UA and m_dot_ext "
                    f"must be >= 0, but are {hx.H_hx}, {hx.UA}, {hx.m_dot_ext}."
                )
            if not hx.cp_ext > 0.0:
                raise ValueError(
                    f"Heat exchanger {i} ({hx.label!r}): cp_ext must be positive, "
                    f"but is {hx.cp_ext}."
                )
            if hx.flow_direction not in _HX_FLOW_DIRECTIONS:
                raise ValueError(
                    f"Heat exchanger {i} ({hx.label!r}): flow_direction must be "
                    f"'downward' or 'upward', but is {hx.flow_direction!r}."
                )
        if inputs.T_ambient is not None and not math.isfinite(inputs.T_ambient):
            raise ValueError(f"T_ambient must be finite, but is {inputs.T_ambient}.")
        if not self._position_warned:
            self._check_positions(inputs)

    def _check_positions(self, inputs: StorageInputs) -> None:
        """
        Warn once per storage about a port or heat exchanger outside the tank.

        The model assigns it to the nearest (top or bottom) node.
        """
        H = self._geom.height
        tol = 1e-6 * H   # rounding of heights computed by the caller
        for kind, items in (("Port", inputs.ports),
                            ("Heat exchanger", inputs.hx_ports)):
            for i, item in enumerate(items):
                if -tol <= item.z <= H + tol:
                    continue
                self._position_warned = True
                warnings.warn(
                    f"{kind} {i} ({item.label!r}) at z = {item.z:g} m is outside "
                    f"the storage (0 to {H:g} m) and acts on the nearest node. "
                    "Reported once per storage.",
                    RuntimeWarning,
                    stacklevel=4,
                )
                return

    def _required_substeps(
        self,
        state: StorageState,
        dt: float,
        ports: list,
        hx_ports: list | tuple = (),
    ) -> int:
        """
        Number of stable explicit sub-steps for external timestep ``dt``.

        The smallest ``n`` such that each sub-step ``dt/n`` keeps the Courant
        number at or below the safety margin 0.9 (also used by
        :meth:`max_stable_dt`) and the stability number of
        :meth:`_stability_numbers` at or below 1; 1 if a single step already
        does. Both numbers scale linearly with ``dt``.
        """
        T = state.temperatures
        S_list, F_list, _, _, port_nodes, _ = self._port_flows(ports)
        m_through = self._max_node_throughflow(S_list, F_list, port_nodes)
        fluid = self._fluid_state(T)
        K = self._conduction_coefficients(self._lambda_eff_at(T))
        headspace = self.config.headspace and state.T_headspace is not None
        cfl, number = self._stability_numbers(
            dt, m_through, fluid, K, hx_ports, headspace
        )
        n_sub = 1
        if cfl > _CFL_SAFETY:
            n_sub = int(np.ceil(cfl / _CFL_SAFETY))
        if number > _STABILITY_LIMIT * n_sub:
            n_sub = int(np.ceil(number / _STABILITY_LIMIT))
        return n_sub

    @staticmethod
    def _max_node_throughflow(
        S: list[float], F: list[float], port_nodes: list[int],
    ) -> float:
        """
        Largest mass flow leaving a single node [kg/s].

        A node loses fluid through its lower face (``F[i+1] > 0``), its upper
        face (``F[i] < 0``) and its outlets (``S[i] < 0``). Between ports this
        is the interface flow ``|F|``. At a port node the flow can split
        (inlet at mid-height feeding outlets above and below) or join (outlet
        at mid-height fed from both sides); the node then exchanges up to
        twice the largest interface flow.
        """
        m_max = max(map(abs, F))
        for i in port_nodes:
            upper, lower, s = F[i], F[i + 1], S[i]
            if upper < 0.0 < lower:          # split: leaves through both faces
                m_max = max(m_max, lower - upper - min(s, 0.0))
            elif s < 0.0 and lower < 0.0 < upper:   # join: leaves by the outlet
                m_max = max(m_max, -s)
        return m_max

    def _stability_numbers(
        self,
        dt: float,
        m_through: float,
        fluid: _FluidState,
        K: list[float],
        hx_ports: list | tuple,
        headspace: bool,
    ) -> tuple[float, float]:
        """
        Courant number and stability number of one explicit step ``dt``.

        The explicit update of node i keeps its old temperature with weight
        ``1 − dt·D_i/C_i``, where ``D_i`` sums the advective outflow
        ``cp·|F|``, the conductances ``K`` to both neighbours and the
        heat-exchanger and headspace conductances acting on the node. The
        step is stable and free of overshoot while that weight is >= 0.
        Returned are

        - the Courant number ``CFL = m_through · dt / (ρ_min · A_min · Δz)``
          with the largest flow through a node (:meth:`_max_node_throughflow`;
          conservative: smallest density and cross-section), and
        - ``CFL + dt · max_i (K_{i-1} + K_i + G_hx,i + G_hs,i) / C_i``.
        """
        cfl = 0.0
        if m_through > 0.0:
            rho_min = float(np.asarray(fluid.rho).min())
            cfl = (m_through / (rho_min * self.A_cross)) * dt / self.dz

        G = [k_above + k_below for k_above, k_below in zip([0.0, *K], [*K, 0.0])]
        for hx in hx_ports:
            for k, g in self._hx_conductances(hx):
                G[k] += g
        if headspace:
            G[0] += self.config.h_headspace_water * self._A_lid
        diffusion = max(g / C for g, C in zip(G, fluid.C_list))
        return cfl, cfl + dt * diffusion

    def _step_single(
        self,
        state: StorageState,
        dt: float,
        inputs: StorageInputs,
        check_stability: bool = True,
    ) -> StorageOutputs:
        """
        Perform one storage simulation timestep.

        This is the model core method, intended for direct coupling with a
        network simulation:

          1. Port flows, fluid properties, losses and source terms are
             evaluated from the current state.
          2. The energy balances of all nodes are integrated over ``dt``
             (explicit or implicit Euler, see ``StorageConfig.solver``),
             followed by the buoyancy correction.
          3. Outlet temperatures, heat-exchanger outlet temperatures, the
             heat loss and the new state (including headspace and loss-model
             state) are returned.

        Parameters
        ----------
        state : StorageState
            Current storage state (temperature profile + timestamp).
        dt : float
            Timestep size [s]. The explicit solver is stable only within the
            limit of :meth:`_stability_numbers`; :meth:`step` sub-steps.
        inputs : StorageInputs
            Boundary conditions for this timestep:
            mass flow rates and inlet temperatures of all loops.
        check_stability : bool, optional
            Warn if an explicit step exceeds the stability limit. ``False``
            when :meth:`step` has chosen the sub-step count. Default: True.

        Returns
        -------
        StorageOutputs
            Contains:
            - ``port_temperatures``: port temperatures [°C] (outlet
              temperature for outlet ports)
            - ``Q_loss``: wall heat loss [W]
            - ``state``: new storage state

        RuntimeWarning
            If the explicit stability limit is exceeded (numerically unstable).

        Notes
        -----
        **Outlet temperatures:** an outlet port returns the temperature at
        which the fluid leaves: the node temperature at the beginning of the
        step (explicit solver) or at its end (implicit solver, before the
        buoyancy correction), mixed with the fluid of an inlet at the same
        node (see :meth:`_port_temperatures`). The outputs therefore close
        the energy balance of the step (see :class:`StorageOutputs`).

        **Heat exchangers** are part of the implicit system with the implicit
        solver (no overshoot for any ``dt``); the explicit solver evaluates
        them at the start of each sub-step.

        **Mass balance:** Sum of all port ``m_dot`` values must be zero.
        An imbalance above 1e-6 of the largest port flow raises a
        ``RuntimeWarning`` the first time it occurs on this storage (later
        unbalanced steps are not reported); incorrect balance leads to
        physically inconsistent results.

        Examples
        --------
        Single timestep in simultaneous operation:

            >>> config = StorageConfig(volume=100.0, height=10.0)
            >>> storage = ThermalStorage1D(config)
            >>> state = storage.initialize(80.0)
            >>> inputs = StorageInputs.two_port(
            ...     m_dot_charge=5.0, T_charge_in=90.0,
            ...     m_dot_discharge=3.0, T_discharge_in=50.0,
            ...     height=config.height,
            ... )
            >>> out = storage.step(state, dt=60.0, inputs=inputs)
            >>> new_state = out.state  # pass to next step

        Time loop for co-simulation (``get_network_inputs`` and
        ``send_to_network`` stand for the network side)::

            state = storage.initialize(70.0)
            for t in range(0, 3600, 60):
                inputs = get_network_inputs(t)        # from network solver
                outputs = storage.step(state, dt=60.0, inputs=inputs)
                state = outputs.state
                send_to_network(outputs)              # to network solver
        """
        cfg = self.config
        T = state.temperatures.copy()
        n = self.n

        # --- Port-based mass flows and source terms ---
        S_list, F_list, T_src_nodes, port_weights, port_nodes, S_in = (
            self._port_flows(inputs.ports)
        )
        T_list = T.tolist()

        # --- Temperature-dependent fluid properties for this timestep ---
        # Local heat capacity per node [J/K] and representative cp for the
        # advection term (profile mean); shared with get_stored_energy().
        fluid = self._fluid_state(T, T_list)
        cp_mean = fluid.cp_mean

        # Thermal conductivity at profile mean; effective coefficients.
        # Note: lambda_fluid is evaluated at the mean profile temperature (approx.),
        # not node-wise. Over a typical 20-90 °C TES operating range the error is
        # usually < 10 %; for strongly temperature-dependent fluids consider
        # node-wise evaluation. The advection cp above is treated the same way.
        K_cond_iface_T = self._conduction_coefficients(self._lambda_eff_at(T))

        # --- Mass-balance sanity check ---
        # A fixed-volume tank requires sum(port.m_dot) == 0 (incompressibility);
        # see StorageInputs docstring. A persistent imbalance is not physically
        # meaningful for this model and causes a silent volume/temperature drift,
        # so warn rather than silently accepting it. Once per storage: with
        # measured or synthetic boundary conditions the imbalance usually
        # persists, and a warning per step would flood the output.
        if inputs.ports and not self._mass_balance_warned:
            m_dots = [p.m_dot for p in inputs.ports]
            m_dot_sum = sum(m_dots)
            m_dot_max = max(map(abs, m_dots))
            if m_dot_max > 0.0 and abs(m_dot_sum) / m_dot_max > 1e-6:
                self._mass_balance_warned = True
                warnings.warn(
                    f"Port mass flows are not balanced (Σṁ = {m_dot_sum:.4g} kg/s, "
                    f"max |ṁ| = {m_dot_max:.4g} kg/s, t = {state.time:g} s). "
                    "For a fixed-volume tank this should be ≈0; an unbalanced "
                    "flow causes a physically inconsistent volume drift and "
                    "temperature bias over time. Reported once per storage; "
                    "later unbalanced steps are not reported.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        headspace = cfg.headspace and state.T_headspace is not None

        # --- Stability check (explicit solver) ---
        if cfg.solver == "explicit" and check_stability:
            m_through = self._max_node_throughflow(S_list, F_list, port_nodes)
            cfl, number = self._stability_numbers(
                dt, m_through, fluid, K_cond_iface_T, inputs.hx_ports, headspace
            )
            if number > _STABILITY_LIMIT:
                warnings.warn(
                    f"Explicit stability limit violated (CFL = {cfl:.2f}, "
                    f"CFL + conduction/heat-exchanger number = {number:.2f} > 1). "
                    f"dt={dt} s. Solution may be numerically unstable; use "
                    "auto_substep=True or solver='implicit'.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # --- Boundary conditions of this step ---
        loss_model = (
            self._loss_model if inputs.T_ambient is None
            else self._loss_model.with_air_temperature(inputs.T_ambient)
        )
        loss_state = state.loss_state
        if self._loss_kind == "stateful" and loss_state is None:
            loss_state = loss_model.initial_state(n)

        # --- Headspace heat exchange (if enabled) ---
        # Integrated exactly over dt for the start-of-step top temperature;
        # the step-mean heat flow enters the top node.
        Q_hs: float | None = None
        T_hs_new = state.T_headspace
        if headspace:
            Q_hs, T_hs_new = self._compute_headspace_exchange(
                cast(float, state.T_headspace), T_list[0], dt,
                self._roof_temperature(inputs, loss_model),
            )

        # --- Heat losses at T_old (explicitly linearized) ---
        Q_loss_nodes = self._compute_losses(T, loss_model, loss_state)

        hx_outlet_temperatures: list = []
        if cfg.solver == "implicit":
            # --- Fully implicit Euler step (TDMA), optional deferred TVD ---
            tvd_flux = None
            if cfg.advection_scheme == "tvd" and n >= 3:
                tvd_flux = tvd_fluxes(
                    T_list, F_list[1:-1], cp_mean, dt, self._tvd_denominator
                )
            Q_src: list[float] | None = None
            if Q_hs is not None:
                Q_src = [0.0] * n
                Q_src[0] += Q_hs   # top node receives headspace heat
            args = (
                T_list, dt, F_list, S_list, T_src_nodes, port_nodes,
                fluid.C_list, K_cond_iface_T, cp_mean,
                self._node_list(Q_loss_nodes), Q_src, tvd_flux,
            )
            if any(hx.m_dot_ext * hx.cp_ext > 0.0 for hx in inputs.hx_ports):
                T_new, hx_outlet_temperatures = self._step_implicit_hx(
                    *args, hx_ports=inputs.hx_ports
                )
            else:
                T_new = self._step_implicit(*args)
                hx_outlet_temperatures = [float(hx.T_ext_in) for hx in inputs.hx_ports]
            # Outflow leaves at the new temperature (implicit outlet term)
            T_out = T_new
        else:
            # --- Heat-exchanger source terms (epsilon-NTU, explicit) ---
            # None stands for all-zero terms (no HX port, no headspace).
            Q_hx_nodes: np.ndarray | None = None
            if inputs.hx_ports:
                Q_hx_nodes, hx_outlet_temperatures = self._compute_hx_source_terms(
                    T, inputs.hx_ports
                )
            if Q_hs is not None:
                if Q_hx_nodes is None:
                    Q_hx_nodes = np.zeros(n)
                Q_hx_nodes[0] += Q_hs   # top node receives headspace heat

            F = np.array(F_list)
            S = np.array(S_list)
            T_src = self._dense_T_src(T_src_nodes)
            C_nodes = fluid.C_array

            # --- Compute temperature-rate terms ---
            dT_dt = np.zeros(n)

            # 1) Advective heat transport with variable port flow
            dT_dt += self._compute_advection_ports(
                T, F, S, T_src, cp=cp_mean, dt=dt
            ) / C_nodes

            # 2) Conductive heat transport
            dT_dt += self._compute_conduction(
                T, K_cond_iface=np.array(K_cond_iface_T)
            ) / C_nodes

            # 3) Heat losses to ambient
            dT_dt += Q_loss_nodes / C_nodes

            # 4) Heat exchangers (epsilon-NTU, explicit) and headspace
            if Q_hx_nodes is not None:
                dT_dt += Q_hx_nodes / C_nodes

            # --- Explicit Euler integration ---
            T_new = (T + dt * dT_dt).tolist()
            # Outflow leaves at the start-of-step temperature
            T_out = T_list

        # --- Port temperatures (outlets: temperature the outflow leaves at) ---
        port_temperatures = self._port_temperatures(
            inputs.ports, port_weights, S_list, S_in, T_src_nodes, T_list, T_out
        )

        # --- Buoyancy correction: convective adjustment ---
        if self.config.buoyancy:
            T_new = convective_adjustment(T_new, self._m_nodes_list)

        # --- Loss-model state at the end of the step ---
        new_loss_state = state.loss_state
        if self._loss_kind == "stateful":
            advance: Callable[..., np.ndarray | None] = loss_model.advance
            new_loss_state = advance(T, self.A_wall, self._z_nodes, dt, loss_state)
        elif self._loss_kind == "legacy":
            loss_model.advance(T, self.A_wall, self._z_nodes, dt)

        # Reported loss: the loss applied in this step
        Q_loss = float(-np.add.reduce(Q_loss_nodes, axis=None))   # == -np.sum()
        new_state = StorageState(
            temperatures=np.fromiter(T_new, dtype=float, count=n),
            time=state.time + dt,
            T_headspace=T_hs_new,
            loss_state=new_loss_state,
        )

        return StorageOutputs(
            port_temperatures=port_temperatures,
            Q_loss=Q_loss,
            state=new_state,
            hx_outlet_temperatures=hx_outlet_temperatures,
            T_headspace=T_hs_new,
        )

    def _lambda_eff_at(self, T: np.ndarray) -> float:
        """Effective conductivity λ(T_mean) · lambda_eff_factor [W/(m·K)]."""
        T_mean = float(np.add.reduce(T, axis=None)) / T.size   # == T.mean()
        return float(self._fluid.lambda_fluid(T_mean)) * self.config.lambda_eff_factor

    def _port_temperatures(
        self,
        ports: list,
        port_weights: list,
        S: list[float],
        S_in: dict[int, float],
        T_src: dict[int, float],
        T_start: list[float],
        T_out: list[float],
    ) -> list[float]:
        """
        Temperature of every port [°C] (see :class:`StorageOutputs`).

        Outlet ports (``m_dot < 0``) return the temperature at which their
        fluid leaves: the node temperature ``T_out`` of the solver's outflow
        term, weighted over the diffusor nodes. Where inflow enters the same
        node, the model passes it on to the outflow first (as in a hydraulic
        header): with ``S_in`` the inflow and ``S`` the net flow of the node,
        the outflow ``S_in − S`` leaves at

            T_src                                   if S >= 0
            (S_in·T_src − S·T_out) / (S_in − S)     if S < 0

        which is the temperature at which the energy balance of the node
        removes it. Inlet and inactive ports return the node temperature at
        the start of the step, ``T_start``. Summed sequentially on purpose:
        Python >= 3.12 sum() compensates float rounding, which would change
        multi-node results.
        """
        temperatures = []
        for port, weights in zip(ports, port_weights):
            T_port = 0.0
            if port.m_dot < 0.0:
                for k, w in weights:
                    s_in = S_in.get(k)
                    if s_in is None:
                        T_k = T_out[k]
                    else:
                        s = S[k]
                        if s >= 0.0:
                            T_k = T_src[k]
                        else:
                            T_k = (s_in * T_src[k] - s * T_out[k]) / (s_in - s)
                    T_port += w * T_k
            else:
                for k, w in weights:
                    T_port += w * T_start[k]
            temperatures.append(T_port)
        return temperatures

    def _fluid_state(
        self,
        T: np.ndarray,
        T_list: list[float] | None = None,
    ) -> _FluidState:
        """
        Fluid properties at the temperature profile ``T``.

        Node heat capacities ``rho(T)·V·cp(T)``, the profile-mean cp and the
        densities, computed as in the array formulation
        (``C = rho_T * V * cp_T``, ``np.mean(cp_T)``). The fluid model is
        evaluated once per temperature profile: the result for the most
        recent float64 profile is kept, so ``get_soc()``/``get_stored_energy()``
        on a new state and the following ``step()`` from it share one
        evaluation, and temperature-independent properties (scalar
        ``rho``/``cp``, e.g. :class:`ConstantFluidProperties`) are reused as
        long as their values do not change. :class:`WaterProperties` on grids
        of up to ``_SCALAR_FLUID_MAX_NODES`` nodes is evaluated on Python
        floats (bit-identical, see ``WaterProperties._rho_cp_list``).

        Parameters
        ----------
        T : numpy.ndarray
            Node temperatures [°C].
        T_list : list[float], optional
            ``T.tolist()``, if already available.
        """
        fluid = self._fluid
        cacheable = T.dtype == np.float64
        if cacheable:
            key = T.tobytes()
            cached = self._fluid_cache
            if cached is not None and cached[0] == key and cached[1] is fluid:
                return cached[2]

        n = self.n
        state: _FluidState
        if type(fluid) is WaterProperties and n <= _SCALAR_FLUID_MAX_NODES:
            rho, cp = fluid._rho_cp_list(T.tolist() if T_list is None else T_list)
            C_list = [(r * V) * c for r, V, c in zip(rho, self._V_nodes_list, cp)]
            cp_mean = float(np.add.reduce(np.array(cp), axis=None)) / n  # == np.mean
            state = _FluidState(C_list, cp_mean, rho)
        else:
            rho_T = np.asarray(fluid.rho(T), dtype=float)
            cp_T = np.asarray(fluid.cp(T), dtype=float)
            if rho_T.ndim == 0 and cp_T.ndim == 0:
                # Temperature-independent values: the result depends on them only
                values = (float(rho_T), float(cp_T))
                const = self._fluid_const_cache
                if const is not None and const[0] == values and const[1] is fluid:
                    state = const[2]
                else:
                    state = self._fluid_state_from_arrays(
                        np.full(n, values[0]), np.full(n, values[1])
                    )
                    self._fluid_const_cache = (values, fluid, state)
            else:
                if rho_T.ndim == 0:
                    rho_T = np.full(n, float(rho_T))
                if cp_T.ndim == 0:
                    cp_T = np.full(n, float(cp_T))
                state = self._fluid_state_from_arrays(rho_T, cp_T)

        if cacheable:
            self._fluid_cache = (key, fluid, state)
        return state

    def _fluid_state_from_arrays(
        self, rho_T: np.ndarray, cp_T: np.ndarray,
    ) -> _FluidState:
        """:class:`_FluidState` from density and cp arrays."""
        C_nodes = rho_T * self._V_nodes * cp_T
        cp_mean = float(np.add.reduce(cp_T, axis=None)) / cp_T.size  # == np.mean
        return _FluidState(C_nodes.tolist(), cp_mean, rho_T, C_nodes)

    def _conduction_coefficients(self, lambda_eff: float) -> list[float]:
        """
        Conductances ``λ_eff · A_iface / Δz`` [W/K] of the internal interfaces.

        Reused while ``λ_eff`` does not change (constant fluid properties).
        """
        if lambda_eff != self._K_cond_cache[0]:
            dz = self.dz
            self._K_cond_cache = (
                lambda_eff, [lambda_eff * A / dz for A in self._A_iface_list],
            )
        return self._K_cond_cache[1]

    def _node_list(self, values) -> list[float]:
        """Per-node values (array-like, broadcastable to n) as a list."""
        arr = np.asarray(values)
        if arr.shape != (self.n,):
            arr = np.broadcast_to(arr, (self.n,))
        return arr.tolist()

    # ------------------------------------------------------------------
    # Implicit solver (TDMA)
    # ------------------------------------------------------------------

    def _step_implicit(
        self,
        T: list[float],
        dt: float,
        F: list[float],
        S: list[float],
        T_src: dict[int, float],
        port_nodes: list[int],
        C_nodes: list[float],
        K_cond_iface: list[float],
        cp: float,
        Q_loss_nodes: list[float],
        Q_hx_nodes: list[float] | None = None,
        tvd_flux: list[float] | None = None,
    ) -> list[float]:
        """
        Fully implicit Euler step with upwind advection (TDMA), optional
        deferred TVD anti-diffusion correction.

        Advection and conduction are evaluated at new time t+dt
        (unconditionally stable, no CFL restriction). Heat losses and the
        headspace heat are explicit (semi-implicit): they use T_old as
        operating point and contribute only to the right-hand side; heat
        exchangers are implicit, see :meth:`_step_implicit_hx`. This yields
        the tridiagonal linear system

            A · T_new = b

        with tridiagonal structure, solved efficiently by the
        Thomas algorithm (TDMA) in O(N).

        TVD correction is applied as a **deferred explicit source term**
        added to the right-hand side. Computed by the caller from T_old
        (interface fluxes ``tvd_flux``, see :meth:`_compute_tvd_correction_ports`
        for the scheme and :func:`._kernels.tvd_fluxes`), it carries the
        usual `(1 − CFL)` weighting — so when the user picks a timestep so
        large that CFL ≥ 1 at all faces, the correction vanishes and the
        scheme degenerates to pure implicit upwind (unconditionally stable).
        At moderate CFL the correction reduces the upwind smearing of
        thermocline fronts.

        All vectors are lists of Python floats (see :mod:`._kernels` for
        why); assembly and solution run in :func:`._kernels.implicit_solve`,
        which accumulates the coefficients in the order of the former array
        formulation, so the result is bit-identical to it.

        Parameters
        ----------
        T : list[float]
            Temperature profile at current time [°C], length n.
        dt : float
            Timestep size [s].
        F : list[float]
            Inter-node flow vector [kg/s], length n+1 (see
            :meth:`_port_flows`); only the internal faces F[1..n-1] are used.
        S : list[float]
            Net source term per node [kg/s], length n.
        T_src : dict[int, float]
            Mass-flow-weighted inlet temperature of the nodes with inflow [°C].
        port_nodes : list[int]
            Nodes connected to a port (``S`` is zero elsewhere).
        C_nodes : list[float]
            Thermal node capacity [J/K], length n.
        K_cond_iface : list[float]
            Conduction coefficient at each internal interface [W/K],
            length n-1. K_cond_iface[k] lies between nodes k and k+1.
        cp : float
            Representative cp value for advection term [J/(kg·K)].
        Q_loss_nodes : list[float]
            Wall heat flow per node at T_old [W] (loss model), added to the
            right-hand side (explicitly linearized).
        Q_hx_nodes : list[float], optional
            Explicit heat sources per node [W] (headspace), length n.
            Added to right-hand side. Default: None (= 0). Heat exchangers
            are implicit, see :meth:`_step_implicit_hx`.
        tvd_flux : list[float], optional
            Deferred TVD anti-diffusive heat flux across each internal
            interface [W], length n-1, positive downward. Caller computes it
            from T_old (matching the explicit-path convention) and passes it
            in when ``advection_scheme == "tvd"``.
            Default: None (= 0, pure implicit upwind).

        Returns
        -------
        list[float]
            Temperature profile at t+dt [°C], length n.
        """
        # Diagonals: d[i]*T_new[i] + a[i]*T_new[i-1] + c[i]*T_new[i+1] = b[i]
        #
        #   time derivative   d += C/dt,               b += C/dt · T_old
        #   losses/headspace  b += Q_loss + Q_hs       (explicitly linearized)
        #   deferred TVD      b += Q_tvd               (conservative -> energy-
        #                                              neutral correction)
        #   conduction        interface k (nodes k, k+1):
        #                     d[k] += K, c[k] -= K, d[k+1] += K, a[k+1] -= K
        #   advection         interface k, F_val = F[k+1]·cp, implicit upwind:
        #                     downward (>= 0): d[k] += F_val, a[k+1] -= F_val
        #                     upward   (< 0):  c[k] += F_val, d[k+1] -= F_val
        #   ports             inlet  (S > 0): b += cp·S·T_src (known inlet T)
        #                     outlet (S < 0): d -= cp·S (leaves at T_new)
        return implicit_solve(
            T, dt, F[1:-1], S, T_src, port_nodes, C_nodes, K_cond_iface, cp,
            Q_loss_nodes, Q_hx_nodes, tvd_flux,
        )

    def _step_implicit_hx(
        self,
        T: list[float],
        dt: float,
        F: list[float],
        S: list[float],
        T_src: dict[int, float],
        port_nodes: list[int],
        C_nodes: list[float],
        K_cond_iface: list[float],
        cp: float,
        Q_loss_nodes: list[float],
        Q_src: list[float] | None,
        tvd_flux: list[float] | None,
        *,
        hx_ports: list,
    ) -> tuple[list[float], list[float]]:
        """
        Implicit Euler step with the heat exchangers in the implicit system.

        The ε-NTU heat flow of a heat exchanger is linear in the storage
        temperatures, so it is evaluated at ``T_new`` like advection and
        conduction: the storage can approach but never pass the external
        inlet temperature, for any ``dt``. The couplings reach across the
        HX zone, outside the tridiagonal band, so the system of
        :meth:`_step_implicit` (same arguments) is extended and solved as a
        dense system:

        - lumped: ``Q_k = w_k·ε·C_ext·(T_ext_in − Σ_j w_j·T_j)``
          (rank-one coupling of the zone nodes),
        - segmented: with the zone nodes ``k_0, k_1, ...`` in flow
          direction and ``a = 1 − ε_s``, the external fluid enters node
          ``k_m`` at ``a^m·T_ext_in + Σ_{l<m} ε_s·a^{m−1−l}·T_{k_l}`` and
          ``Q_{k_m} = ε_s·C_ext·(T_ext,m − T_{k_m})``.

        Returns the new temperatures (before the buoyancy correction) and
        the external outlet temperature of every HX port, evaluated at the
        new temperatures (consistent with the transferred heat).
        """
        a, d, c, b = implicit_coefficients(
            T, dt, F[1:-1], S, T_src, port_nodes, C_nodes, K_cond_iface, cp,
            Q_loss_nodes, Q_src, tvd_flux,
        )
        n = self.n
        M = np.zeros((n, n))
        idx = np.arange(n)
        M[idx, idx] = d
        M[idx[1:], idx[:-1]] = a[1:]
        M[idx[:-1], idx[1:]] = c[:-1]
        rhs = np.array(b)

        for hx in hx_ports:
            C_ext = hx.m_dot_ext * hx.cp_ext
            if C_ext <= 0.0:
                continue
            weights = self._get_hx_weights(hx)
            if hx.segmented:
                nodes = self._hx_flow_order(hx, weights)
                eps = 1.0 - math.exp(-(hx.UA / len(nodes)) / C_ext)
                g = eps * C_ext
                keep = 1.0 - eps
                for m, k in enumerate(nodes):
                    M[k, k] += g
                    rhs[k] += g * keep ** m * hx.T_ext_in
                    for l_, k_l in enumerate(nodes[:m]):
                        M[k, k_l] -= g * eps * keep ** (m - 1 - l_)
            else:
                eps = 1.0 - math.exp(-hx.UA / C_ext)
                g = eps * C_ext
                for k, w_k in weights:
                    rhs[k] += g * w_k * hx.T_ext_in
                    for j, w_j in weights:
                        M[k, j] += g * w_k * w_j

        T_new = np.linalg.solve(M, rhs)
        _, hx_outlet_temperatures = self._compute_hx_source_terms(T_new, hx_ports)
        return T_new.tolist(), hx_outlet_temperatures

    @staticmethod
    def _solve_tdma(
        a: np.ndarray,
        d: np.ndarray,
        c: np.ndarray,
        b: np.ndarray,
    ) -> np.ndarray:
        """
        Solve a tridiagonal linear system A·x = b (Thomas algorithm).

        Runtime O(N), low memory overhead, numerically stable for
        diagonally dominant systems. Wrapper around
        :func:`._kernels.solve_tdma`.

        Parameters
        ----------
        a : np.ndarray
            Lower diagonal (coefficient of x[i-1] in equation i).
            a[0] is not used.
        d : np.ndarray
            Main diagonal (coefficient of x[i] in equation i).
        c : np.ndarray
            Upper diagonal (coefficient of x[i+1] in equation i).
            c[-1] is not used.
        b : np.ndarray
            Right-hand side.

        Returns
        -------
        np.ndarray
            Solution vector x.
        """
        return np.array(solve_tdma(
            *(np.asarray(v, dtype=float).tolist() for v in (a, d, c, b))
        ))

    # ------------------------------------------------------------------
    # Private helper methods for heat-transport terms
    # ------------------------------------------------------------------

    @staticmethod
    def _van_leer(r: np.ndarray) -> np.ndarray:
        """
        van Leer flux limiter φ(r) = (r + |r|) / (1 + |r|).

        Properties:
        - φ(r) = 0 for r <= 0 (non-monotone regions, no anti-diffusion)
        - φ(1) = 1             (1st/2nd order transition at r = 1)
        - φ(r) → 2 for r → ∞  (second order in smooth regions)
        - Continuous and differentiable -> smoother than minmod or superbee
        """
        abs_r = np.abs(r)
        return (r + abs_r) / (1.0 + abs_r)

    @staticmethod
    def _convective_adjustment(
        T: np.ndarray,
        m_nodes: np.ndarray,
    ) -> np.ndarray:
        """
        Convective adjustment: remove unstable temperature inversions.

        In a thermal storage, a colder (denser) layer cannot persist above
        a warmer (lighter) layer. Buoyancy forces enforce immediate mixing.
        This matches buoyancy correction in FreeTTES and in ocean models
        (convective adjustment).

        Algorithm (stack-based, O(N)):
            Process nodes from top (index 0) to bottom (index N-1).
            Build a stack of "mixing zones":
                - New node i first becomes its own zone.
                - While last stack zone is colder than zone i:
                  -> merge (unstable stratification -> immediate mixing)
            Write back averaged temperatures for each zone.

        Zones mix with the reference node masses, so ``Σ m·T`` is conserved
        exactly; for constant fluid properties this is the stored energy. With
        temperature-dependent properties the stored energy changes slightly
        (second order in the removed inversion). The method is O(N), because
        each node is pushed to the stack at most once and popped at most once.
        It runs on Python floats (:func:`._kernels.convective_adjustment`).

        Parameters
        ----------
        T : np.ndarray
            Temperature profile before correction, shape (n,).
            Index 0 = top (hot), index n-1 = bottom (cold).
        m_nodes : np.ndarray
            Mass of each node [kg], shape (n). Equal for cylinder geometry;
            node-specific for truncated cone (PTES).

        Returns
        -------
        np.ndarray
            Corrected temperature profile, stable everywhere (T[i] ≥ T[i+1]).
        """
        return np.array(convective_adjustment(
            np.asarray(T, dtype=float).tolist(),
            np.asarray(m_nodes, dtype=float).tolist(),
        ))

    # ------------------------------------------------------------------
    # Port helper methods
    # ------------------------------------------------------------------

    def _port_weights(self, port) -> list[tuple[int, float]]:
        """
        ``(node_index, weight)`` pairs of one port (see :class:`DiffusorModel`).

        The built-in :class:`PointDiffusor` and :class:`UniformDiffusor`
        map a port by its height alone, so their result is cached per
        height (and zone width); any other diffusor model is queried on
        every call, since it may depend on further port attributes.
        """
        diffusor = self._diffusor
        cls = type(diffusor)
        if cls is PointDiffusor:
            key: object = port.z
        elif cls is UniformDiffusor:
            key = (port.z, cast(UniformDiffusor, diffusor).H_zone)
        else:
            return diffusor.node_weights(port, self._z_nodes)
        cache = self._port_weight_cache
        weights = cache.get(key)
        if weights is None:
            if len(cache) >= 256:   # bound memory for continuously varying z
                cache.clear()
            weights = cache[key] = diffusor.node_weights(port, self._z_nodes)
        return weights

    def _port_flows(self, ports: list) -> tuple:
        """
        Port mass flows mapped to the grid, as Python floats.

        Single pass over all ports that yields everything the solver needs
        per step; the arithmetic (and its order) is that of
        :meth:`_compute_source_terms` and :meth:`_compute_inter_node_fluxes`,
        so the values are bit-identical to theirs.

        Returns
        -------
        S : list[float]
            Net source term per node [kg/s], length n.
        F : list[float]
            Inter-node flow [kg/s], length n+1, ``F[0] = 0``,
            ``F[j] = S[0] + ... + S[j-1]`` (summed sequentially like
            ``np.cumsum``).
        T_src : dict[int, float]
            Mass-flow-weighted inlet temperature [°C] of every node with
            inflow; nodes without inflow are absent (value 0).
        weights : list[list[tuple[int, float]]]
            ``(node, weight)`` pairs of each port, in port order.
        nodes : list[int]
            Nodes connected to at least one port (each once); ``S`` is zero
            at all other nodes.
        S_in : dict[int, float]
            Inflow [kg/s] (sum of the positive port contributions) of every
            node with inflow; the keys are those of ``T_src``.
        """
        S = [0.0] * self.n
        S_pos: dict[int, float] = {}
        T_src_weighted: dict[int, float] = {}
        weights = []
        nodes: dict[int, None] = {}
        for port in ports:
            port_weights = self._port_weights(port)
            weights.append(port_weights)
            m_dot = port.m_dot
            for k, w in port_weights:
                nodes[k] = None
                # Products keep the operand types' semantics (e.g. float32
                # inputs); float() mirrors adding them into a float64 array.
                m_part = m_dot * w
                m_part_f = float(m_part)
                S[k] += m_part_f
                if m_part > 0.0:
                    S_pos[k] = S_pos.get(k, 0.0) + m_part_f
                    T_src_weighted[k] = (
                        T_src_weighted.get(k, 0.0) + float(m_part * port.T_in)
                    )
        T_src = {
            k: T_src_weighted[k] / max(s_pos, 1e-30)
            for k, s_pos in S_pos.items()
            if s_pos > 0.0
        }
        F = [0.0, *accumulate(S)]
        return S, F, T_src, weights, list(nodes), S_pos

    def _dense_T_src(self, T_src: dict) -> np.ndarray:
        """Inlet temperatures from :meth:`_port_flows` as a length-n array."""
        arr = np.zeros(self.n)
        for k, value in T_src.items():
            arr[k] = value
        return arr

    def _compute_inter_node_fluxes(self, ports: list) -> np.ndarray:
        """
        Compute inter-node mass-flow vector F [kg/s].

        F[j] (j = 0..N) is net mass flow between nodes j-1 and j,
        positive downward. At tank boundaries F[0] = F[N] = 0.

        Flow is computed as cumulative sum of source terms from top:

            F[0] = 0
            F[j] = F[j-1] + S[j-1] with S[i] = net inlet at node i

        Parameters
        ----------
        ports : list[Port]
            List of active ports.

        Returns
        -------
        np.ndarray
            Flow vector, shape (n_nodes + 1,).
        """
        return np.array(self._port_flows(ports)[1])

    def _compute_source_terms(self, ports: list) -> tuple:
        """
        Compute source term S and mass-flow-weighted
        inlet temperature T_src per node.

        Parameters
        ----------
        ports : list[Port]
            List of active ports.

        Returns
        -------
        S : np.ndarray
            Net source term per node [kg/s], shape (n_nodes,).
            Positive = inlet, negative = outlet.
        T_src : np.ndarray
            Mass-flow-weighted inlet temperature per node [°C],
            shape (n_nodes,). Relevant only for nodes with active inlet.
        """
        S, _, T_src, _, _, _ = self._port_flows(ports)
        return np.array(S), self._dense_T_src(T_src)

    def _compute_advection_ports(
        self,
        T: np.ndarray,
        F: np.ndarray,
        S: np.ndarray,
        T_src: np.ndarray,
        cp: float,
        dt: float | None = None,
    ) -> np.ndarray:
        """
        Compute advective heat flow with variable port flow field.

        Instead of a uniform net mass-flow scalar, the spatially varying
        inter-node flow F[j] is used. This allows arbitrarily positioned
        ports at different heights.

        Physical model
        --------------
        For node i:

            Q_adv[i] = cp · (Q_face[i] − Q_face[i+1]) + Q_port[i]

        with:
            Q_face[j] = F[j] · T_upwind[j]

            T_upwind[j] = T[j-1]  if F[j] ≥ 0 (downward, upwind from above)
                        = T[j]   if F[j] < 0 (upward, upwind from below)

            Q_port[i] = max(S[i], 0) · T_src[i]   (inlet energy)
                      + min(S[i], 0) · T[i]         (outlet energy with local T)

        Boundary conditions: F[0] = F[N] = 0 -> no interface flows
        at tank boundaries.

        Parameters
        ----------
        T : np.ndarray
            Current temperature profile [°C], shape (n_nodes,).
        F : np.ndarray
            Inter-node flow vector [kg/s], shape (n_nodes+1).
            F[0] = F[N] = 0.
        S : np.ndarray
            Source term per node [kg/s], shape (n_nodes,).
        T_src : np.ndarray
            Inlet temperature per node [°C], shape (n_nodes,).
        cp : float
            Specific heat capacity [J/(kg·K)].
        dt : float, optional
            Timestep size [s]. Required for TVD correction.

        Returns
        -------
        np.ndarray
            Advective heat flow per node [W], shape (n_nodes,).
        """
        n = self.n

        # --- Upwind interface fluxes at internal faces j=1..N-1 ---
        F_int = F[1:-1]   # flow at interfaces k=0..N-2 (between nodes k and k+1)
        Q_face = np.zeros(n + 1)
        Q_face[1:-1] = cp * np.where(
            F_int >= 0.0,
            F_int * T[:-1],    # downward: upwind temperature from above (node k)
            F_int * T[1:],     # upward: upwind temperature from below (node k+1)
        )

        # --- Net advective heat flow from interface balance ---
        Q_adv = Q_face[:-1] - Q_face[1:]

        # --- Port source-term energy ---
        # Inlet: fluid enters with T_src, adds energy S_pos·cp·T_src
        # Outlet: fluid leaves with local node temperature T[i]
        Q_port = cp * (np.maximum(S, 0.0) * T_src + np.minimum(S, 0.0) * T)

        Q_total = Q_adv + Q_port

        # --- TVD anti-diffusion correction ---
        if self.config.advection_scheme == "tvd" and dt is not None and n >= 3:
            Q_total += self._compute_tvd_correction_ports(T, F_int, cp, dt)

        return Q_total

    def _compute_tvd_correction_ports(
        self,
        T: np.ndarray,
        F_int: np.ndarray,
        cp: float,
        dt: float,
    ) -> np.ndarray:
        """
        TVD anti-diffusion correction (van Leer limiter) for variable flow.

        The correction is computed per interface. At each interface k
        (between nodes k and k+1), the anti-diffusive flux is determined
        in flow direction and distributed conservatively to neighboring nodes.

        Parameters
        ----------
        T : np.ndarray
            Temperature profile [°C].
        F_int : np.ndarray
            Flows at internal interfaces [kg/s], shape (n_nodes-1,).
        cp : float
            Specific heat capacity [J/(kg·K)].
        dt : float
            Timestep size [s].

        Returns
        -------
        np.ndarray
            Additive TVD heat-flow correction [W], shape (n_nodes,).

        Notes
        -----
        With ``F_k`` the interface flow, ``ΔT_k = T[k+1] − T[k]`` and the
        Courant number ``cfl_k = min(|F_k|·dt / (ρ·A_iface[k]·Δz), 1)``:

            downward (F_k ≥ 0):  r = ΔT_{k-1} / ΔT_k
                corr = ½·F_k·cp·(1 − cfl_k)·φ(r)·ΔT_k,
                Q[k] −= corr, Q[k+1] += corr
            upward (F_k < 0):    r = ΔT_{k+1} / ΔT_k
                corr = ½·|F_k|·cp·(1 − cfl_k)·φ(r)·(−ΔT_k),
                Q[k] += corr, Q[k+1] −= corr

        with the van Leer limiter φ (:meth:`_van_leer`), zero upwind gradient
        at the tank boundaries and ``±1e-12`` K added to the denominator of r.
        Interfaces with ``|F_k| < 1e-30`` get no correction. The loop runs on
        Python floats (:func:`._kernels.tvd_correction`).
        """
        return np.array(tvd_correction(
            T.tolist(), F_int.tolist(), cp, dt, self._tvd_denominator,
        ))

    def _compute_conduction(
        self,
        T: np.ndarray,
        K_cond_iface: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute conductive heat flow between neighboring nodes [W].

        Uses a second-order central-difference scheme with
        node-specific conduction coefficients (supports variable
        cross-sections). Boundary conditions are adiabatic.

        Parameters
        ----------
        T : numpy.ndarray
            Current temperature profile [°C].

        Returns
        -------
        numpy.ndarray
            Conductive heat flow per node [W], shape (n_nodes,).

        Notes
        -----
        For node i:

            Q_cond,i = K_iface[i-1] · (T_{i-1} - T_i)   (flow from above)
                     + K_iface[i]   · (T_{i+1} - T_i)   (flow from below)

        K_iface[k] = λ_eff · A_iface[k] / Δz is the thermal conductance at the
        interface between nodes k and k+1.
        Boundary nodes have only one neighbor (adiabatic boundaries).
        """
        Q = np.zeros(self.n)
        K = K_cond_iface if K_cond_iface is not None else self._K_cond_iface

        if self.n > 1:
            # Flow across upper interface (from node i-1 to i): i = 1..N-1
            Q[1:]  += K * (T[:-1] - T[1:])
            # Flow across lower interface (from node i+1 to i): i = 0..N-2
            Q[:-1] += K * (T[1:]  - T[:-1])

        return Q

    def _compute_losses(
        self,
        T: np.ndarray,
        loss_model: LossModel | None = None,
        loss_state: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute ambient heat loss for each node [W].

        Parameters
        ----------
        T : numpy.ndarray
            Current temperature profile [°C].
        loss_model : LossModel, optional
            Loss model of this step (default: the configured one).
        loss_state : numpy.ndarray, optional
            Internal state of a loss model with state
            (``StorageState.loss_state``).

        Returns
        -------
        numpy.ndarray
            Heat loss per node [W], shape (n_nodes,).
            Positive value = heat gain from ambient (unlikely but
            physically correct for T_i < T_ambient).

        Notes
        -----
        For node i:

            Q_loss,i = U_loss · A_wall,i · (T_ambient - T_i)

        A negative value means heat loss from storage to ambient.
        For boundary nodes, A_wall,i includes top/bottom surfaces.
        """
        model = self._loss_model if loss_model is None else loss_model
        if self._loss_kind == "stateful":
            Q_loss_nodes: Callable[..., np.ndarray] = model.Q_loss_nodes
            return Q_loss_nodes(T, self.A_wall, self._z_nodes, loss_state)
        return model.Q_loss_nodes(T, self.A_wall, self._z_nodes)

    def _roof_temperature(self, inputs: StorageInputs, loss_model: LossModel) -> float:
        """
        Ambient temperature above the headspace roof [°C].

        ``inputs.T_ambient`` if given, else the air-side temperature of the
        loss model, else ``StorageConfig.T_ambient``.
        """
        if inputs.T_ambient is not None:
            return float(inputs.T_ambient)
        T_air = loss_model.air_temperature
        return float(self.config.T_ambient) if T_air is None else T_air

    def _get_hx_weights(self, hx: HeatExchangerPort) -> list:
        """
        Return equal-weight ``(node_index, weight)`` pairs for an HX zone.

        All nodes in ``[z - H_hx/2, z + H_hx/2]`` are weighted equally.
        If no node lies in this range, the nearest node is returned with
        weight 1.0.

        Parameters
        ----------
        hx : HeatExchangerPort
            Heat-exchanger port.

        Returns
        -------
        list[tuple[int, float]]
            List of (node_index, weight) pairs. Weights sum to 1.
        """
        z_lo = hx.z - 0.5 * hx.H_hx
        z_hi = hx.z + 0.5 * hx.H_hx
        indices = [k for k, z in enumerate(self._z_nodes) if z_lo <= z <= z_hi]
        if not indices:
            # Use nearest node
            k = int(np.argmin(np.abs(self._z_nodes - hx.z)))
            return [(k, 1.0)]
        w = 1.0 / len(indices)
        return [(k, w) for k in indices]

    def _hx_flow_order(self, hx: HeatExchangerPort, weights: list) -> list[int]:
        """Zone nodes of a segmented HX in the flow direction of its fluid."""
        # _z_nodes[0] = top (z=H), _z_nodes[N-1] = bottom (z=0).
        # "downward": enters at top (high z) -> descending z -> reverse=True.
        # "upward":   enters at bottom (low z) -> ascending z -> reverse=False.
        return sorted(
            [k for k, _ in weights],
            key=lambda k: self._z_nodes[k],
            reverse=(hx.flow_direction == "downward"),
        )

    def _hx_conductances(self, hx: HeatExchangerPort) -> list[tuple[int, float]]:
        """
        ``(node, G)`` pairs: conductance [W/K] of the HX acting on each node.

        ``ε·C_ext·w_k`` (lumped) or ``ε_s·C_ext`` (segmented): the factor of
        the node temperature in its own HX heat flow, used for the explicit
        stability limit (:meth:`_stability_numbers`).
        """
        C_ext = hx.m_dot_ext * hx.cp_ext
        if C_ext <= 0.0:
            return []
        weights = self._get_hx_weights(hx)
        if hx.segmented:
            eps_seg = 1.0 - math.exp(-(hx.UA / len(weights)) / C_ext)
            return [(k, eps_seg * C_ext) for k, _ in weights]
        eps = 1.0 - math.exp(-hx.UA / C_ext)
        return [(k, eps * C_ext * w) for k, w in weights]

    def _compute_hx_source_terms(
        self,
        T: np.ndarray,
        hx_ports: list,
    ) -> tuple:
        """
        Compute heat-source terms for all heat-exchanger ports (epsilon-NTU method).

        Supports two calculation modes per port:

        **Lumped** (``hx.segmented=False``, default):
            Transferred heat is computed once using the mean storage
            temperature in the HX zone and distributed uniformly to all
            nodes in that zone. Suitable when the HX is located in a
            homogeneous temperature zone.

        **Segmented** (``hx.segmented=True``):
            The HX zone is traversed node by node. The external fluid
            temperature is updated after each node:

                NTU_k = (UA / n_zone) / C_ext
                ε_k   = 1 − exp(−NTU_k)
                Q_k   = ε_k · C_ext · (T_ext_current − T_storage[k])
                T_ext_current -= Q_k / C_ext

            Node order follows ``hx.flow_direction``:
            ``"downward"`` -> from high z to low z (inlet at top),
            ``"upward"``   -> from low z to high z (inlet at bottom).
            The segmented model yields accurate ``T_ext_out`` values
            and is correct when the HX bridges the thermocline.

        Parameters
        ----------
        T : numpy.ndarray
            Current temperature profile [°C], shape (n,).
        hx_ports : list[HeatExchangerPort]
            List of active heat-exchanger ports.

        Returns
        -------
        Q_hx_nodes : numpy.ndarray
            Heat-source terms per node [W], shape (n,). Positive = heat input.
        T_ext_out_list : list[float]
            Outlet temperatures of the external fluid for each HX port [°C].
        """
        Q_hx_nodes = np.zeros(self.n)
        T_ext_out_list = []

        for hx in hx_ports:
            C_ext = hx.m_dot_ext * hx.cp_ext  # [W/K]
            if C_ext <= 0.0:
                T_ext_out_list.append(float(hx.T_ext_in))
                continue

            weights = self._get_hx_weights(hx)

            if hx.segmented:
                # --- Segmented model ---
                # Nodes in external-fluid flow direction
                ordered_nodes = self._hx_flow_order(hx, weights)
                n_seg = len(ordered_nodes)
                UA_seg = hx.UA / n_seg
                NTU_seg = UA_seg / C_ext
                eps_seg = 1.0 - float(np.exp(-NTU_seg))

                T_ext_current = hx.T_ext_in
                for k in ordered_nodes:
                    Q_k = eps_seg * C_ext * (T_ext_current - T[k])
                    Q_hx_nodes[k] += Q_k
                    T_ext_current -= Q_k / C_ext

                T_ext_out_list.append(float(T_ext_current))

            else:
                # --- Lumped model (existing implementation) ---
                T_tank_mean = sum(T[k] * w for k, w in weights)
                NTU = hx.UA / C_ext
                eps = 1.0 - float(np.exp(-NTU))
                Q_total = eps * C_ext * (hx.T_ext_in - T_tank_mean)
                T_ext_out = hx.T_ext_in - Q_total / C_ext
                for k, w in weights:
                    Q_hx_nodes[k] += Q_total * w
                T_ext_out_list.append(float(T_ext_out))

        return Q_hx_nodes, T_ext_out_list

    def _compute_headspace_exchange(
        self,
        T_headspace: float,
        T_top: float,
        dt: float,
        T_roof: float | None = None,
    ) -> tuple:
        """
        Compute heat exchange between headspace and water surface.

        Headspace energy balance, with the lid area ``A``:

            C_hs · dT_hs/dt = −Q_roof − Q_hs→water
            Q_roof      = U_roof · A · (T_hs − T_roof)
            Q_hs→water  = h_hs  · A · (T_hs − T_top)

        For fixed ``T_top`` and ``T_roof`` over the step this is a linear
        ODE, integrated exactly: ``T_hs`` relaxes to

            T_eq = (U_roof·T_roof + h_hs·T_top) / (U_roof + h_hs)

        with time constant ``τ = C_hs / ((U_roof + h_hs)·A)``, for any
        ``dt`` (stable also for a light gas-only headspace with τ of a few
        minutes). The returned heat flow is the step mean of ``Q_hs→water``,
        so headspace, water and roof exchange exactly the same energy.
        Q_hs→water is added as a source term to the top water node
        (positive = heat into storage).

        Parameters
        ----------
        T_headspace : float
            Current headspace temperature [°C].
        T_top : float
            Temperature of the topmost water node [°C].
        dt : float
            Timestep size [s].
        T_roof : float, optional
            Ambient temperature above the roof [°C]. Default: the air-side
            temperature of the loss model (see :meth:`_roof_temperature`).

        Returns
        -------
        Q_hs_to_water : float
            Mean heat flow from headspace to the top water node over the
            step [W]. Positive = heat flows into storage.
        T_hs_new : float
            New headspace temperature after timestep [°C].
        """
        cfg = self.config
        if T_roof is None:
            T_roof = self._roof_temperature(StorageInputs(), self._loss_model)
        A = self._A_lid

        C_hs = cfg.rho_headspace * A * cfg.H_headspace * cfg.cp_headspace
        G_water = cfg.h_headspace_water * A     # headspace -> water [W/K]
        G_roof = cfg.U_roof * A                 # headspace -> ambient [W/K]
        G = G_water + G_roof
        if G <= 0.0:
            return 0.0, float(T_headspace)

        T_eq = (G_roof * T_roof + G_water * T_top) / G
        tau = C_hs / G
        decay = math.exp(-dt / tau)
        relaxed = -math.expm1(-dt / tau)        # 1 - decay, accurate for dt << tau
        T_hs_new = T_eq + (T_headspace - T_eq) * decay
        # ∫ Q_hs→water dt = G_water · ∫ (T_hs(t) − T_top) dt
        E_water = G_water * ((T_eq - T_top) * dt + (T_headspace - T_eq) * tau * relaxed)
        return float(E_water / dt), float(T_hs_new)

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        cfg = self.config
        return (
            f"ThermalStorage1D("
            f"V={cfg.volume} m³, H={cfg.height} m, "
            f"N={cfg.n_nodes}, "
            f"U_loss={cfg.U_loss} W/(m²·K))"
        )