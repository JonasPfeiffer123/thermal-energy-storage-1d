"""
SimulationWorker: Runs the thermal storage simulation in a background thread.

The worker communicates with the UI thread via Qt signals so that the
user interface remains responsive during computation.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QThread, Signal

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from thermal_energy_storage_model import (
    HeatExchangerPort,
    StorageInputs,
    StorageOutputs,
    StorageState,
    ThermalStorage1D,
)


@dataclass
class SimPhase:
    """
    One operating phase with a constant operating mode.

    Attributes
    ----------
    mode : str
        Operating mode: ``"idle"``, ``"charge"``, ``"discharge"``, or ``"both"``.
    duration : float
        Duration of the phase [s].
    m_dot_charge : float
        Charging mass flow rate [kg/s]. Relevant only for ``"charge"`` and ``"both"``.
    T_charge_in : float
        Charging inlet temperature [°C].
    m_dot_discharge : float
        Discharging mass flow rate [kg/s]. Relevant only for ``"discharge"`` and ``"both"``.
    T_discharge_in : float
        Discharging inlet temperature [°C].
    z_charge_in : float or None
        Charging inlet height [m]. None → default position (top).
    z_charge_out : float or None
        Charging outlet height [m]. None → default position (bottom).
    z_discharge_in : float or None
        Discharging inlet height [m]. None → default position (bottom).
    z_discharge_out : float or None
        Discharging outlet height [m]. None → default position (top).
    """

    mode: str = "idle"
    duration: float = 3600.0
    m_dot_charge: float = 10.0
    T_charge_in: float = 85.0
    m_dot_discharge: float = 0.0
    T_discharge_in: float = 45.0
    z_charge_in: float | None = None
    z_charge_out: float | None = None
    z_discharge_in: float | None = None
    z_discharge_out: float | None = None

    def label(self) -> str:
        """Returns a human-readable label for the phase."""
        labels = {
            "idle": "Idle",
            "charge": "Charging",
            "discharge": "Discharging",
            "both": "Simultaneous",
        }
        h = self.duration / 3600.0
        return f"{labels.get(self.mode, self.mode)} ({h:.1f} h)"


def loop_quantities(
    inputs: StorageInputs, outputs: StorageOutputs, cp: float,
) -> tuple[float, float, float]:
    """
    Charging power, discharging power and outlet temperature of one step.

    The powers are the net enthalpy flows of the two loops [W],
    ``cp · Σ ṁ·T`` over the ports of the loop, from the flows and outlet
    temperatures the model used in this step. Charging power is positive when
    the loop heats the storage, discharging power when it cools it. The
    outlet temperature [°C] is that of the discharging loop, else of the
    charging loop, and NaN without flow.
    """
    Q_charge = Q_discharge = 0.0
    T_outlet = math.nan
    for port, T_port in zip(inputs.ports, outputs.port_temperatures):
        H_flow = port.m_dot * cp * (port.T_in if port.m_dot > 0.0 else T_port)
        if port.label.startswith("discharge"):
            Q_discharge -= H_flow
        else:
            Q_charge += H_flow
        if port.m_dot < 0.0:
            T_outlet = T_port   # two_port() lists the discharging loop last
    return Q_charge, Q_discharge, T_outlet


class SimulationWorker(QThread):
    """
    Runs the thermal storage simulation in a separate QThread.

    Signals
    -------
    step_complete(float, StorageState, StorageInputs, StorageOutputs)
        Emitted after every ``update_every_n``-th timestep.
        Contains: simulation time [s], new state, inputs, outputs.
    phase_started(int, str)
        Emitted at the start of each phase.
        Contains: phase index, operating mode label.
    progress_updated(int)
        Progress 0–100 %.
    simulation_finished(list, list)
        Last signal of a run without error, with the complete state and
        output lists; :attr:`stopped` tells whether it was aborted. (Named so that it
        does not shadow ``QThread.finished``, which Qt emits itself when
        ``run()`` returns.)
    error_occurred(str)
        Error message on unexpected exceptions.
    """

    step_complete = Signal(float, object, object, object)
    phase_started = Signal(int, str)
    progress_updated = Signal(int)
    # ``object``, not ``list``: PySide6 would convert a ``list`` argument to a
    # QVariantList instead of passing the Python list through.
    simulation_finished = Signal(object, object)
    error_occurred = Signal(str)

    def __init__(
        self,
        storage: ThermalStorage1D,
        initial_state: StorageState,
        phases: list[SimPhase],
        dt: float,
        update_every_n: int = 1,
        hx_port: HeatExchangerPort | None = None,
        parent=None,
    ):
        """
        Parameters
        ----------
        storage : ThermalStorage1D
            Initialised storage model.
        initial_state : StorageState
            Initial state of the storage.
        phases : list[SimPhase]
            List of operating phases.
        dt : float
            Nominal timestep [s] (the model sub-steps internally if needed).
        update_every_n : int
            UI update only after every n-th step (performance).
        hx_port : HeatExchangerPort, optional
            Constant heat-exchanger port applied to every phase regardless
            of its hydraulic mode (e.g. an always-on solar collector loop).
            ``None`` disables it.
        """
        super().__init__(parent)
        self.storage = storage
        self.initial_state = initial_state
        self.phases = phases
        self.dt = dt
        self.update_every_n = update_every_n
        self.hx_port = hx_port

        self._pause_flag = False
        self._stop_flag = False
        self._all_states: list[StorageState] = []
        self._all_outputs: list[StorageOutputs] = []

    @property
    def stopped(self) -> bool:
        """True if :meth:`stop` was called."""
        return self._stop_flag

    def pause(self):
        """Pause the simulation."""
        self._pause_flag = True

    def resume(self):
        """Resume a paused simulation."""
        self._pause_flag = False

    def stop(self):
        """Stop the simulation."""
        self._stop_flag = True
        self._pause_flag = False

    def run(self):
        """Main loop of the simulation thread."""
        try:
            state = self.initial_state
            total_duration = sum(p.duration for p in self.phases)
            elapsed = 0.0
            step_counter = 0

            for phase_idx, phase in enumerate(self.phases):
                if self._stop_flag:
                    break

                self.phase_started.emit(phase_idx, phase.label())
                inputs = self._build_inputs(phase, self.storage.config.height)

                # Number of nominal timesteps in this phase. Stability is the
                # model's job: the explicit solver sub-steps itself
                # (auto_substep), the implicit solver needs no sub-steps.
                n_steps = max(1, round(phase.duration / self.dt))
                actual_dt = phase.duration / n_steps

                for _step in range(n_steps):
                    if self._stop_flag:
                        break

                    # Pause loop
                    while self._pause_flag:
                        self.msleep(100)
                        if self._stop_flag:
                            break

                    outputs = self.storage.step(state, actual_dt, inputs)
                    state = outputs.state

                    elapsed += actual_dt
                    self._all_states.append(state)
                    self._all_outputs.append(outputs)
                    step_counter += 1

                    # UI update only every update_every_n steps
                    if step_counter % self.update_every_n == 0:
                        self.step_complete.emit(state.time, state, inputs, outputs)

                    # Progress bar
                    progress = int(100 * elapsed / total_duration)
                    self.progress_updated.emit(min(progress, 99))

            if not self._stop_flag:
                # Send last state if not already sent
                if self._all_states and step_counter % self.update_every_n != 0:
                    self.step_complete.emit(
                        self._all_states[-1].time,
                        self._all_states[-1],
                        inputs,
                        self._all_outputs[-1],
                    )
                self.progress_updated.emit(100)

            self.simulation_finished.emit(self._all_states, self._all_outputs)

        except Exception as exc:
            self.error_occurred.emit(f"{type(exc).__name__}: {exc}")

    def _build_inputs(self, phase: SimPhase, height: float) -> StorageInputs:
        """Build StorageInputs from a SimPhase.

        The optional HX port (if enabled) is applied regardless of the
        phase's hydraulic mode: it represents a separate, always-on loop
        (e.g. a solar collector) rather than part of the charge/discharge
        cycle, so it stays active during idle phases too.
        """
        hx_ports = [self.hx_port] if self.hx_port is not None else []

        if phase.mode == "idle":
            return StorageInputs(ports=[], hx_ports=hx_ports)

        m_c = phase.m_dot_charge if phase.mode in ("charge", "both") else 0.0
        m_d = phase.m_dot_discharge if phase.mode in ("discharge", "both") else 0.0

        inputs = StorageInputs.two_port(
            m_dot_charge=m_c,
            T_charge_in=phase.T_charge_in,
            m_dot_discharge=m_d,
            T_discharge_in=phase.T_discharge_in,
            height=height,
            z_charge_in=phase.z_charge_in,
            z_charge_out=phase.z_charge_out,
            z_discharge_in=phase.z_discharge_in,
            z_discharge_out=phase.z_discharge_out,
        )
        inputs.hx_ports = hx_ports
        return inputs
