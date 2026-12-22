"""Tests of the Qt user interface (skipped without the ``ui`` extra)."""

from __future__ import annotations

import csv
import json
import os
import time

import numpy as np
import pytest

from thermal_energy_storage_model import (
    SplitAmbientLoss,
    StorageConfig,
    StorageInputs,
    ThermalStorage1D,
    TransientGroundLoss,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from ui.config_panel import ConfigPanel
    from ui.main_window import MainWindow
    from ui.simulation_worker import loop_quantities
except ImportError as exc:
    pytest.skip(f"UI dependencies not available: {exc}", allow_module_level=True)

CP = 4187.0


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, monkeypatch):
    # No modal dialogs: errors fail the test, questions are answered "yes"
    def critical(_parent, title, text):
        raise AssertionError(f"{title}: {text}")

    monkeypatch.setattr(QMessageBox, "critical", critical)
    monkeypatch.setattr(QMessageBox, "information", lambda *a: None)
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a: QMessageBox.StandardButton.Yes)
    w = MainWindow()
    w._on_config_changed(w._config_panel.build_config())
    yield w
    w.close()
    app.processEvents()


def _wait(app, condition, timeout=30.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timeout"
        app.processEvents()
        time.sleep(0.002)


def _run(app, window):
    window._sim_ctrl.btn_run.click()
    _wait(app, window._sim_ctrl.btn_run.isEnabled)


# ---------------------------------------------------------------------------
# Configuration panel
# ---------------------------------------------------------------------------

def test_every_input_emits_config_changed(app):
    panel = ConfigPanel()
    received = []
    panel.config_changed.connect(received.append)
    panel.loss_type.setCurrentIndex(3)
    received.clear()
    panel.loss_tgl_lambda.setValue(1.5)
    panel.loss_tgl_n_layers.setValue(7)
    assert received[0].loss_model.lambda_soil == 1.5
    assert received[1].loss_model.n_layers == 7


def test_reset_restores_the_initial_configuration(app):
    panel = ConfigPanel()
    before = panel.config_to_dict(panel.build_config())
    panel.preset_combo.setCurrentIndex(3)
    panel._load_preset()
    panel.num_nodes.setValue(77)
    assert panel.config_to_dict(panel.build_config()) != before
    panel.reset()
    assert panel.config_to_dict(panel.build_config()) == before


def test_preset_label_states_the_volume(app):
    panel = ConfigPanel()
    panel.preset_combo.setCurrentIndex(3)
    panel._load_preset()
    assert panel.build_config().volume == pytest.approx(107_000, rel=0.01)
    assert "107,000 m³" in panel.preset_combo.currentText()


@pytest.mark.parametrize("loss", [
    SplitAmbientLoss(U_lid=0.2, U_wall=0.4, T_ambient=9.0, T_ambient_lid=-3.0),
    TransientGroundLoss(U_lid=0.2, T_ambient_lid=5.0, lambda_soil=2.0,
                        rho_soil=1900.0, cp_soil=900.0, d_total=6.0,
                        n_layers=5, T_far=9.0, T_init=14.0),
], ids=["split", "transient_ground"])
@pytest.mark.parametrize("nested", [False, True], ids=["config", "results"])
def test_save_and_open_keep_the_loss_model(window, monkeypatch, tmp_path, loss, nested):
    window._config_panel.set_from_config(
        StorageConfig(volume=100.0, height=5.0, loss_model=loss))
    saved = window._config_panel.config_to_dict(window._current_config)
    path = tmp_path / "file.json"
    # Exported results hold the configuration under "config"
    path.write_text(json.dumps({"config": saved, "steps": []} if nested else saved))
    window._config_panel.reset()

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    window._on_open_config()
    assert window._config_panel.config_to_dict(window._current_config) == saved
    assert repr(window._current_config.loss_model) == repr(loss)
    if isinstance(loss, TransientGroundLoss):
        np.testing.assert_array_equal(
            window._current_config.loss_model.initial_state(2), loss.initial_state(2))


# ---------------------------------------------------------------------------
# Loop powers
# ---------------------------------------------------------------------------

def test_loop_quantities_close_the_energy_balance(make_storage):
    storage = make_storage(U_loss=0.0)
    state = storage.initialize(T_init=np.linspace(80.0, 40.0, 20))
    inputs = StorageInputs.two_port(m_dot_charge=3.0, T_charge_in=90.0,
                                    m_dot_discharge=5.0, T_discharge_in=35.0,
                                    height=5.0)
    out = storage.step(state, 300.0, inputs)
    Q_charge, Q_discharge, T_out = loop_quantities(inputs, out, CP)
    dE = storage.get_stored_energy(out.state) - storage.get_stored_energy(state)
    assert Q_charge > 0.0 and Q_discharge > 0.0
    assert dE == pytest.approx(300.0 * (Q_charge - Q_discharge), rel=1e-9)
    assert T_out == out.port_temperatures[3]


def test_loop_quantities_without_flow(make_storage):
    storage = make_storage()
    out = storage.step(storage.initialize(T_init=60.0), 60.0, StorageInputs())
    Q_charge, Q_discharge, T_out = loop_quantities(StorageInputs(), out, CP)
    assert Q_charge == Q_discharge == 0.0
    assert np.isnan(T_out)


# ---------------------------------------------------------------------------
# Simulation runs
# ---------------------------------------------------------------------------

def test_run_plots_the_power_of_every_phase(app, window):
    _run(app, window)
    assert window._sim_ctrl.lbl_status.text() == "Finished"
    plots = window._plots
    t = np.array(plots._time_h)
    Q_charge, Q_discharge = np.array(plots._Q_charge), np.array(plots._Q_discharge)
    # Default phases: 8 h charging, 4 h idle, 8 h discharging
    charge, idle, discharge = t <= 8.0, (t > 8.01) & (t <= 12.0), t > 12.01
    assert (Q_charge[charge] > 0.0).all() and (Q_discharge[charge] == 0.0).all()
    assert (Q_charge[idle] == 0.0).all() and (Q_discharge[idle] == 0.0).all()
    assert (Q_charge[discharge] == 0.0).all() and (Q_discharge[discharge] > 0.0).all()


def test_stop_keeps_the_stopped_status(app, window):
    ctrl = window._sim_ctrl
    ctrl.spin_dt.setValue(1.0)
    ctrl.spin_update_n.setValue(100)
    ctrl.phase_table.item(0, 1).setText("1000")   # long enough to be stopped
    ctrl.btn_run.click()
    _wait(app, lambda: len(window._worker._all_states) > 0)
    ctrl.btn_stop.click()
    # No new run before the worker has ended: the new run would receive its
    # last signals
    assert not ctrl.btn_run.isEnabled()
    _wait(app, ctrl.btn_run.isEnabled)
    window._worker.wait(5000)
    app.processEvents()
    assert ctrl.lbl_status.text() == "Stopped"
    assert ctrl.progress_bar.value() < 100
    assert "stopped" in window._status_lbl.text()


def test_export_holds_every_step_of_the_run(app, window, monkeypatch, tmp_path):
    window._sim_ctrl.spin_update_n.setValue(50)
    _run(app, window)
    n_nodes = window._current_config.n_nodes
    # Editing the configuration afterwards must not affect the results
    window._config_panel.num_nodes.setValue(n_nodes + 13)

    path = tmp_path / "out.csv"
    window._write_csv(str(path))
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter=";"))
    assert len(rows) == 1 + 20 * 12      # 20 h in steps of 300 s
    assert {len(r) for r in rows} == {7 + n_nodes}

    path = tmp_path / "out.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    window._export_json()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["config"]["n_nodes"] == n_nodes
    assert len(data["steps"]) == 20 * 12
    assert isinstance(window._run_storage, ThermalStorage1D)


def test_new_resets_configuration_and_results(app, window):
    default = window._config_panel.config_to_dict(window._current_config)
    window._config_panel.num_nodes.setValue(42)
    _run(app, window)
    window._on_new()
    assert window._config_panel.config_to_dict(window._current_config) == default
    assert window._history_states == []


def test_mode_change_recolours_the_right_row_after_deletion(window):
    ctrl = window._sim_ctrl
    ctrl.phase_table.removeRow(0)
    combo = ctrl.phase_table.cellWidget(1, 0)
    other = ctrl.phase_table.item(0, 1).background().color()
    combo.setCurrentIndex(3)
    assert ctrl.phase_table.item(1, 1).background().color().name() == "#2d3b33"
    assert ctrl.phase_table.item(0, 1).background().color() == other
