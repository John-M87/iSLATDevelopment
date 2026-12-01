"""Tests for clicking the Plot start / Plot range / Min. Wave / Max. Wave labels to sync to the data range."""
from types import SimpleNamespace

import numpy as np
import pytest

from iSLAT.Modules.GUI.Widgets.ControlPanel import ControlPanel


class Var:
    def __init__(self, value): self.value = str(value)
    def get(self): return self.value
    def set(self, value): self.value = value


def _panel(wave_data=np.array([4.9, 5.0, np.nan, 28.1]), start=10.0, plot_range=1.0, model_range=(1.0, 30.0)):
    panel = ControlPanel.__new__(ControlPanel)
    messages, applied = [], []
    panel.__dict__.update(
        islat=SimpleNamespace(wave_data=wave_data, molecules_dict=SimpleNamespace(global_wavelength_range=model_range)),
        data_field=SimpleNamespace(insert_text=messages.append),
        plot_start_var=Var(start), plot_range_var=Var(plot_range),
        min_wavelength_var=Var(model_range[0]), max_wavelength_var=Var(model_range[1]),
        GLOBAL_FIELDS={}, MOLECULE_FIELDS={},
        _update_display_range=lambda: applied.append((float(panel.plot_start_var.get()),
                                                       float(panel.plot_range_var.get()))),
        _molecules_dict=lambda: panel.islat.molecules_dict,
    )
    return panel, messages, applied


def test_plot_start_moves_to_data_min_keeping_range():
    panel, _, applied = _panel()
    panel.sync_plot_start_to_data()
    assert applied == [pytest.approx((4.9, 1.0))]


def test_plot_range_extends_to_data_max_keeping_start():
    panel, _, applied = _panel()
    panel.sync_plot_range_to_data()
    assert applied == [pytest.approx((10.0, 18.1))]


def test_plot_range_does_nothing_when_start_is_past_data_max():
    panel, messages, applied = _panel(start=30.0)
    panel.sync_plot_range_to_data()
    assert applied == [] and messages


def test_wave_min_and_max_sync_to_data():
    panel, _, _ = _panel()
    panel.sync_min_wavelength_to_data()
    assert panel.islat.molecules_dict.global_wavelength_range == pytest.approx((4.9, 30.0))
    panel.sync_max_wavelength_to_data()
    assert panel.islat.molecules_dict.global_wavelength_range == pytest.approx((4.9, 28.1))
    assert (panel.min_wavelength_var.get(), panel.max_wavelength_var.get()) == ("4.9", "28.1")


def test_wave_min_refuses_to_pass_wave_max():
    panel, messages, _ = _panel(model_range=(1.0, 3.0))
    panel.sync_min_wavelength_to_data()
    assert panel.islat.molecules_dict.global_wavelength_range == (1.0, 3.0) and messages


@pytest.mark.parametrize("method", ["sync_plot_start_to_data", "sync_plot_range_to_data",
                                    "sync_min_wavelength_to_data", "sync_max_wavelength_to_data"])
def test_without_data_nothing_changes(method):
    panel, messages, applied = _panel(wave_data=None)
    getattr(panel, method)()
    assert applied == [] and messages
    assert panel.islat.molecules_dict.global_wavelength_range == (1.0, 30.0)
