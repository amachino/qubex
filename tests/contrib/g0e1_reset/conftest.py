"""Shared calibration and QuEL-3 session fixtures for g0e1 tests."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from qxpulse import Rect

from qubex.backend.quel3 import Quel3BackendController
from qubex.backend.quel3.models import InstrumentConfiguration, InstrumentSpec
from qubex.experiment.experiment_exceptions import CalibrationMissingError
from qubex.measurement.measurement_constraint_profile import (
    MeasurementConstraintProfile,
)


@pytest.fixture
def save_reset_settings(tmp_path):
    """Write one versioned g0e1 reset entry."""

    def write(target: str, **overrides) -> Path:
        path = tmp_path / "g0e1_reset.yaml"
        settings = {
            "g0e1_frequency_ghz": 5.6,
            "g0e1_amplitude": 1.0,
            "drive_duration_ns": 20,
            "ramp_duration_ns": 4,
            "wait_duration_ns": 6,
            "calibrated_at": "2026-12-11T00:00:00+00:00",
        }
        path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "system_id": "TEST",
                    "data": {target: settings | overrides},
                }
            ),
            encoding="utf-8",
        )
        return path

    return write


@pytest.fixture
def quel3_session(monkeypatch):
    """Provide an active GE alias and record custom reset deployments."""
    port = SimpleNamespace(id="Q3-P2", box_id="Q3", number=2)
    channel = SimpleNamespace(port=port)
    ge = SimpleNamespace(label="Q00", qubit="Q00", channel=channel, frequency=5.0)
    targets = {ge.label: ge}
    instruments = {
        ge.label: InstrumentSpec(
            alias=ge.label,
            port_id="Q3:tx_p02",
            role="TRANSMITTER",
            frequency_range_min_hz=4.9e9,
            frequency_range_max_hz=5.1e9,
        )
    }
    backend = object.__new__(Quel3BackendController)
    monkeypatch.setattr(
        backend,
        "get_instrument_configuration",
        lambda: InstrumentConfiguration(instruments=tuple(instruments.values())),
    )

    def register_custom_target(
        *, label, frequency, box_id, port_number, qubit_label, target_type
    ):
        targets[label] = SimpleNamespace(
            channel=channel, type=target_type, qubit=qubit_label, frequency=frequency
        )
        instruments[label] = InstrumentSpec(
            alias=label,
            port_id=f"{box_id}:tx_p{port_number:02d}",
            role="TRANSMITTER",
            frequency_range_min_hz=(frequency - 0.1) * 1e9,
            frequency_range_max_hz=(frequency + 0.1) * 1e9,
        )

    exp = SimpleNamespace(
        backend_controller=backend,
        config_loader=SimpleNamespace(system_id="TEST"),
        experiment_system=SimpleNamespace(
            gen_targets=targets, get_ge_target=lambda _: ge
        ),
        measurement=SimpleNamespace(
            sampling_period=0.4,
            constraint_profile=MeasurementConstraintProfile.quel3(0.4),
        ),
        ctx=SimpleNamespace(frequency_overrides={}),
        is_connected=lambda: True,
        qubit_labels=[ge.label],
        get_drag_pi_pulse=Mock(
            return_value=Rect(duration=10, amplitude=0.3, sampling_period=0.4)
        ),
        get_pi_pulse=Mock(side_effect=CalibrationMissingError),
        register_custom_target=Mock(side_effect=register_custom_target),
    )
    return exp, instruments
