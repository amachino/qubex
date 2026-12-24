"""Tests for system config loader."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from qubex.backend.backend_controller import BACKEND_KIND_QUEL1, BACKEND_KIND_QUEL3
from qubex.system.config_loader import ConfigLoader
from qubex.system.control_system import CapPort, GenPort, PortType
from qubex.system.measurement_defaults import MeasurementDefaults
from qubex.system.quel1.quel1_control_parameter_defaults import (
    DEFAULT_CAPTURE_DELAY,
    DEFAULT_PUMP_FREQUENCY_GHZ,
)
from qubex.system.quel1.quel1_system_constants import (
    DEFAULT_CNCO_FREQUENCY_HZ,
    DEFAULT_FNCO_FREQUENCY_HZ,
    DEFAULT_LO_FREQUENCY_HZ,
)
from qubex.system.quel3.quel3_control_parameter_defaults import (
    DEFAULT_CONTROL_AMPLITUDE as DEFAULT_QUEL3_CONTROL_AMPLITUDE,
    DEFAULT_PUMP_FREQUENCY_GHZ as DEFAULT_QUEL3_PUMP_FREQUENCY_GHZ,
    DEFAULT_READOUT_AMPLITUDE as DEFAULT_QUEL3_READOUT_AMPLITUDE,
)
from qubex.system.quel3.quel3_target_deploy_planner import Quel3TargetDeployPlanner
from qubex.typing import ConfigurationMode


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _make_minimal_files(tmp_path: Path) -> tuple[Path, Path, str]:
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"

    # chip.yaml
    chip_yaml = {
        chip_id: {"name": "Test Chip", "n_qubits": 4, "clock_master": "10.0.0.1"}
    }
    _write_yaml(config_dir / "chip.yaml", chip_yaml)
    _write_yaml(
        config_dir / "system.yaml",
        {
            chip_id: {
                "chip_id": chip_id,
            }
        },
    )

    # box.yaml (one box sufficient)
    box_yaml = {
        "BOX1": {
            "name": "Box One",
            "type": "quel1-a",
            "address": "10.0.0.2",
            "adapter": "dummy",
        }
    }
    _write_yaml(config_dir / "box.yaml", box_yaml)

    # wiring.yaml — use ports compatible with QUEL1_A mapping
    wiring_yaml = {
        chip_id: [
            {
                "mux": 0,
                "read_out": "BOX1-1",  # READ_OUT
                "read_in": "BOX1-0",  # READ_IN
                # 4 control ports for 4 qubits in mux 0
                "ctrl": ["BOX1-2", "BOX1-4", "BOX1-9", "BOX1-11"],  # CTRL ports
                "pump": "BOX1-3",  # PUMP
            }
        ]
    }
    _write_yaml(config_dir / "wiring.yaml", wiring_yaml)

    # params per-file: qubit_frequency (MHz), resonator_frequency (MHz), control_amplitude (unitless)
    _write_yaml(
        params_dir / "qubit_frequency.yaml",
        {
            "meta": {"unit": "MHz", "default": 6000},
            "data": {"Q0": 5000, "Q1": None},  # Q2, Q3 missing
        },
    )
    _write_yaml(
        params_dir / "resonator_frequency.yaml",
        {
            "meta": {"unit": "MHz"},
            "data": {"Q0": 8000},
        },
    )
    _write_yaml(
        params_dir / "control_amplitude.yaml",
        {
            "meta": {},
            "data": {"Q0": 0.05},
        },
    )
    _write_yaml(
        params_dir / "frequency_margin.yaml",
        {
            "meta": {"unit": "GHz", "default": 0.1},
            "data": {"READ": 0.2},
        },
    )

    # jpa_params per-file: pass-through
    _write_yaml(
        params_dir / "jpa_params.yaml",
        {
            "meta": {},
            "data": {
                0: {
                    "pump_frequency": 12.3,
                    "pump_amplitude": 0.1,
                    "optimal_voltage": 0.2,
                    "idle_voltage": -0.05,
                },
                1: None,
            },
        },
    )

    # legacy params.yaml: readout_amplitude fallback only
    _write_yaml(
        params_dir / "params.yaml",
        {
            chip_id: {
                "readout_amplitude": {"Q0": 0.02},
            }
        },
    )

    # legacy props.yaml may be empty
    _write_yaml(params_dir / "props.yaml", {})

    return config_dir, params_dir, chip_id


def _write_system_catalog(
    config_dir: Path,
    *,
    system_id: str,
    chip_id: str,
    backend: str,
    system_section: dict | None = None,
) -> None:
    payload: dict[str, dict[str, object]] = {
        system_id: {
            "chip_id": chip_id,
            "backend": backend,
        }
    }
    if system_section is not None:
        payload[system_id][backend] = system_section
    _write_yaml(config_dir / "system.yaml", payload)


def _load_r8_experiment_system(
    tmp_path: Path,
    *,
    awg_option: str,
    configuration_mode: ConfigurationMode,
) -> Any:
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel1se-riken8",
                "address": "10.0.0.2",
                "adapter": "dummy",
                "options": [awg_option],
            }
        },
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1-1",
                    "read_in": "BOX1-0",
                    "ctrl": ["BOX1-6", "BOX1-7", "BOX1-8", "BOX1-9"],
                    "pump": "BOX1-2",
                }
            ]
        },
    )
    _write_yaml(
        params_dir / "qubit_frequency.yaml",
        {
            "meta": {"unit": "MHz"},
            "data": {"Q0": 5000, "Q1": 5100, "Q2": 5200, "Q3": 5300},
        },
    )
    _write_yaml(
        params_dir / "resonator_frequency.yaml",
        {
            "meta": {"unit": "MHz"},
            "data": {"Q0": 8000, "Q1": 8100, "Q2": 8200, "Q3": 8300},
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
        configuration_mode=configuration_mode,
    )
    return loader.get_experiment_system()


def _assert_target_channel(
    system: Any,
    label: str,
    *,
    port_number: int,
    channel_number: int,
) -> None:
    target = system.get_target(label)
    assert target.channel.port.number == port_number
    assert target.channel.number == channel_number


def test_build_experiment_system_and_unit_conversion(tmp_path: Path):
    """Given ConfigLoader, when building ExperimentSystem, then units are converted correctly."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()

    # Quantum system built
    assert system is not None
    qs = system.quantum_system
    # Frequencies converted: 5000 MHz -> 5.0 GHz; default 6000 MHz -> 6.0 GHz
    q0 = qs.get_qubit("Q0")
    q1 = qs.get_qubit("Q1")
    q2 = qs.get_qubit("Q2")
    assert math.isclose(q0.frequency, 5.0, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(q1.frequency, 6.0, rel_tol=0, abs_tol=1e-9)
    assert math.isnan(q2.frequency)

    # Anharmonicity default when not specified: factor = -1/19 * frequency
    assert math.isclose(q0.anharmonicity, -5.0 / 19.0, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(q1.anharmonicity, -6.0 / 19.0, rel_tol=0, abs_tol=1e-9)

    # Resonator frequency for Q0 set from per-file (8000 MHz -> 8.0 GHz)
    r0 = qs.get_resonator(0)
    assert math.isclose(r0.frequency, 8.0, rel_tol=0, abs_tol=1e-9)

    # Wiring is constructed and includes ctrl/read_out/read_in/pump
    w = system.wiring_info
    assert len(w.ctrl) == 4
    assert len(w.read_out) == 1
    assert len(w.read_in) == 1
    assert len(w.pump) == 1

    # Port numbers match wiring.yaml selections
    # ctrl entries follow qubit order in mux; first corresponds to Q0 -> port 2
    first_qubit, first_ctrl_port = w.ctrl[0]
    assert first_qubit.label == "Q0"
    assert first_ctrl_port.number == 2
    (mux_ro, ro_port) = w.read_out[0]
    (mux_ri, ri_port) = w.read_in[0]
    assert ro_port.number == 1
    assert ri_port.number == 0
    assert mux_ro.index == mux_ri.index == 0


def test_load_control_frequency_fh(tmp_path: Path):
    """Given FH control frequencies, when loading config, then qubits expose FH values."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        params_dir / "control_frequency.yaml",
        {
            "meta": {"unit": "GHz"},
            "data": {"Q0": 5.0, "Q1": 6.0},
        },
    )
    _write_yaml(
        params_dir / "control_frequency_ef.yaml",
        {
            "meta": {"unit": "GHz"},
            "data": {"Q0": 4.7, "Q1": 5.6},
        },
    )
    _write_yaml(
        params_dir / "control_frequency_fh.yaml",
        {
            "meta": {"unit": "GHz"},
            "data": {"Q0": 4.4},
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    quantum_system = loader.get_experiment_system().quantum_system

    q0 = quantum_system.get_qubit("Q0")
    q1 = quantum_system.get_qubit("Q1")
    assert math.isclose(q0.control_frequency_fh, 4.4, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(q1.control_frequency_fh, 5.2, rel_tol=0, abs_tol=1e-9)


def test_load_uses_empty_measurement_defaults_when_file_is_missing(
    tmp_path: Path,
) -> None:
    """Given no measurement defaults file, when loading, then ExperimentSystem keeps an empty mapping."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    assert loader.get_experiment_system().measurement_defaults == MeasurementDefaults()


def test_load_applies_measurement_defaults_file_to_experiment_system(
    tmp_path: Path,
) -> None:
    """Given measurement defaults yaml, when loading, then ExperimentSystem stores the parsed defaults."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        params_dir / "measurement_defaults.yaml",
        {
            "schema_version": 1,
            "execution": {
                "n_shots": 2048,
                "shot_interval_ns": 200000.0,
            },
            "readout": {
                "duration_ns": 512.0,
                "ramp_time_ns": 24.0,
                "pre_margin_ns": 16.0,
                "post_margin_ns": 96.0,
            },
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    measurement_defaults = loader.get_experiment_system().measurement_defaults

    assert measurement_defaults.execution.n_shots == 2048
    assert measurement_defaults.execution.shot_interval_ns == 200000.0
    assert measurement_defaults.readout.duration_ns == 512.0
    assert measurement_defaults.readout.ramp_time_ns == 24.0
    assert measurement_defaults.readout.pre_margin_ns == 16.0
    assert measurement_defaults.readout.post_margin_ns == 96.0


def test_load_resolves_system_id_and_system_keyed_wiring(tmp_path: Path) -> None:
    """Given system catalog entries, when loading by system_id, then system wiring and boxes are selected."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            },
            "BOX2": {
                "name": "Box Two",
                "type": "quel1-a",
                "address": "10.0.0.3",
                "adapter": "dummy",
            },
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "SYS-A": {
                "chip_id": chip_id,
                "backend": "quel1",
                "quel1": {"clock_master": "10.0.0.9"},
            },
            "SYS-B": {
                "chip_id": chip_id,
                "backend": "quel1",
            },
        },
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            "SYS-A": [
                {
                    "mux": 0,
                    "read_out": "BOX1-1",
                    "read_in": "BOX1-0",
                    "ctrl": ["BOX1-2", "BOX1-4", "BOX1-9", "BOX1-11"],
                    "pump": "BOX1-3",
                }
            ],
            "SYS-B": [
                {
                    "mux": 0,
                    "read_out": "BOX2-1",
                    "read_in": "BOX2-0",
                    "ctrl": ["BOX2-2", "BOX2-4", "BOX2-9", "BOX2-11"],
                    "pump": "BOX2-3",
                }
            ],
        },
    )

    loader = ConfigLoader(
        system_id="SYS-A",
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()

    assert loader.system_id == "SYS-A"
    assert loader.chip_id == chip_id
    assert system.control_system.clock_master_address == "10.0.0.9"
    assert [box.id for box in system.control_system.boxes] == ["BOX1"]
    assert system.control_system.get_gen_port("BOX1", 1).number == 1
    with pytest.raises(KeyError, match="Box `BOX2` not found"):
        system.control_system.get_box("BOX2")


def test_load_accepts_colon_separated_wiring_specifiers(tmp_path: Path) -> None:
    """Given colon-based wiring specifiers, when loading, then ConfigLoader resolves ports correctly."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1:1",
                    "read_in": "BOX1:0",
                    "ctrl": ["BOX1:2", "BOX1:4", "BOX1:9", "BOX1:11"],
                    "pump": "BOX1:3",
                }
            ]
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()

    assert system.control_system.get_gen_port("BOX1", 1).number == 1
    assert system.control_system.get_cap_port("BOX1", 0).number == 0


def test_load_warns_for_deprecated_chip_id_when_system_match_is_unique(
    tmp_path: Path,
) -> None:
    """Given a unique system match, when loading by chip_id, then ConfigLoader warns and resolves that system."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_system_catalog(
        config_dir,
        system_id="SYS-A",
        chip_id=chip_id,
        backend="quel1",
        system_section={"clock_master": "10.0.0.9"},
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {"SYS-A": (yaml.safe_load((config_dir / "wiring.yaml").read_text()))[chip_id]},
    )

    with pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"):
        loader = ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )

    assert loader.system_id == "SYS-A"
    assert loader.chip_id == chip_id


def test_load_raises_for_ambiguous_chip_id_in_system_catalog(tmp_path: Path) -> None:
    """Given multiple system matches, when loading by chip_id, then ConfigLoader raises ValueError."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "system.yaml",
        {
            "SYS-A": {"chip_id": chip_id, "backend": "quel1"},
            "SYS-B": {"chip_id": chip_id, "backend": "quel3"},
        },
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            "SYS-A": [],
            "SYS-B": [],
        },
    )

    with (
        pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"),
        pytest.raises(ValueError, match="multiple systems share the same chip"),
    ):
        ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


def test_control_params_sources_and_jpa_passthrough(tmp_path: Path):
    """Given ConfigLoader, when loading control params, then JPA params are passed through."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()
    cp = system.control_params

    # Per-file control_amplitude overrides default for Q0; others fallback to DEFAULT_CONTROL_AMPLITUDE
    assert math.isclose(cp.get_control_amplitude("Q0"), 0.05, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cp.get_control_amplitude("Q3"), 0.1, rel_tol=0, abs_tol=1e-12)

    # Legacy readout_amplitude used when per-file is absent
    assert math.isclose(cp.get_readout_amplitude("Q0"), 0.02, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cp.get_readout_amplitude("Q1"), 0.1, rel_tol=0, abs_tol=1e-12)

    # jpa_params are resolved to effective values during load.
    assert cp.jpa_params.get(0) == {
        "pump_frequency": 12.3,
        "pump_amplitude": 0.1,
        "optimal_voltage": 0.2,
        "idle_voltage": -0.05,
    }
    assert cp.jpa_params.get(1) == {
        "pump_frequency": DEFAULT_PUMP_FREQUENCY_GHZ,
        "pump_amplitude": 0.0,
    }
    assert cp.has_optimal_voltage(0) is True
    assert cp.has_optimal_voltage(1) is False
    assert cp.get_idle_voltage(0) == pytest.approx(-0.05)
    assert cp.get_idle_voltage(1) is None
    with pytest.raises(ValueError, match="no calibrated `optimal_voltage`"):
        cp.get_optimal_voltage(1)
    assert math.isclose(cp.get_pump_frequency(0), 12.3, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(
        cp.get_pump_frequency(1),
        DEFAULT_PUMP_FREQUENCY_GHZ,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert "CTRL_GE" not in cp.frequency_margin
    assert math.isclose(cp.get_frequency_margin("READ"), 0.2, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(
        cp.get_frequency_margin("CTRL_GE"), 0.1, rel_tol=0, abs_tol=1e-12
    )


def test_legacy_dc_voltage_name_warns_and_maps_to_optimal_voltage(
    tmp_path: Path,
) -> None:
    """Legacy dc_voltage should warn and remain available as optimal_voltage."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        params_dir / "jpa_params.yaml",
        {
            "meta": {},
            "data": {0: {"dc_voltage": 0.2}},
        },
    )

    with pytest.warns(
        DeprecationWarning,
        match=r"`dc_voltage`.*`optimal_voltage`",
    ) as config_warnings:
        loader = ConfigLoader(
            system_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )
    assert "v1.6.0" not in str(config_warnings[0].message)

    control_parameters = loader.get_experiment_system().control_params
    assert control_parameters.get_optimal_voltage(0) == pytest.approx(0.2)
    with pytest.warns(
        DeprecationWarning,
        match=r"get_dc_voltage.*get_optimal_voltage",
    ) as api_warnings:
        assert control_parameters.get_dc_voltage(0) == pytest.approx(0.2)
    assert "v1.6.0" not in str(api_warnings[0].message)


def test_get_experiment_system_deprecation_warning(tmp_path: Path):
    """Given deprecated arguments, when calling get_experiment_system, then ConfigLoader emits a warning."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    with pytest.warns(
        DeprecationWarning,
        match=(
            r"get_experiment_system\(chip_id\) is deprecated; the argument is ignored\. "
            r"Use get_experiment_system\(\) instead\."
        ),
    ):
        sys = loader.get_experiment_system(chip_id="IGNORED")
    assert sys is not None


def test_merge_per_file_over_legacy(tmp_path: Path):
    """Given per-file and legacy params, when loading params, then per-file values override legacy values."""
    # Arrange: start from minimal files, then add per-file readout_amplitude only for Q1
    # and set legacy props.yaml to provide qubit_frequency for Q2.
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    # Per-file readout_amplitude provides only Q1
    _write_yaml(
        params_dir / "readout_amplitude.yaml",
        {
            "meta": {},
            "data": {"Q1": 0.04},
        },
    )

    # Legacy props.yaml supplies qubit_frequency for Q2 (internal units GHz)
    _write_yaml(
        params_dir / "props.yaml",
        {
            chip_id: {
                "qubit_frequency": {"Q2": 5.5},
            }
        },
    )

    # Act
    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()
    cp = system.control_params

    # Assert: readout_amplitude is merged: Q0 from legacy, Q1 from per-file, others default
    assert math.isclose(cp.get_readout_amplitude("Q0"), 0.02, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cp.get_readout_amplitude("Q1"), 0.04, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cp.get_readout_amplitude("Q2"), 0.1, rel_tol=0, abs_tol=1e-12)

    # Assert: qubit_frequency merged: per-file for Q0/Q1 (with unit conversion and default),
    # legacy provides Q2 (GHz, no conversion), Q3 remains NaN
    qs = system.quantum_system
    q0 = qs.get_qubit("Q0")
    q1 = qs.get_qubit("Q1")
    q2 = qs.get_qubit("Q2")
    q3 = qs.get_qubit("Q3")
    assert math.isclose(q0.frequency, 5.0, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(q1.frequency, 6.0, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(q2.frequency, 5.5, rel_tol=0, abs_tol=1e-9)
    assert math.isnan(q3.frequency)


def test_override_logs_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """Given per-file overrides, when loading params, then ConfigLoader logs an override warning."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    # Per-file readout_amplitude overrides legacy value for Q0 (legacy is 0.02)
    _write_yaml(
        params_dir / "readout_amplitude.yaml",
        {
            "meta": {},
            "data": {"Q0": 0.03},
        },
    )

    caplog.set_level(logging.WARNING, logger="qubex.system.config_loader")

    _ = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    # Assert a warning was logged indicating override
    messages = [rec.getMessage() for rec in caplog.records]
    assert any(("overrides legacy" in m and "readout_amplitude" in m) for m in messages)


def test_load_param_data_applies_default_when_requested(tmp_path: Path) -> None:
    """Given per-file default values, when defaults are requested, then default values are applied."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    with_default = loader.load_param_data("qubit_frequency", use_default=True)
    without_default = loader.load_param_data("qubit_frequency", use_default=False)

    assert math.isclose(with_default["Q1"], 6.0, rel_tol=0, abs_tol=1e-9)
    assert without_default["Q1"] is None


def test_load_param_data_accepts_qubit_indices_in_per_file_yaml(tmp_path: Path) -> None:
    """Given indexed qubit keys in per-file params, when loading, then ConfigLoader resolves them to labels."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        params_dir / "control_amplitude.yaml",
        {
            "meta": {},
            "data": {0: 0.15, 1: 0.25},
        },
    )
    _write_yaml(
        params_dir / "qubit_frequency.yaml",
        {
            "meta": {"unit": "MHz"},
            "data": {0: 5100, 1: 6200},
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()
    control_parameters = system.control_params

    assert math.isclose(
        control_parameters.get_control_amplitude("Q0"),
        0.15,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        control_parameters.get_control_amplitude("Q1"),
        0.25,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        system.quantum_system.get_qubit("Q0").frequency,
        5.1,
        rel_tol=0,
        abs_tol=1e-9,
    )


def test_load_param_data_accepts_t2_star_ef_yaml(tmp_path: Path) -> None:
    """Given T2* EF per-file params, when loading, then ConfigLoader converts units."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        params_dir / "t2_star_ef.yaml",
        {
            "meta": {"unit": "us"},
            "data": {0: 7.5, 1: None},
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    values = loader.load_param_data("t2_star_ef", use_default=False)

    assert math.isclose(values["Q0"], 7500.0, rel_tol=0, abs_tol=1e-9)
    assert values["Q1"] is None


def test_loader_uses_env_root_defaults_for_shared_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given env-root shared layout, when dirs are omitted, then ConfigLoader loads from that root."""
    root = tmp_path / "qubex-config"
    config_dir = root / "config"
    params_dir = root / "params" / "SYS-A"
    chip_id = "TESTCHIP"
    system_id = "SYS-A"

    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test Chip", "n_qubits": 4}},
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            system_id: {
                "chip_id": chip_id,
                "backend": "quel1",
            }
        },
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            system_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1-1",
                    "read_in": "BOX1-0",
                    "ctrl": ["BOX1-2", "BOX1-4", "BOX1-9", "BOX1-11"],
                    "pump": "BOX1-3",
                }
            ]
        },
    )
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    monkeypatch.setenv("QUBEX_CONFIG_ROOT", str(root))

    loader = ConfigLoader(system_id=system_id)

    assert loader.config_path == config_dir.resolve()
    assert loader.params_path == params_dir.resolve()
    assert loader.system_id == system_id


def test_loader_uses_legacy_system_root_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given legacy nested system layout, when dirs are omitted, then ConfigLoader resolves it."""
    root = tmp_path / "legacy-root"
    config_dir = root / "SYS-A" / "config"
    params_dir = root / "SYS-A" / "params"
    chip_id = "TESTCHIP"
    system_id = "SYS-A"

    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test Chip", "n_qubits": 4}},
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            system_id: {
                "chip_id": chip_id,
                "backend": "quel1",
            }
        },
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            system_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1-1",
                    "read_in": "BOX1-0",
                    "ctrl": ["BOX1-2", "BOX1-4", "BOX1-9", "BOX1-11"],
                    "pump": "BOX1-3",
                }
            ]
        },
    )
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    monkeypatch.delenv("QUBEX_CONFIG_ROOT", raising=False)
    monkeypatch.setattr(
        "qubex.system.config_paths.SHARED_CONFIG_ROOT",
        tmp_path / "opt-root",
    )
    monkeypatch.setattr("qubex.system.config_paths.LEGACY_SHARED_CONFIG_ROOT", root)
    monkeypatch.setattr(
        "qubex.system.config_paths._get_home_dir",
        lambda: tmp_path / "home",
    )

    loader = ConfigLoader(system_id=system_id)

    assert loader.config_path == config_dir.resolve()
    assert loader.params_path == params_dir.resolve()
    assert loader.system_id == system_id


def test_load_param_data_accepts_qubit_indices_in_legacy_yaml(tmp_path: Path) -> None:
    """Given indexed qubit keys in legacy params, when loading, then ConfigLoader resolves them to labels."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        params_dir / "params.yaml",
        {
            chip_id: {
                "readout_amplitude": {0: 0.12, 1: 0.13},
            }
        },
    )
    _write_yaml(
        params_dir / "props.yaml",
        {
            chip_id: {
                "qubit_frequency": {0: 5.1, 1: 5.2},
            }
        },
    )
    (params_dir / "control_amplitude.yaml").unlink()
    (params_dir / "qubit_frequency.yaml").unlink()

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()
    control_parameters = system.control_params

    assert math.isclose(
        control_parameters.get_readout_amplitude("Q0"),
        0.12,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        control_parameters.get_readout_amplitude("Q1"),
        0.13,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        system.quantum_system.get_qubit("Q0").frequency,
        5.1,
        rel_tol=0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        system.quantum_system.get_qubit("Q1").frequency,
        5.2,
        rel_tol=0,
        abs_tol=1e-9,
    )


def test_load_param_data_expands_index_keys_for_144q_labels(tmp_path: Path) -> None:
    """Given indexed qubit keys on a 144-qubit chip, when loading, then labels are zero-padded correctly."""
    chip_id = "TEST144"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"

    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test 144Q Chip", "n_qubits": 144}},
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1-1",
                    "read_in": "BOX1-0",
                    "ctrl": ["BOX1-2", "BOX1-4", "BOX1-9", "BOX1-11"],
                }
            ]
        },
    )
    _write_yaml(
        params_dir / "control_amplitude.yaml",
        {
            "meta": {},
            "data": {0: 0.21, 1: 0.22},
        },
    )
    _write_yaml(params_dir / "params.yaml", {})
    _write_yaml(params_dir / "props.yaml", {})

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    control_parameters = loader.get_experiment_system().control_params

    assert math.isclose(
        control_parameters.get_control_amplitude("Q000"),
        0.21,
        rel_tol=0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        control_parameters.get_control_amplitude("Q001"),
        0.22,
        rel_tol=0,
        abs_tol=1e-12,
    )


def test_load_param_data_requires_structured_yaml(tmp_path: Path) -> None:
    """Given malformed per-file params, when loading params, then ValueError is raised."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(params_dir / "control_amplitude.yaml", {"unexpected": 1})

    with pytest.raises(TypeError, match="Per-file params must be structured"):
        ConfigLoader(
            system_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


def test_load_capture_delay_requires_meta_unit(tmp_path: Path) -> None:
    """Given capture_delay without meta.unit, when loading, then ValueError is raised."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )
    _write_yaml(
        params_dir / "capture_delay.yaml",
        {
            "meta": {},
            "data": {0: 0.8},
        },
    )

    with pytest.raises(ValueError, match=r"capture_delay\.yaml.*meta\.unit"):
        ConfigLoader(
            system_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


def test_load_rejects_quel1_capture_delay_ns_unit(tmp_path: Path) -> None:
    """Given quel1 capture_delay in ns, when loading, then ValueError is raised."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        params_dir / "capture_delay.yaml",
        {
            "meta": {"unit": "ns"},
            "data": {0: 8.0},
        },
    )

    with pytest.raises(ValueError, match=r"capture_delay\.yaml.*quel1.*ndelay"):
        ConfigLoader(
            system_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


def test_load_rejects_quel3_capture_delay_word_file(tmp_path: Path) -> None:
    """Given quel3 capture_delay_word data, when loading, then ValueError is raised."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )
    _write_yaml(
        params_dir / "capture_delay_word.yaml",
        {
            "meta": {"unit": "word"},
            "data": {0: 1},
        },
    )

    with pytest.raises(
        ValueError,
        match=r"capture_delay_word\.yaml.*quel3",
    ):
        ConfigLoader(
            system_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


def test_control_system_box_options_loaded_from_box_yaml(tmp_path: Path) -> None:
    """Given box options in box.yaml, when loading config, then box options are preserved."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"

    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test Chip", "n_qubits": 4, "clock_master": "10.0.0.1"}},
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel1se-riken8",
                "address": "10.0.0.2",
                "adapter": "dummy",
                "options": ["se8_mxfe1_awg1331", "refclk_corrected_mxfe1"],
            }
        },
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1-1",
                    "read_in": "BOX1-0",
                    "ctrl": ["BOX1-3", "BOX1-6", "BOX1-7", "BOX1-8"],
                    "pump": "BOX1-2",
                }
            ]
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            chip_id: {
                "chip_id": chip_id,
                "backend": "quel1",
            }
        },
    )
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()
    box = system.control_system.get_box("BOX1")

    assert box.options == ("se8_mxfe1_awg1331", "refclk_corrected_mxfe1")


def test_control_system_clock_master_prefers_system_yaml(tmp_path: Path) -> None:
    """Given system.yaml and chip.yaml clock-master values, when loading control system config, then system.yaml value is used."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": "quel1",
            "quel1": {"clock_master": "10.0.0.9"},
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()

    assert system.control_system.clock_master_address == "10.0.0.9"


def test_control_system_allows_missing_clock_master_address(tmp_path: Path) -> None:
    """Given no clock-master config, when loading QuEL-1 control system, then clock master remains unset."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test Chip", "n_qubits": 4}},
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
        autoload=False,
    )

    loader.load()

    assert loader.get_experiment_system().control_system.clock_master_address is None


def test_config_loader_autoload_false_requires_explicit_load(tmp_path: Path) -> None:
    """Given autoload disabled, when accessing system before load, then RuntimeError is raised."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
        autoload=False,
    )

    with pytest.raises(RuntimeError, match="call `load\\(\\)` first"):
        loader.get_experiment_system()

    loader.load()

    system = loader.get_experiment_system()
    assert system is not None


def test_load_uses_wiring_yaml_for_quel3_backend(tmp_path: Path) -> None:
    """Given quel3 backend, when loading, then ConfigLoader uses wiring.yaml."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"

    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test Chip", "n_qubits": 4, "clock_master": "10.0.0.1"}},
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    with pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"):
        loader = ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
            autoload=False,
        )
    loader.load()

    assert loader.backend_kind == BACKEND_KIND_QUEL3
    assert loader.wiring_file == "wiring.yaml"


def test_backend_runtime_config_returns_selected_backend_section(
    tmp_path: Path,
) -> None:
    """Given backend runtime settings, when loading, then ConfigLoader exposes that section."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    runtime_config = {
        "endpoint": "192.0.2.10",
        "port": 50052,
        "client_mode": "server",
    }

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL3,
            BACKEND_KIND_QUEL3: runtime_config,
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    loaded_config = loader.backend_runtime_config
    loaded_config["endpoint"] = "mutated"

    assert loaded_config != loader.backend_runtime_config
    assert loader.backend_runtime_config == runtime_config


def test_backend_runtime_config_excludes_scoped_app_configs(
    tmp_path: Path,
) -> None:
    """Given backend app configs, when loading, then runtime config omits them."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    runtime_config = {
        "endpoint": "192.0.2.10",
        "port": 50052,
        "experiment": {"sweep_execution": "batch"},
        "measurement": {"schedule_packing": {"enabled": True}},
    }

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL3,
            BACKEND_KIND_QUEL3: runtime_config,
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    assert loader.backend_runtime_config == {
        "endpoint": "192.0.2.10",
        "port": 50052,
    }


def test_experiment_config_returns_top_level_experiment_section(
    tmp_path: Path,
) -> None:
    """Given experiment settings, when loading, then ConfigLoader exposes that section."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    experiment_config = {"sweep_execution": "batch"}

    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL1,
            "experiment": experiment_config,
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    loaded_config = loader.experiment_config
    loaded_config["sweep_execution"] = "sequential"

    assert loaded_config != loader.experiment_config
    assert loader.experiment_config == experiment_config
    assert loader.backend_runtime_config == {}


def test_experiment_config_merges_selected_backend_section(
    tmp_path: Path,
) -> None:
    """Given backend experiment settings, ConfigLoader should merge them last."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL3,
            "experiment": {
                "sweep_execution": "sequential",
                "analysis": {"enabled": True, "mode": "quick"},
            },
            BACKEND_KIND_QUEL3: {
                "experiment": {
                    "sweep_execution": "batch",
                    "analysis": {"mode": "full"},
                }
            },
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    assert loader.experiment_config == {
        "sweep_execution": "batch",
        "analysis": {"enabled": True, "mode": "full"},
    }


def test_measurement_config_rejects_non_mapping_config(
    tmp_path: Path,
) -> None:
    """Given non-mapping measurement config, ConfigLoader should reject it."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL3,
            "measurement": True,
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    with pytest.raises(TypeError):
        _ = loader.measurement_config


def test_measurement_config_rejects_non_mapping_backend_config(
    tmp_path: Path,
) -> None:
    """Given non-mapping backend measurement config, ConfigLoader should reject it."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL3,
            BACKEND_KIND_QUEL3: {"measurement": True},
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    with pytest.raises(TypeError, match="quel3\\.measurement"):
        _ = loader.measurement_config


def test_measurement_config_returns_top_level_measurement_section(
    tmp_path: Path,
) -> None:
    """Given measurement config, ConfigLoader should expose a copy of it."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    measurement_config = {
        "schedule_packing": {
            "enabled": True,
            "max_repeated_timeline_duration_ns": 20_000_000_000,
        }
    }

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL3,
            "measurement": measurement_config,
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    loaded_config = loader.measurement_config
    loaded_config["schedule_packing"] = {}

    assert loaded_config != loader.measurement_config
    assert loader.measurement_config == measurement_config


def test_measurement_config_merges_selected_backend_section(
    tmp_path: Path,
) -> None:
    """Given backend measurement settings, ConfigLoader should merge them last."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": BACKEND_KIND_QUEL3,
            "measurement": {
                "schedule_packing": {
                    "enabled": True,
                    "max_repeated_timeline_duration_ns": 20_000_000_000,
                },
                "export": {"enabled": True},
            },
            BACKEND_KIND_QUEL3: {
                "measurement": {
                    "schedule_packing": {
                        "enabled": False,
                    }
                }
            },
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    assert loader.measurement_config == {
        "schedule_packing": {
            "enabled": False,
            "max_repeated_timeline_duration_ns": 20_000_000_000,
        },
        "export": {"enabled": True},
    }


def test_load_configures_quel3_readout_without_lo(tmp_path: Path) -> None:
    """Given quel3 backend, when loading, then readout ports are configured without LO."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    experiment_system = loader.get_experiment_system()
    control_system = experiment_system.control_system
    read_out_port = control_system.get_gen_port("BOX1", 1)
    read_in_port = control_system.get_cap_port("BOX1", 0)

    assert read_out_port.sideband is None
    assert read_out_port.lo_freq is None
    assert read_in_port.lo_freq is None


def test_load_allows_quel3_box_without_address_or_adapter(tmp_path: Path) -> None:
    """Given quel3 box yaml without address or adapter, when loading, then configuration still succeeds."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    box = loader.get_experiment_system().control_system.get_box("BOX1")

    assert box.address == ""
    assert box.adapter == ""


def test_load_requires_address_for_non_quel3_box(tmp_path: Path) -> None:
    """Given non-quel3 box yaml without address, when loading, then ConfigLoader raises KeyError."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel1-a",
                "adapter": "dummy",
            }
        },
    )

    with pytest.raises(
        KeyError,
        match=r"requires `address` in `box\.yaml`",
    ):
        ConfigLoader(
            system_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


@pytest.mark.parametrize(
    ("frequency_margins", "readout_margin", "reset_margin"),
    [
        ({}, 0.15, 0.1),
        ({"READ": 0.2, "CTRL_FH": 0.3}, 0.2, 0.1),
        ({"CTRL_RESET": 0.25}, 0.15, 0.25),
    ],
)
def test_load_resolves_quel3_control_parameters_with_quel3_defaults(
    tmp_path: Path,
    frequency_margins: dict[str, float],
    readout_margin: float,
    reset_margin: float,
) -> None:
    """Given quel3 backend, when loading control parameters, then quel3 defaults are materialized."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        params_dir / "frequency_margin.yaml",
        {
            "meta": {"unit": "GHz"},
            "data": frequency_margins,
        },
    )

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    control_parameters = loader.get_experiment_system().control_params

    assert control_parameters.get_control_amplitude("Q3") == pytest.approx(
        DEFAULT_QUEL3_CONTROL_AMPLITUDE
    )
    assert control_parameters.get_readout_amplitude("Q1") == pytest.approx(
        DEFAULT_QUEL3_READOUT_AMPLITUDE
    )
    assert control_parameters.get_frequency_margin("READ") == pytest.approx(
        readout_margin, rel=0, abs=1e-12
    )
    assert control_parameters.get_frequency_margin("CTRL_GE") == pytest.approx(
        0.5, rel=0, abs=1e-12
    )
    assert control_parameters.frequency_margin["CTRL_RESET"] == pytest.approx(
        reset_margin
    )
    assert control_parameters.control_vatt["Q0"] is None
    assert control_parameters.readout_vatt[0] is None
    assert control_parameters.capture_delay[0] is None
    with pytest.raises(ValueError, match="Control VATT"):
        control_parameters.get_control_vatt("Q0")
    with pytest.raises(ValueError, match="Readout VATT"):
        control_parameters.get_readout_vatt(0)
    with pytest.raises(ValueError, match="Capture delay"):
        control_parameters.get_capture_delay(0)
    assert control_parameters.get_pump_frequency(1) == pytest.approx(
        DEFAULT_QUEL3_PUMP_FREQUENCY_GHZ
    )
    assert control_parameters.has_optimal_voltage(1) is False


def test_load_preserves_quel3_capture_delay_ns_without_ndelay_side_effect(
    tmp_path: Path,
) -> None:
    """Given quel3 capture_delay in ns, when loading, then control params keep ns and capture ports do not set ndelay."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )
    _write_yaml(
        params_dir / "capture_delay.yaml",
        {
            "meta": {"unit": "ns"},
            "data": {0: 0.8},
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    system = loader.get_experiment_system()

    assert system.control_params.capture_delay[0] == pytest.approx(0.8)
    assert system.wiring_info.read_in[0][1].channels[0].ndelay is None


def test_load_resolves_r8_pump_frequency_with_r8_default(tmp_path: Path) -> None:
    """Given R8 boxes, when loading control parameters, then pump frequency defaults to 6.0 GHz."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel1se-riken8",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1-1",
                    "read_in": "BOX1-0",
                    "ctrl": ["BOX1-3", "BOX1-6", "BOX1-7", "BOX1-8"],
                    "pump": "BOX1-2",
                }
            ]
        },
    )
    _write_yaml(
        params_dir / "jpa_params.yaml",
        {
            "meta": {},
            "data": {
                0: None,
            },
        },
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    control_parameters = loader.get_experiment_system().control_params

    assert control_parameters.get_pump_frequency(0) == pytest.approx(6.0)


def test_r8_awg1331_with_ge_ef_cr_uses_prefix_layouts(tmp_path: Path) -> None:
    """Given awg1331 and ge-ef-cr, when building targets, then 1-channel ports keep GE and 3-channel ports keep GE/EF/CR."""
    system = _load_r8_experiment_system(
        tmp_path,
        awg_option="se8_mxfe1_awg1331",
        configuration_mode="ge-ef-cr",
    )

    assert "Q0" in system.gen_targets
    assert "Q0-ef" not in system.gen_targets
    assert "Q0-CR" not in system.gen_targets
    _assert_target_channel(system, "Q0", port_number=6, channel_number=0)

    _assert_target_channel(system, "Q1", port_number=7, channel_number=0)
    _assert_target_channel(system, "Q1-ef", port_number=7, channel_number=1)
    _assert_target_channel(system, "Q1-CR", port_number=7, channel_number=2)

    _assert_target_channel(system, "Q2", port_number=8, channel_number=0)
    _assert_target_channel(system, "Q2-ef", port_number=8, channel_number=1)
    _assert_target_channel(system, "Q2-CR", port_number=8, channel_number=2)

    assert "Q3" in system.gen_targets
    assert "Q3-ef" not in system.gen_targets
    assert "Q3-CR" not in system.gen_targets
    _assert_target_channel(system, "Q3", port_number=9, channel_number=0)


def test_r8_awg1331_with_ge_ef_fh_uses_fh_channel(tmp_path: Path) -> None:
    """Given awg1331 and ge-ef-fh, when building targets, then channel 2 is FH."""
    system = _load_r8_experiment_system(
        tmp_path,
        awg_option="se8_mxfe1_awg1331",
        configuration_mode="ge-ef-fh",
    )

    assert "Q0" in system.gen_targets
    assert "Q0-ef" not in system.gen_targets
    assert "Q0-fh" not in system.gen_targets
    _assert_target_channel(system, "Q0", port_number=6, channel_number=0)

    _assert_target_channel(system, "Q1", port_number=7, channel_number=0)
    _assert_target_channel(system, "Q1-ef", port_number=7, channel_number=1)
    _assert_target_channel(system, "Q1-fh", port_number=7, channel_number=2)
    assert system.resolve_fh_label("Q1") == "Q1-fh"
    assert "Q1-CR" not in system.gen_targets


def test_r8_awg1331_with_ge_cr_cr_keeps_two_cr_channels(tmp_path: Path) -> None:
    """Given awg1331 and ge-cr-cr, when building targets, then 3-channel ports dedicate both extra channels to CR targets."""
    system = _load_r8_experiment_system(
        tmp_path,
        awg_option="se8_mxfe1_awg1331",
        configuration_mode="ge-cr-cr",
    )

    _assert_target_channel(system, "Q1", port_number=7, channel_number=0)
    _assert_target_channel(system, "Q1-CR", port_number=7, channel_number=1)
    assert "Q1-ef" not in system.gen_targets

    cr_channels = {
        system.get_target(f"Q1-{spectator.label}").channel.number
        for spectator in system.get_spectator_qubits("Q1")
    }
    assert cr_channels == {1, 2}

    assert "Q0-CR" not in system.gen_targets
    assert "Q3-CR" not in system.gen_targets


@pytest.mark.parametrize(
    ("configuration_mode", "expected_extra_label", "missing_label"),
    [
        ("ge-ef-cr", "Q0-ef", "Q0-CR"),
        ("ge-cr-cr", "Q0-CR", "Q0-ef"),
    ],
)
def test_r8_awg2222_uses_two_channel_prefix_for_each_mode(
    tmp_path: Path,
    configuration_mode: ConfigurationMode,
    expected_extra_label: str,
    missing_label: str,
) -> None:
    """Given awg2222, when building targets, then each control port keeps the 2-channel prefix of the requested mode."""
    system = _load_r8_experiment_system(
        tmp_path,
        awg_option="se8_mxfe1_awg2222",
        configuration_mode=configuration_mode,
    )

    _assert_target_channel(system, "Q0", port_number=6, channel_number=0)
    _assert_target_channel(
        system, expected_extra_label, port_number=6, channel_number=1
    )
    assert missing_label not in system.gen_targets

    _assert_target_channel(system, "Q1", port_number=7, channel_number=0)
    _assert_target_channel(
        system, f"Q1{expected_extra_label[2:]}", port_number=7, channel_number=1
    )
    assert f"Q1{missing_label[2:]}" not in system.gen_targets

    _assert_target_channel(system, "Q2", port_number=8, channel_number=0)
    _assert_target_channel(
        system, f"Q2{expected_extra_label[2:]}", port_number=8, channel_number=1
    )
    assert f"Q2{missing_label[2:]}" not in system.gen_targets

    _assert_target_channel(system, "Q3", port_number=9, channel_number=0)
    _assert_target_channel(
        system, f"Q3{expected_extra_label[2:]}", port_number=9, channel_number=1
    )
    assert f"Q3{missing_label[2:]}" not in system.gen_targets


def test_r8_awg2222_with_ge_ef_fh_shares_second_channel_for_ef_and_fh(
    tmp_path: Path,
) -> None:
    """Given awg2222 and ge-ef-fh, then EF and FH share channel 1."""
    system = _load_r8_experiment_system(
        tmp_path,
        awg_option="se8_mxfe1_awg2222",
        configuration_mode="ge-ef-fh",
    )

    for qubit, port_number in {
        "Q0": 6,
        "Q1": 7,
        "Q2": 8,
        "Q3": 9,
    }.items():
        ge = system.get_target(qubit)
        ef = system.get_target(f"{qubit}-ef")
        fh = system.get_target(f"{qubit}-fh")

        assert ge.channel.port.number == port_number
        assert ge.channel.number == 0
        assert ef.channel.port.number == port_number
        assert ef.channel.number == 1
        assert fh.channel is ef.channel
        assert ef.fine_frequency == fh.fine_frequency
        assert ef.frequency != fh.frequency
        assert ef.awg_frequency != fh.awg_frequency
        assert system.resolve_fh_label(qubit) == f"{qubit}-fh"

    assert "Q0-CR" not in system.gen_targets


@pytest.fixture
def quel3_wiring_config(tmp_path: Path) -> tuple[Path, Path, str]:
    """Provide a minimal QuEL-3 configuration for wiring tests."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "box.yaml",
        {"BOX1": {"name": "Box One", "type": "quel3"}},
    )
    _write_system_catalog(
        config_dir, system_id=chip_id, chip_id=chip_id, backend=BACKEND_KIND_QUEL3
    )
    return config_dir, params_dir, chip_id


@pytest.mark.parametrize("port_number", [3, 10])
@pytest.mark.parametrize("separator", [":", "-"])
def test_quel3_pump_port_wired_as_control_creates_qubit_targets(
    quel3_wiring_config: tuple[Path, Path, str], port_number: int, separator: str
) -> None:
    """A QuEL-3 pump-capable port wired as control should create qubit targets."""
    config_dir, params_dir, chip_id = quel3_wiring_config
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1:1",
                    "read_in": "BOX1:0",
                    "ctrl": [
                        f"BOX1{separator}{port_number}",
                        "BOX1:4",
                        "BOX1:9",
                        "BOX1:11",
                    ],
                    "pump": f"BOX1:{10 if port_number == 3 else 3}",
                }
            ]
        },
    )
    system = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir
    ).get_experiment_system()

    assert "Q0" in {target.qubit for target in system.ge_targets}
    port = system.control_system.get_gen_port("BOX1", port_number)
    assert port.type == PortType.CTRL
    assert system.get_target("Q0").channel.port is port
    assert ".CTRL" in port.id
    assert all(channel.id.startswith(port.id) for channel in port.channels)
    assert len({port.id for port in system.boxes[0].ports}) == len(
        system.boxes[0].ports
    )
    assert system.boxes[0].pump_ports[0].number == (10 if port_number == 3 else 3)
    configuration = Quel3TargetDeployPlanner().build_configuration(
        experiment_system=system, box_ids=["BOX1"], target_labels=["Q0"]
    )
    assert len(configuration.instruments) == 1
    assert configuration.instruments[0].port_id == f"BOX1:tx_p{port_number:02d}"
    assert configuration.instruments[0].role == "TRANSMITTER"


def test_quel3_both_pump_ports_can_be_used_as_control(
    quel3_wiring_config: tuple[Path, Path, str],
) -> None:
    """Both pump-capable ports should support control with distinct port and channel IDs."""
    config_dir, params_dir, chip_id = quel3_wiring_config
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1:1",
                    "read_in": "BOX1:0",
                    "ctrl": ["BOX1:3", "BOX1:10", "BOX1:9", "BOX1:11"],
                }
            ]
        },
    )
    system = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir
    ).get_experiment_system()

    assert {target.qubit for target in system.ge_targets} >= {"Q0", "Q1"}
    ports = system.boxes[0].ports
    assert len({port.id for port in ports}) == len(ports)
    channels = [channel for port in ports for channel in port.channels]
    assert len({channel.id for channel in channels}) == len(channels)
    assert system.boxes[0].pump_ports == []


@pytest.mark.parametrize("pump", [None, "BOX1:3", "BOX1:10"])
def test_quel3_pump_ports_keep_default_role(
    quel3_wiring_config: tuple[Path, Path, str], pump: str | None
) -> None:
    """QuEL-3 pump ports should retain their default role unless wired as control."""
    config_dir, params_dir, chip_id = quel3_wiring_config
    _write_yaml(
        config_dir / "wiring.yaml",
        {
            chip_id: [
                {
                    "mux": 0,
                    "read_out": "BOX1:1",
                    "read_in": "BOX1:0",
                    "ctrl": ["BOX1:2", "BOX1:4", "BOX1:9", "BOX1:11"],
                    "pump": pump,
                }
            ]
        },
    )
    system = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir
    ).get_experiment_system()

    assert {port.number for port in system.boxes[0].pump_ports} == {3, 10}
    if pump is not None:
        pump_port = system.wiring_info.pump[0][1]
        assert any(
            target.is_pump and target.channel.port is pump_port
            for target in system.gen_targets.values()
        )


@pytest.mark.parametrize("port_number", [3, 10])
@pytest.mark.parametrize("other_mux", [False, True])
def test_quel3_rejects_port_used_for_both_control_and_pump(
    quel3_wiring_config: tuple[Path, Path, str], port_number: int, other_mux: bool
) -> None:
    """A QuEL-3 port assigned to both control and pump should fail across mux rows."""
    config_dir, params_dir, chip_id = quel3_wiring_config
    rows = [
        {
            "mux": 0,
            "read_out": "BOX1:1",
            "read_in": "BOX1:0",
            "ctrl": [f"BOX1:{port_number}", "BOX1:4", "BOX1:9", "BOX1:11"],
        }
    ]
    if other_mux:
        _write_yaml(
            config_dir / "chip.yaml",
            {chip_id: {"name": "Test Chip", "n_qubits": 16}},
        )
        rows.append(
            {
                "mux": 1,
                "read_out": "BOX1:8",
                "read_in": "BOX1:7",
                "ctrl": ["BOX1:14", "BOX1:15", "BOX1:16", "BOX1:17"],
            }
        )
    rows[-1]["pump"] = f"BOX1-{port_number}"
    _write_yaml(config_dir / "wiring.yaml", {chip_id: rows})

    with pytest.raises(ValueError, match=rf"BOX1:{port_number}.*ctrl.*pump"):
        ConfigLoader(system_id=chip_id, config_dir=config_dir, params_dir=params_dir)


def test_quel3_target_registry_is_independent_of_configuration_mode(
    tmp_path: Path,
) -> None:
    """Given QuEL-3 backend, when rebuilding registry with different modes, then logical FH targets stay unchanged."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    experiment_system = loader.get_experiment_system()

    ge_cr_cr_labels = set(experiment_system.gen_targets)
    ge_ef_cr_labels = set(
        experiment_system._build_target_registry(mode="ge-ef-cr").gen_targets  # noqa: SLF001
    )

    assert ge_cr_cr_labels == ge_ef_cr_labels
    assert "Q1-fh" in ge_cr_cr_labels


def test_quel3_control_targets_share_one_logical_channel_per_port(
    tmp_path: Path,
) -> None:
    """Given QuEL-3 backend, when building targets, then one port reuses one logical channel for GE, EF, FH, and CR."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)

    _write_yaml(
        config_dir / "box.yaml",
        {
            "BOX1": {
                "name": "Box One",
                "type": "quel3",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    experiment_system = loader.get_experiment_system()

    ge_target = experiment_system.get_target("Q1")
    ef_target = experiment_system.get_target("Q1-ef")
    fh_target = experiment_system.get_target("Q1-fh")
    default_cr_target = experiment_system.get_target("Q1-CR")
    pair_cr_label = next(
        label
        for label in experiment_system.gen_targets
        if label.startswith("Q1-") and label not in {"Q1-CR", "Q1-ef", "Q1-fh"}
    )
    pair_cr_target = experiment_system.get_target(pair_cr_label)

    assert experiment_system.resolve_fh_label("Q1") == "Q1-fh"
    assert ge_target.channel.id == ef_target.channel.id
    assert ge_target.channel.id == fh_target.channel.id
    assert ge_target.channel.id == default_cr_target.channel.id
    assert ge_target.channel.id == pair_cr_target.channel.id


def test_build_target_registry_does_not_mutate_port_state(tmp_path: Path) -> None:
    """Given configured system, when rebuilding target registry, then port state remains unchanged."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    experiment_system = loader.get_experiment_system()
    read_out_port = experiment_system.control_system.get_gen_port("BOX1", 1)
    read_in_port = experiment_system.control_system.get_cap_port("BOX1", 0)

    read_out_snapshot = (
        read_out_port.lo_freq,
        read_out_port.cnco_freq,
        read_out_port.sideband,
        read_out_port.channels[0].fnco_freq,
        read_out_port.rfswitch,
    )
    read_in_snapshot = (
        read_in_port.lo_freq,
        read_in_port.cnco_freq,
        tuple(channel.fnco_freq for channel in read_in_port.channels),
        read_in_port.rfswitch,
    )

    _ = experiment_system._build_target_registry(mode="ge-cr-cr")  # noqa: SLF001

    assert (
        read_out_port.lo_freq,
        read_out_port.cnco_freq,
        read_out_port.sideband,
        read_out_port.channels[0].fnco_freq,
        read_out_port.rfswitch,
    ) == read_out_snapshot
    assert (
        read_in_port.lo_freq,
        read_in_port.cnco_freq,
        tuple(channel.fnco_freq for channel in read_in_port.channels),
        read_in_port.rfswitch,
    ) == read_in_snapshot


def test_configure_updates_port_state_before_target_registry_rebuild(
    tmp_path: Path,
) -> None:
    """Given modified ports, when configuring, then port state is recomputed and applied."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    experiment_system = loader.get_experiment_system()
    read_out_port = experiment_system.control_system.get_gen_port("BOX1", 1)
    read_in_port = experiment_system.control_system.get_cap_port("BOX1", 0)

    read_out_port.lo_freq = None
    read_out_port.cnco_freq = None
    read_out_port.channels[0].fnco_freq = None
    read_in_port.lo_freq = None
    read_in_port.cnco_freq = None
    for channel in read_in_port.channels:
        channel.fnco_freq = None

    with pytest.warns(
        DeprecationWarning,
        match=r"Use `SystemManager\.load\(\.\.\., configuration_mode=\.\.\.\)` to rebuild configuration\.",
    ):
        experiment_system.configure(mode="ge-cr-cr")

    assert read_out_port.lo_freq is not None
    assert read_out_port.cnco_freq is not None
    assert read_out_port.channels[0].fnco_freq is not None
    assert read_in_port.lo_freq is not None
    assert read_in_port.cnco_freq is not None
    assert all(channel.fnco_freq is not None for channel in read_in_port.channels)


def test_configure_initializes_monitor_ports_for_quel1(tmp_path: Path) -> None:
    """Given QuEL-1 system init, when building ports, then monitor input has initial frequencies."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )
    experiment_system = loader.get_experiment_system()
    box = experiment_system.control_system.get_box("BOX1")
    monitor_out_port = next(
        port for port in box.ports if port.type == PortType.MNTR_OUT
    )
    monitor_in_port = next(port for port in box.ports if port.type == PortType.MNTR_IN)
    assert isinstance(monitor_out_port, GenPort)
    assert isinstance(monitor_in_port, CapPort)

    assert monitor_out_port.lo_freq is None
    assert monitor_out_port.cnco_freq is None
    assert all(channel.fnco_freq is None for channel in monitor_out_port.channels)
    assert monitor_out_port.rfswitch == "pass"
    assert monitor_in_port.lo_freq == DEFAULT_LO_FREQUENCY_HZ
    assert monitor_in_port.cnco_freq == DEFAULT_CNCO_FREQUENCY_HZ
    assert all(
        channel.fnco_freq == DEFAULT_FNCO_FREQUENCY_HZ
        for channel in monitor_in_port.channels
    )
    assert all(
        channel.ndelay == DEFAULT_CAPTURE_DELAY for channel in monitor_in_port.channels
    )
    assert monitor_in_port.rfswitch == "open"


def test_load_raises_for_system_chip_id_mismatch(tmp_path: Path) -> None:
    """Given mismatched system chip id, when loading, then ConfigLoader raises ValueError."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"

    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test Chip", "n_qubits": 4, "clock_master": "10.0.0.1"}},
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": "OTHER", "backend": BACKEND_KIND_QUEL1},
    )
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    with pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"):
        loader = ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
            autoload=False,
        )

    with pytest.raises(ValueError, match="chip_id mismatch"):
        loader.load()


def test_load_backend_override_takes_precedence_over_system_backend(
    tmp_path: Path,
) -> None:
    """Given explicit backend override, when loading, then ConfigLoader selects override backend kind."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"

    _write_yaml(
        config_dir / "chip.yaml",
        {chip_id: {"name": "Test Chip", "n_qubits": 4, "clock_master": "10.0.0.1"}},
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": BACKEND_KIND_QUEL3},
    )
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    with pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"):
        loader = ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
            autoload=False,
        )
    loader.load(backend_kind=BACKEND_KIND_QUEL1)

    assert loader.backend_kind == BACKEND_KIND_QUEL1
    assert loader.wiring_file == "wiring.yaml"


def test_load_uses_system_yaml_backend_and_ignores_chip_yaml_backend(
    tmp_path: Path,
) -> None:
    """Given backend in system.yaml and chip.yaml, when loading, then system.yaml value is selected."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"
    config_dir.mkdir(parents=True)
    _write_yaml(
        config_dir / "chip.yaml",
        {
            chip_id: {
                "name": "Test Chip",
                "n_qubits": 4,
                "backend": "unknown",
                "clock_master": "10.0.0.1",
            }
        },
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": "quel3"},
    )
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    with pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"):
        loader = ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
            autoload=False,
        )
    loader.load()

    assert loader.backend_kind == "quel3"


def test_load_ignores_chip_yaml_backend_when_system_yaml_is_missing(
    tmp_path: Path,
) -> None:
    """Given backend only in chip.yaml, when loading, then quel1 default is selected."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"
    config_dir.mkdir(parents=True)
    _write_yaml(
        config_dir / "chip.yaml",
        {
            chip_id: {
                "name": "Test Chip",
                "n_qubits": 4,
                "backend": "quel3",
                "clock_master": "10.0.0.1",
            }
        },
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    with pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"):
        loader = ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
            autoload=False,
        )
    loader.load()

    assert loader.backend_kind == "quel1"


def test_load_allows_system_id_when_system_yaml_is_missing(tmp_path: Path) -> None:
    """Given system_id without system.yaml, when loading, then chip-scoped config still loads."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"
    config_dir.mkdir(parents=True)
    _write_yaml(
        config_dir / "chip.yaml",
        {
            chip_id: {
                "name": "Test Chip",
                "n_qubits": 4,
                "clock_master": "10.0.0.1",
            }
        },
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
        autoload=False,
    )
    loader.load()

    assert loader.system_id == chip_id
    assert loader.chip_id == chip_id
    assert loader.backend_kind == "quel1"


def test_load_defaults_to_quel1_when_not_configured(
    tmp_path: Path,
) -> None:
    """Given no backend config, when loading, then quel1 is selected."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"
    config_dir.mkdir(parents=True)
    _write_yaml(
        config_dir / "chip.yaml",
        {
            chip_id: {
                "name": "Test Chip",
                "n_qubits": 4,
                "clock_master": "10.0.0.1",
            }
        },
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    with pytest.warns(DeprecationWarning, match="`chip_id` is deprecated"):
        loader = ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
            autoload=False,
        )
    loader.load()

    assert loader.backend_kind == "quel1"


def test_load_raises_for_unknown_backend_value_in_system_yaml(
    tmp_path: Path,
) -> None:
    """Given unknown backend in system.yaml, when loading, then ValueError is raised."""
    chip_id = "TESTCHIP"
    config_dir = tmp_path / "config"
    params_dir = tmp_path / "params"
    config_dir.mkdir(parents=True)
    _write_yaml(
        config_dir / "chip.yaml", {chip_id: {"name": "Test Chip", "n_qubits": 4}}
    )
    _write_yaml(
        config_dir / "box.yaml",
        {
            "unit-a": {
                "name": "Unit A",
                "type": "quel1-a",
                "address": "10.0.0.2",
                "adapter": "dummy",
            }
        },
    )
    _write_yaml(config_dir / "wiring.yaml", {chip_id: []})
    _write_yaml(
        config_dir / "system.yaml",
        {"schema_version": 1, "chip_id": chip_id, "backend": "unknown"},
    )
    _write_yaml(params_dir / "props.yaml", {})
    _write_yaml(params_dir / "params.yaml", {})

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
        autoload=False,
    )

    with pytest.raises(ValueError, match="Unsupported backend"):
        loader.load()


def test_load_uses_quel3_system_loader_when_backend_is_quel3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given quel3 backend config, when loading, then ConfigLoader delegates assembly to Quel3SystemLoader."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "system.yaml",
        {
            "schema_version": 1,
            "chip_id": chip_id,
            "backend": "quel3",
        },
    )
    called: list[str] = []

    class _FailQuel1SystemLoader:
        def __init__(self) -> None:
            raise AssertionError(
                "Quel1SystemLoader must not be used for quel3 backend."
            )

    class _FakeQuel3SystemLoader:
        def resolve_clock_master_address(self, **_: object) -> str | None:
            called.append("clock")
            return None

        def load_control_system(self, **_: object) -> object:
            called.append("control")
            return None

        def load_wiring_info(self, **_: object) -> object:
            called.append("wiring")
            return None

    monkeypatch.setattr(
        "qubex.system.config_loader.Quel1SystemLoader",
        _FailQuel1SystemLoader,
    )
    monkeypatch.setattr(
        "qubex.system.config_loader.Quel3SystemLoader",
        _FakeQuel3SystemLoader,
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
        autoload=False,
    )
    loader.load()

    assert called == ["clock", "control", "wiring"]


def test_load_uses_quel1_system_loader_when_backend_is_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given no backend config, when loading, then ConfigLoader delegates assembly to Quel1SystemLoader."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    called: list[str] = []

    class _FakeQuel1SystemLoader:
        def resolve_clock_master_address(self, **_: object) -> str | None:
            called.append("clock")
            return None

        def load_control_system(self, **_: object) -> object:
            called.append("control")
            return None

        def load_wiring_info(self, **_: object) -> object:
            called.append("wiring")
            return None

    class _FailQuel3SystemLoader:
        def __init__(self) -> None:
            raise AssertionError("Quel3SystemLoader must not be used by default.")

    monkeypatch.setattr(
        "qubex.system.config_loader.Quel1SystemLoader",
        _FakeQuel1SystemLoader,
    )
    monkeypatch.setattr(
        "qubex.system.config_loader.Quel3SystemLoader",
        _FailQuel3SystemLoader,
    )

    loader = ConfigLoader(
        system_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
        autoload=False,
    )
    loader.load()

    assert called == ["clock", "control", "wiring"]


def test_external_devices_config_loads_dc_controller_profiles(
    tmp_path: Path,
) -> None:
    """External device settings should expose resolved DC voltage profiles."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "chip.yaml",
        {
            chip_id: {
                "name": "Test Chip",
                "n_qubits": 16,
                "clock_master": "10.0.0.1",
            }
        },
    )
    _write_yaml(
        config_dir / "external_devices.yaml",
        {
            "devices": {
                "ONS1": {
                    "driver": "ons61797",
                    "params": {"port": "/dev/system-dc"},
                    "channels": [1, 2],
                },
            },
            "wiring": [
                {"mux": 0, "bias": "ONS1-1"},
                {"mux": 1, "bias": "ONS1-2"},
            ],
            "settings": {
                "ramp": {
                    "rate_v_per_s": 0.1,
                    "step_size_v": 0.01,
                    "wait_s": 0.1,
                },
                "readback": {
                    "tolerance_v": 0.001,
                    "max_attempts": 5,
                },
                "overrides": [
                    {
                        "mux": 1,
                        "ramp": {"rate_v_per_s": 0.05},
                        "readback": {"tolerance_v": 0.002},
                    },
                ],
            },
        },
    )

    loader = ConfigLoader(
        chip_id=chip_id,
        config_dir=config_dir,
        params_dir=params_dir,
    )

    controller = loader.external_devices_config.dc_voltage.controller
    assert controller.driver == "ons61797"
    assert controller.params == {"port": "/dev/system-dc"}
    assert controller.device_id == "ONS1"
    assert controller.resolve_voltage_profile(0).channel == 1
    assert controller.resolve_voltage_profile(0).ramp_rate_v_per_s == pytest.approx(0.1)
    assert controller.resolve_voltage_profile(0).readback_tolerance_v == pytest.approx(
        0.001
    )
    assert controller.resolve_voltage_profile(0).max_set_attempts == 5
    assert controller.resolve_voltage_profile(1).channel == 2
    assert controller.resolve_voltage_profile(1).ramp_rate_v_per_s == pytest.approx(
        0.05
    )
    assert controller.resolve_voltage_profile(1).readback_tolerance_v == pytest.approx(
        0.002
    )


def test_external_devices_config_defaults_when_missing(
    tmp_path: Path,
) -> None:
    """Missing external device settings should expose a default JPA controller."""
    config_dir, params_dir, _ = _make_minimal_files(tmp_path)

    loader = ConfigLoader(
        chip_id="TESTCHIP",
        config_dir=config_dir,
        params_dir=params_dir,
    )

    controller = loader.external_devices_config.dc_voltage.controller
    assert controller.driver == "ons61797"
    assert controller.params == {}
    with pytest.raises(ValueError, match=r"Mux 6 has no DC voltage wiring"):
        controller.resolve_voltage_profile(6)


def test_external_devices_config_rejects_unknown_mux(tmp_path: Path) -> None:
    """External device wiring should reference a mux in the quantum system."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "external_devices.yaml",
        {
            "devices": {"ONS1": {"driver": "ons61797"}},
            "wiring": [{"mux": 99, "bias": "ONS1-1"}],
        },
    )

    with pytest.raises(
        ValueError,
        match=r"External device wiring references unknown mux 99",
    ):
        ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("ramp", "rate_v_per_s"), 0.0, "rate_v_per_s.*positive"),
        (("ramp", "rate_v_per_s"), float("nan"), "rate_v_per_s.*finite"),
        (("ramp", "step_size_v"), float("inf"), "step_size_v.*finite"),
        (("ramp", "wait_s"), float("-inf"), "wait_s.*finite"),
        (("reset_voltage",), float("inf"), "reset_voltage.*finite"),
        (("readback", "tolerance_v"), -0.1, "tolerance_v.*non-negative"),
        (("readback", "tolerance_v"), float("inf"), "tolerance_v.*finite"),
        (("readback", "max_attempts"), 0, "max_attempts.*positive"),
    ],
)
def test_external_devices_config_rejects_invalid_control_values(
    tmp_path: Path,
    path: tuple[str, ...],
    value: object,
    match: str,
) -> None:
    """Invalid nested DC control values should be rejected."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    controller: dict[str, object] = {}
    current = controller
    for key in path[:-1]:
        child: dict[str, object] = {}
        current[key] = child
        current = child
    current[path[-1]] = value
    _write_yaml(
        config_dir / "external_devices.yaml",
        {"settings": controller},
    )

    with pytest.raises((TypeError, ValueError), match=match):
        ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


def test_external_devices_config_rejects_non_string_driver(
    tmp_path: Path,
) -> None:
    """A non-string external DC device driver should be rejected."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "external_devices.yaml",
        {"devices": {"ONS1": {"driver": 123}}},
    )

    with pytest.raises(ValueError, match=r"driver.*string"):
        ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


@pytest.mark.parametrize(
    ("wiring", "match"),
    [
        ([{"mux": 6, "bias": "ONS1-one"}], "DEVICE-CHANNEL"),
        (
            [{"mux": 6, "bias": "ONS1-1"}, {"mux": 7, "bias": "ONS1-1"}],
            "more than once",
        ),
        (
            [{"mux": 6, "bias": "ONS1-1"}, {"mux": 6, "bias": "ONS1-2"}],
            "lists mux 6 twice",
        ),
        ([{"mux": "MUX06", "bias": "ONS1-1"}], "integer `mux`"),
        ({6: {"bias": "ONS1-1"}}, "must be a list of entries"),
    ],
)
def test_external_devices_config_rejects_invalid_wiring_entries(
    tmp_path: Path,
    wiring: object,
    match: str,
) -> None:
    """Invalid external DC wiring entries should be rejected."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        config_dir / "external_devices.yaml",
        {
            "devices": {"ONS1": {"driver": "ons61797"}},
            "wiring": wiring,
        },
    )

    with pytest.raises((TypeError, ValueError), match=match):
        ConfigLoader(
            chip_id=chip_id,
            config_dir=config_dir,
            params_dir=params_dir,
        )


@pytest.mark.parametrize("word", [1, 2, 3, 5, -4, 4.5, True, "4"])
def test_load_rejects_unaligned_capture_delay_words(tmp_path: Path, word) -> None:
    """QuEL-1 configuration rejects word offsets outside the non-negative four-word grid."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(
        params_dir / "capture_delay_word.yaml",
        {"meta": {"unit": "word"}, "data": {0: word}},
    )
    with pytest.raises(ValueError, match=r"MUX0.*multiple of 4 words"):
        ConfigLoader(system_id=chip_id, config_dir=config_dir, params_dir=params_dir)


@pytest.mark.parametrize(
    "source", ["file", "default", "legacy", "empty_file", "override"]
)
@pytest.mark.parametrize("word", [0, 4, 8, 12, 16, 1])
def test_capture_delay_word_validates_effective_configuration(
    tmp_path: Path, source, word
) -> None:
    """Word alignment is checked after defaults and per-file overrides of legacy values."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    if source in {"legacy", "empty_file", "override"}:
        _write_yaml(
            params_dir / "params.yaml",
            {chip_id: {"capture_delay_word": {0: 1 if source == "override" else word}}},
        )
    if source != "legacy":
        meta = {"unit": "word"}
        data = {0: word}
        if source == "default":
            meta["default"] = word
            data = {0: None}
        elif source == "empty_file":
            data = {}
        _write_yaml(
            params_dir / "capture_delay_word.yaml", {"meta": meta, "data": data}
        )
    if word % 4:
        with pytest.raises(ValueError, match=r"MUX0.*multiple of 4 words"):
            ConfigLoader(
                system_id=chip_id, config_dir=config_dir, params_dir=params_dir
            )
    else:
        loader = ConfigLoader(
            system_id=chip_id, config_dir=config_dir, params_dir=params_dir
        )
        assert loader.load_param_data("capture_delay_word") == {0: word}


def test_quel3_example_deploy_uses_unit_labels_as_box_ids() -> None:
    """The QuEL-3 example should deploy wired targets using configured unit labels."""
    from qubex.system.quel3 import Quel3TargetDeployPlanner

    example_dir = Path(__file__).resolve().parents[2] / "docs/examples/system"
    loader = ConfigLoader(
        system_id="144Q-LF-Q3",
        config_dir=example_dir / "config",
        params_dir=example_dir / "params" / "144Q-LF-Q3",
    )
    system = loader.get_experiment_system()
    box = system.get_box("quel3-02-a01")
    assert box.id == box.name == "quel3-02-a01"

    configuration = Quel3TargetDeployPlanner().build_configuration(
        experiment_system=system,
        box_ids=[box.id],
    )

    assert configuration.instruments
    assert all(
        spec.port_id.startswith("quel3-02-a01:") for spec in configuration.instruments
    )
    assert {spec.role for spec in configuration.instruments} == {
        "TRANSMITTER",
        "TRANSCEIVER",
    }


@pytest.mark.parametrize("file_present", [False, True])
def test_cable_delay_file_is_automatically_loaded_for_quel3(
    tmp_path: Path,
    file_present: bool,
) -> None:
    """Optional cable delay files should configure a controller through runtime settings."""
    from qubex.backend.quel3 import Quel3BackendController

    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(config_dir / "box.yaml", {"BOX1": {"name": "BOX1", "type": "quel3"}})
    timing = {
        "unit-a": {"tx_p04": 20.0, "trx_p00p01": 80.0},
        "unit-b": {"tx_p04": 40.0},
    }
    if file_present:
        _write_yaml(config_dir / "cable_delay.yaml", timing)
    loader = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir, autoload=False
    )
    loader.load(backend_kind=BACKEND_KIND_QUEL3)
    controller = Quel3BackendController.from_config_mapping(
        loader.backend_runtime_config
    )
    if file_present:
        assert controller.cable_delay_ns == {
            "unit-a": {"tx_p04": 20.0, "trx_p00p01": 80.0},
            "unit-b": {"tx_p04": 40.0},
        }
    else:
        assert "cable_delay_ns" not in loader.backend_runtime_config
        assert controller.cable_delay_ns == {}


def test_cable_delay_file_overrides_inline_settings_and_reloads(tmp_path: Path) -> None:
    """File settings should replace inline settings and be refreshed only on load."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(config_dir / "box.yaml", {"BOX1": {"name": "BOX1", "type": "quel3"}})
    inline = {"unit": {"tx": 10.0}}
    file_settings = {"unit": {"tx": 20.0}}
    _write_yaml(
        config_dir / "system.yaml",
        {chip_id: {"chip_id": chip_id, "quel3": {"cable_delay_ns": inline}}},
    )
    path = config_dir / "cable_delay.yaml"
    _write_yaml(path, file_settings)
    loader = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir, autoload=False
    )
    loader.load(backend_kind=BACKEND_KIND_QUEL3)
    assert loader.backend_runtime_config["cable_delay_ns"] == {"unit": {"tx": 20.0}}
    loaded = loader.backend_runtime_config
    loaded["cable_delay_ns"]["unit"].clear()
    path.unlink()
    assert loader.backend_runtime_config["cable_delay_ns"] == {"unit": {"tx": 20.0}}
    loader.load(backend_kind=BACKEND_KIND_QUEL3)
    assert loader.backend_runtime_config["cable_delay_ns"] == inline


def test_quel1_does_not_load_quel3_cable_delay_file(tmp_path: Path) -> None:
    """Other backends should retain their existing configuration-loading behavior."""
    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    (config_dir / "cable_delay.yaml").write_text("unit: [", encoding="utf-8")
    loader = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir
    )
    assert "cable_delay_ns" not in loader.backend_runtime_config


@pytest.mark.parametrize("limit", [None, 1_000_000, 3_125_000])
def test_system_yaml_configures_quel3_return_capture_budget(
    tmp_path: Path, limit: int | None
) -> None:
    """System YAML should configure the return budget while preserving omitted defaults."""
    from qubex.backend.quel3 import Quel3BackendController

    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(config_dir / "box.yaml", {"BOX1": {"name": "BOX1", "type": "quel3"}})
    execution = {} if limit is None else {"max_return_capture_samples": limit}
    _write_yaml(
        config_dir / "system.yaml",
        {
            chip_id: {
                "chip_id": chip_id,
                "backend": "quel3",
                "quel3": {"execution": execution},
            },
        },
    )
    loader = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir, autoload=False
    )
    loader.load(backend_kind=BACKEND_KIND_QUEL3)
    controller = Quel3BackendController.from_config_mapping(
        loader.backend_runtime_config
    )
    assert controller.execution_options.max_return_capture_samples == (
        3_125_000 if limit is None else limit
    )
    assert controller.execution_options.max_waveform_samples == 60_000
    assert controller.execution_options.max_capture_samples == 15_000_000


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "1000000"])
def test_system_yaml_rejects_invalid_quel3_return_capture_budget(
    tmp_path: Path, limit: object
) -> None:
    """Invalid return budgets loaded from YAML should fail controller construction."""
    from qubex.backend.quel3 import Quel3BackendController

    config_dir, params_dir, chip_id = _make_minimal_files(tmp_path)
    _write_yaml(config_dir / "box.yaml", {"BOX1": {"name": "BOX1", "type": "quel3"}})
    _write_yaml(
        config_dir / "system.yaml",
        {
            chip_id: {
                "chip_id": chip_id,
                "quel3": {"execution": {"max_return_capture_samples": limit}},
            },
        },
    )
    loader = ConfigLoader(
        system_id=chip_id, config_dir=config_dir, params_dir=params_dir, autoload=False
    )
    loader.load(backend_kind=BACKEND_KIND_QUEL3)
    with pytest.raises(ValueError, match="max_return_capture_samples"):
        Quel3BackendController.from_config_mapping(loader.backend_runtime_config)
