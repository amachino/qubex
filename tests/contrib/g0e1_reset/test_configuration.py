"""Tests for the QuEL-1 g0e1 configuration workflow."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from qxpulse import Arbitrary, PulseSchedule, Rect
from rich.prompt import Confirm

from qubex import Experiment
from qubex.backend.quel1 import Quel1BackendExecutionResult
from qubex.backend.quel1.quel1_execution_payload import Quel1ExecutionPayload
from qubex.contrib.experiment._reset import calibration as acquisition
from qubex.contrib.experiment._reset.g0e1.calibration import (
    _G0E1_COARSE_OFFSETS,
    _G0E1_FINE_OFFSETS,
    _sweep_offsets,
)
from qubex.contrib.experiment._reset.waveforms import _ResetTone
from qubex.contrib.experiment.g0e1_reset import (
    calibrate_g0e1_reset,
    configure_g0e1_reset,
    evaluate_g0e1_reset,
    prepare_g0e1_reset,
    restore_g0e1_configuration,
)
from qubex.contrib.experiment.gef_population_estimation import GefPopulationCalibration
from qubex.experiment.models.result import Result
from qubex.measurement.adapters.quel1_backend_adapter import (
    Quel1MeasurementBackendAdapter,
)
from qubex.measurement.models.measurement_config import MeasurementConfig
from qubex.system import SystemManager, TargetType
from qubex.system.control_system import GenPort


def _write_yaml(path: Path, document: dict) -> None:
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(document, stream)


def _set_frequencies(exp: Experiment, name: str, **frequencies: float) -> None:
    path = exp.config_loader.params_path / f"{name}.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["data"].update(frequencies)
    _write_yaml(path, document)


@pytest.fixture
def experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Experiment:
    """Build a session with three-channel mixer ports and direct-output ports."""
    monkeypatch.setattr(SystemManager, "_instance", None)
    config = tmp_path / "config"
    params = tmp_path / "params"
    config.mkdir()
    params.mkdir()
    boxes = {
        "A": {"type": "quel1-a", "name": "A", "address": "192.0.2.1", "adapter": "a"},
        "B": {
            "type": "quel1se-riken8",
            "name": "B",
            "address": "192.0.2.2",
            "adapter": "b",
            "options": ["se8_mxfe1_awg1331"],
        },
    }
    wiring = [
        {
            "mux": 0,
            "ctrl": ["A-2", "A-4", "B-6", "B-9"],
            "read_out": "A-1",
            "read_in": "A-0",
            "pump": "A-3",
        },
        {
            "mux": 1,
            "ctrl": ["B-7", "B-8", "A-9", "A-11"],
            "read_out": "A-8",
            "read_in": "A-7",
            "pump": "A-10",
        },
    ]
    boxes["C"] = {
        "type": "quel1se-riken8",
        "name": "C",
        "address": "192.0.2.4",
        "adapter": "c",
    }
    wiring[1]["ctrl"][0] = "C-6"
    for name, value in {
        "chip": {"TEST": {"name": "Test", "n_qubits": 16, "clock_master": "192.0.2.3"}},
        "box": boxes,
        "wiring": {"TEST": wiring},
    }.items():
        _write_yaml(config / f"{name}.yaml", value)
    for name, values in {
        "control_frequency": [7.8, 8.62, 4.3, 4.35, 4.55, 4.45, 7.9, 8.5],
        "control_frequency_ef": [7.45, 8.27, 4.05, 4.1, 4.3, 4.2, 7.55, 8.15],
        "resonator_frequency": [10.12, 10.25, 9.95, 10.36, 6.4, 6.2, 10.2, 10.1],
    }.items():
        _write_yaml(
            params / f"{name}.yaml",
            {"data": {f"Q{i:02d}": value for i, value in enumerate(values)}},
        )
    exp = Experiment(
        system_id="TEST",
        qubits=[f"Q{i:02d}" for i in range(8)],
        config_dir=config,
        params_dir=params,
        calib_note_path=tmp_path / "calib.json",
    )
    monkeypatch.setattr(exp.session_service, "is_connected", lambda: True)
    return exp


def _hardware(exp: Experiment, monkeypatch: pytest.MonkeyPatch) -> Mock:
    def dump(box_id: str) -> dict:
        box = exp.experiment_system.get_box(box_id)
        return {
            "ports": {
                p.number: {
                    "lo_freq": p.lo_freq,
                    "sideband": p.sideband,
                    "cnco_freq": p.cnco_freq,
                    "rfswitch": p.rfswitch,
                    "channels": {
                        c.number: {"fnco_freq": c.fnco_freq} for c in p.channels
                    },
                }
                for p in box.control_ports
                if isinstance(p, GenPort)
            }
        }

    push = Mock()
    monkeypatch.setattr(exp.system_manager, "push", push)
    monkeypatch.setattr(exp.backend_controller, "dump_box", dump)
    monkeypatch.setattr(
        exp.backend_controller,
        "dump_port",
        lambda box_name, port_number: dump(box_name)["ports"][port_number],
    )
    return push


def test_three_channel_configuration_replaces_driver_bindings(experiment, monkeypatch):
    """Three-channel setup uses only the new GE, EF, CR and reset bindings."""
    push = _hardware(experiment, monkeypatch)
    report = configure_g0e1_reset(experiment, "Q00", confirm=False)
    assert report is not None
    assert report["Q00"].channels[0] == ("Q00", "Q00-ef")
    assert report["Q00"].channels[2] == ("Q00-g0e1",)
    assert experiment.targets["Q00-g0e1"].type is TargetType.CTRL_RESET
    assert experiment.targets["Q00-ef"].channel.number == 0
    assert experiment.targets["Q00-Q01"].channel.number == 1
    reset = experiment.targets["Q00-g0e1"]
    assert abs(reset.frequency - 0.080 - reset.fine_frequency) <= 0.2
    assert abs(reset.frequency + 0.020 - reset.fine_frequency) <= 0.2
    schedule = PulseSchedule()
    schedule.add(
        reset.label,
        Arbitrary([0.2] * 64, sampling_period=experiment.measurement.sampling_period),
    )
    experiment.register_reset_schedule("Q00", schedule)
    driver_map = experiment.backend_controller.get_resource_map(["Q00-Q01", "Q00-ef"])
    assert [entry["channel_number"] for entry in driver_map["Q00-Q01"]] == [1]
    assert [entry["channel_number"] for entry in driver_map["Q00-ef"]] == [0]
    assert "Q00-Q02" in report["Q00"].unavailable_cr
    with pytest.raises(ValueError, match="Q00-Q02"):
        experiment.backend_controller.get_resource_map(["Q00-Q02"])
    assert (
        experiment.experiment_system.get_qubit_port_set("Q00").read_out_port.cnco_freq
        is not None
    )
    push.assert_called_once()


def test_two_channel_configuration_reports_and_removes_old_cr(
    experiment, monkeypatch, caplog
):
    """A two-channel direct-output port reserves its second channel for reset."""
    _hardware(experiment, monkeypatch)
    previous_cr = {
        target.label
        for target in experiment.experiment_system.cr_targets
        if target.qubit == "Q04"
    }
    assert previous_cr
    report = configure_g0e1_reset(experiment, "Q04", confirm=False)
    assert report is not None
    assert report["Q04"].channels == {0: ("Q04", "Q04-ef"), 1: ("Q04-g0e1",)}
    assert set(report["Q04"].unavailable_cr) == previous_cr
    assert all(label in caplog.text for label in previous_cr)
    assert previous_cr.isdisjoint(experiment.targets)
    with pytest.raises(ValueError, match="Q04-CR"):
        experiment.backend_controller.get_resource_map(["Q04-CR"])
    assert experiment.targets["Q04-g0e1"].channel.port.lo_freq is None


def test_two_channel_configuration_retains_cr_on_reset_channel(experiment, monkeypatch):
    """A two-channel port can share its reset channel with a viable CR direction."""
    _hardware(experiment, monkeypatch)
    _set_frequencies(experiment, "control_frequency", Q05=5.35)

    report = configure_g0e1_reset(experiment, "Q04", confirm=False)

    assert report is not None
    assert report["Q04"].channels[0] == ("Q04", "Q04-ef")
    assert report["Q04"].channels[1] == ("Q04-g0e1", "Q04-CR", "Q04-Q05")
    assert "Q04-Q05" not in report["Q04"].unavailable_cr
    routes = experiment.backend_controller.get_resource_map(["Q04-g0e1", "Q04-Q05"])
    assert {
        label: [entry["channel_number"] for entry in entries]
        for label, entries in routes.items()
    } == {"Q04-g0e1": [1], "Q04-Q05": [1]}


def test_three_channel_configuration_retains_cr_on_both_channels(
    experiment, monkeypatch
):
    """CR directions on separate frequency bands are jointly retained without duplicates."""
    _hardware(experiment, monkeypatch)
    _set_frequencies(experiment, "control_frequency", Q01=8.4, Q02=8.98)

    report = configure_g0e1_reset(experiment, "Q00", confirm=False)

    assert report is not None
    assert report["Q00"].channels == {
        0: ("Q00", "Q00-ef"),
        1: ("Q00-CR", "Q00-Q01"),
        2: ("Q00-g0e1", "Q00-Q02"),
    }
    assert not {"Q00-Q01", "Q00-Q02"}.intersection(report["Q00"].unavailable_cr)
    routes = experiment.backend_controller.get_resource_map(["Q00-Q01", "Q00-Q02"])
    assert [entry["channel_number"] for entry in routes["Q00-Q01"]] == [1]
    assert [entry["channel_number"] for entry in routes["Q00-Q02"]] == [2]


def test_unused_channel_keeps_zero_fnco_when_cr_is_on_reset_channel(
    experiment, monkeypatch
):
    """An overlapping CR candidate leaves the unused middle channel at zero FNCO."""
    _hardware(experiment, monkeypatch)
    _set_frequencies(experiment, "control_frequency", Q01=6.75)

    report = configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies={"Q00": 6.75}, confirm=False
    )

    assert report is not None
    assert report["Q00"].channels[1] == ()
    routes = experiment.backend_controller.get_resource_map(["Q00-Q01"])
    assert [entry["channel_number"] for entry in routes["Q00-Q01"]] == [2]
    port = experiment.experiment_system.get_control_port("Q00")
    assert port.channels[1].fnco_freq == 0


def test_cr_selection_prefers_a_standard_direction_when_only_one_fits(
    experiment, monkeypatch
):
    """An equally sized CR set keeps the direction available in standard mode."""
    _hardware(experiment, monkeypatch)
    _set_frequencies(experiment, "control_frequency", Q05=5.0, Q06=5.56)
    experiment.configure(confirm=False)
    assert experiment.targets["Q04-Q06"].is_available
    assert not experiment.targets["Q04-Q05"].is_available

    configure = partial(
        configure_g0e1_reset,
        experiment,
        "Q04",
        placement_center_frequencies={"Q04": 5.25},
        confirm=False,
    )
    preferred = configure()
    alternative = configure(exclude="Q04-Q06")

    assert preferred is not None
    assert alternative is not None
    assert preferred["Q04"].channels[1] == ("Q04-g0e1", "Q04-CR", "Q04-Q06")
    assert alternative["Q04"].channels[1] == ("Q04-g0e1", "Q04-CR", "Q04-Q05")


def test_one_channel_rejects_plan_before_any_push(experiment, monkeypatch):
    """Selecting a one-channel qubit rejects the whole configuration before applying it."""
    push = _hardware(experiment, monkeypatch)
    before = experiment.experiment_system
    with pytest.raises(ValueError, match=r"Q02.*1 AWG"):
        configure_g0e1_reset(experiment, ["Q00", "Q02"], confirm=False)
    assert experiment.experiment_system is before
    push.assert_not_called()


def test_shared_control_port_rejects_plan_before_any_push(experiment, monkeypatch):
    """A dedicated layout would overwrite the other qubit's settings on a shared port."""
    push = _hardware(experiment, monkeypatch)
    before = experiment.experiment_system
    path = experiment.config_loader.config_path / "wiring.yaml"
    wiring = yaml.safe_load(path.read_text())
    control = wiring["TEST"][0]["ctrl"]
    control[1] = control[0]
    _write_yaml(path, wiring)

    with pytest.raises(ValueError, match=r"Q00.*shared control port"):
        configure_g0e1_reset(experiment, "Q00", confirm=False)

    assert experiment.experiment_system is before
    push.assert_not_called()


def test_restore_releases_the_reset_channel(experiment, monkeypatch):
    """Returning to the standard mode drops the reset alias and restores CR routing."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    restore_g0e1_configuration(experiment, mode="ge-ef-cr", confirm=False)
    assert "Q00-g0e1" not in experiment.targets
    with pytest.raises(ValueError, match="Q00-g0e1"):
        experiment.backend_controller.get_resource_map(["Q00-g0e1"])
    driver_map = experiment.backend_controller.get_resource_map(["Q00-Q01", "Q00-ef"])
    assert [entry["channel_number"] for entry in driver_map["Q00-Q01"]] == [2]
    assert [entry["channel_number"] for entry in driver_map["Q00-ef"]] == [1]


@pytest.mark.parametrize("restore", [False, True], ids=["configure", "restore"])
def test_g0e1_configuration_rejects_active_frequency_override(
    experiment, monkeypatch, restore
):
    """A temporary carrier scope must unwind before the driver bindings change."""
    push = _hardware(experiment, monkeypatch)
    reset_label = "Q00-g0e1"
    configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies={"Q00": 8.96}, confirm=False
    )
    system = experiment.experiment_system
    if restore:
        change_configuration = partial(restore_g0e1_configuration, experiment)
    else:
        change_configuration = partial(
            configure_g0e1_reset,
            experiment,
            "Q00",
            placement_center_frequencies={"Q00": 8.97},
        )

    with experiment.modified_frequencies({reset_label: 8.98}):
        with pytest.raises(ValueError, match="modified_frequencies"):
            change_configuration(confirm=False)
        assert experiment.targets[reset_label].frequency == pytest.approx(8.98)

    push.assert_called_once()
    assert experiment.experiment_system is system
    (resource,) = experiment.backend_controller.get_resource_map([reset_label])[
        reset_label
    ]
    assert resource["target"]["frequency"] == pytest.approx(8.96)


def test_restore_removes_driver_alias_left_after_standard_configure(
    experiment, monkeypatch
):
    """Restore recovers a g0e1 port whose model was already reloaded by configure."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    experiment.configure(mode="ge-ef-cr", confirm=False)
    assert "Q00-g0e1" not in experiment.targets

    restore_g0e1_configuration(experiment, confirm=False)

    backend = experiment.backend_controller
    with pytest.raises(ValueError, match="Q00-g0e1"):
        backend.get_resource_map(["Q00-g0e1"])
    assert [
        entry["channel_number"]
        for entry in backend.get_resource_map(["Q00-Q01"])["Q00-Q01"]
    ] == [2]


def test_reapply_g0e1_after_reload(experiment, monkeypatch, save_reset_settings):
    """After reload, the saved g0e1 pulse can be rebuilt and registered on clean routes."""
    push = _hardware(experiment, monkeypatch)
    path = save_reset_settings("Q00", g0e1_frequency_ghz=8.96)
    monkeypatch.setattr(
        experiment,
        "get_pi_pulse",
        lambda _: Rect(duration=10, amplitude=0.3, sampling_period=2.0),
    )
    configure_g0e1_reset(experiment, "Q00", exclude="RQ03", confirm=False)
    experiment.register_reset_schedule(
        "Q00", prepare_g0e1_reset(experiment, "Q00", path=path)
    )

    # Capture the settings that the boxes still report after the model is rebuilt.
    backend = experiment.backend_controller
    session = experiment.measurement.session_service
    snapshots = {box_id: backend.dump_box(box_id) for box_id in session.box_ids}
    for box in snapshots.values():
        for port in box["ports"].values():
            port["direction"] = "out"
    with monkeypatch.context() as patch:
        patch.setattr(backend, "dump_box", snapshots.__getitem__)
        patch.setattr(backend, "connect", Mock())
        patch.setattr(backend, "link_status", None)
        patch.setattr(backend, "resync_clocks", Mock())
        patch.setattr(backend, "update_box_config_cache", Mock())
        experiment.reload()

    assert "Q00-g0e1" not in experiment.targets
    assert not experiment.experiment_system.targets_to_exclude
    assert not experiment.session_service.ctx.reset_schedules
    push.assert_called_once()

    configure_g0e1_reset(experiment, "Q00", exclude="RQ03", confirm=False)
    reset = prepare_g0e1_reset(experiment, "Q00", path=path)
    experiment.register_reset_schedule("Q00", reset)

    assert experiment.experiment_system.targets_to_exclude == ["RQ03"]
    driver_map = backend.get_resource_map(["Q00-ef", "Q00-Q01", "Q00-g0e1"])
    assert {
        label: [route["channel_number"] for route in routes]
        for label, routes in driver_map.items()
    } == {"Q00-ef": [0], "Q00-Q01": [1], "Q00-g0e1": [2]}
    assert push.call_count == 2


def test_restore_mode_change_replaces_cr_bindings_on_other_ports(
    experiment, monkeypatch
):
    """Changing the standard layout rebinds CR on every port whose routing moved."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    previous = {
        target.label: target.channel.number
        for target in experiment.experiment_system.cr_targets
        if target.qubit != "Q00"
    }

    restore_g0e1_configuration(experiment, mode="ge-ef-cr", confirm=False)

    moved = {
        target.label: target.channel.number
        for target in experiment.experiment_system.cr_targets
        if target.label in previous and previous[target.label] != target.channel.number
    }
    assert moved
    resources = experiment.backend_controller.get_resource_map(list(moved))
    for label, channel in moved.items():
        assert [entry["channel_number"] for entry in resources[label]] == [channel]


def test_configure_uses_the_active_standard_mode(experiment, monkeypatch):
    """Configuring g0e1 preserves the active mode on the other control ports."""
    _hardware(experiment, monkeypatch)
    experiment.configure(mode="ge-ef-cr", confirm=False)

    configure_g0e1_reset(experiment, "Q00", confirm=False)

    assert experiment.targets["Q01-ef"].channel.number == 1


def test_configure_includes_a_pump_on_a_separate_box(experiment, monkeypatch):
    """A separately wired pump for the active mux is included in the hardware push."""
    push = _hardware(experiment, monkeypatch)
    experiment.qubit_labels[:] = ["Q00"]
    config = experiment.config_loader.config_path
    boxes = yaml.safe_load((config / "box.yaml").read_text())
    boxes["D"] = {**boxes["A"], "name": "D", "address": "192.0.2.5"}
    _write_yaml(config / "box.yaml", boxes)
    wiring = yaml.safe_load((config / "wiring.yaml").read_text())
    wiring["TEST"][0]["pump"] = "D-3"
    _write_yaml(config / "wiring.yaml", wiring)

    configure_g0e1_reset(experiment, "Q00", confirm=False)

    assert set(push.call_args.kwargs["box_ids"]) == {"A", "D"}


def test_restore_checks_readback_and_can_be_retried(experiment, monkeypatch):
    """An unconfirmed restore raises and can be reapplied in the same session."""
    push = _hardware(experiment, monkeypatch)
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    backend = experiment.backend_controller
    last_verified_state = experiment.system_manager.cached_state
    with monkeypatch.context() as patch:
        patch.setattr(backend, "dump_box", lambda _: {})
        with pytest.raises(RuntimeError, match="readback mismatch"):
            restore_g0e1_configuration(experiment, confirm=False)
    assert experiment.system_manager.cached_state == last_verified_state

    restore_g0e1_configuration(experiment, confirm=False)

    assert push.call_count == 3
    assert "Q00-g0e1" not in experiment.targets


def test_reconfiguring_another_port_restores_the_previous_port(experiment, monkeypatch):
    """Reconfiguring g0e1 on a different port restores the old port's CR routing."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    configure_g0e1_reset(experiment, "Q04", confirm=False)

    assert "Q00-g0e1" not in experiment.targets
    with pytest.raises(ValueError, match="Q00-g0e1"):
        experiment.backend_controller.get_resource_map(["Q00-g0e1"])
    driver_map = experiment.backend_controller.get_resource_map(["Q00-Q01", "Q04-g0e1"])
    assert [entry["channel_number"] for entry in driver_map["Q00-Q01"]] == [
        experiment.targets["Q00-Q01"].channel.number
    ]
    assert [entry["channel_number"] for entry in driver_map["Q04-g0e1"]] == [1]


def test_configuration_ignores_saved_frequency_and_accepts_override(
    experiment, monkeypatch, tmp_path
):
    """Use the params estimate unless a placement center is explicitly supplied."""
    _hardware(experiment, monkeypatch)
    monkeypatch.chdir(tmp_path)
    path = tmp_path / ".calibration" / "TEST" / "g0e1_reset.yaml"
    path.parent.mkdir(parents=True)
    _write_yaml(
        path,
        {
            "schema_version": 1,
            "system_id": "TEST",
            "data": {"Q00": {"g0e1_frequency_ghz": 8.97}},
        },
    )
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    assert experiment.targets["Q00-g0e1"].frequency == pytest.approx((7.8 + 10.12) / 2)
    configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies={"Q00": 8.94}, confirm=False
    )
    assert experiment.targets["Q00-g0e1"].frequency == pytest.approx(8.94)


def test_default_configuration_reserves_the_asymmetric_calibration_sweep(
    experiment, monkeypatch
):
    """Use the fixed asymmetric reservation when a wider reservation fails."""
    push = _hardware(experiment, monkeypatch)
    _set_frequencies(experiment, "control_frequency", Q00=7.858526)
    _set_frequencies(experiment, "control_frequency_ef", Q00=7.491395)
    center = {"Q00": 9.052}

    with pytest.raises(ValueError, match=r"Q00.*bandwidth"):
        configure_g0e1_reset(
            experiment,
            "Q00",
            placement_center_frequencies=center,
            sweep_half_width=0.06,
            confirm=False,
        )

    report = configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies=center, confirm=False
    )

    assert report is not None
    reset = experiment.targets["Q00-g0e1"]
    assert abs(reset.frequency - 0.080 - reset.fine_frequency) <= 0.2
    assert abs(reset.frequency + 0.020 - reset.fine_frequency) <= 0.2
    push.assert_called_once()


def test_reserved_quel1_sweep_accepts_points_near_the_if_limit(experiment, monkeypatch):
    """The default sweeps fit when the planned upper endpoint reaches the IF limit."""
    _hardware(experiment, monkeypatch)
    _set_frequencies(experiment, "control_frequency", Q00=6.553125)
    _set_frequencies(experiment, "control_frequency_ef", Q00=6.403125)
    configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies={"Q00": 7.983125}, confirm=False
    )
    reset = experiment.targets["Q00-g0e1"]
    tone = _ResetTone(reset.label, reset.frequency, 1)
    coarse = reset.frequency + np.asarray(_G0E1_COARSE_OFFSETS)
    assert reset.channel.coarse_frequency == 7_203_125_000
    # Include the exact reservation edge as well as the default sweep points.
    edge = reset.frequency + 0.020
    assert _sweep_offsets(tone, reset, 2, np.array([edge])) == pytest.approx([0.020])

    np.testing.assert_allclose(
        _sweep_offsets(tone, reset, 2, coarse), _G0E1_COARSE_OFFSETS
    )
    for peak in (coarse[1], coarse[-2]):
        fine = peak + np.asarray(_G0E1_FINE_OFFSETS)
        np.testing.assert_allclose(
            _sweep_offsets(tone, reset, 2, fine), fine - reset.frequency
        )


def test_unsupported_sweep_leaves_the_previous_session_in_place(
    experiment, monkeypatch
):
    """A sweep that cannot fit is reported before replacing state or pushing settings."""
    push = _hardware(experiment, monkeypatch)
    before = experiment.experiment_system
    with pytest.raises(ValueError, match=r"Q00.*bandwidth"):
        configure_g0e1_reset(experiment, "Q00", sweep_half_width=0.3, confirm=False)
    assert experiment.experiment_system is before
    push.assert_not_called()


def test_cancelling_does_not_publish_the_planned_layout(experiment, monkeypatch):
    """Declining the confirmation keeps the previous registry and skips the push."""
    push = _hardware(experiment, monkeypatch)
    monkeypatch.setattr(Confirm, "ask", lambda _: False)
    before = experiment.experiment_system
    assert configure_g0e1_reset(experiment, "Q00") is None
    assert experiment.experiment_system is before
    push.assert_not_called()


def test_configuration_checks_hardware_readback(experiment, monkeypatch):
    """A mismatched hardware readback raises instead of reporting success."""
    _hardware(experiment, monkeypatch)
    monkeypatch.setattr(experiment.backend_controller, "dump_box", lambda _: {})
    with pytest.raises(RuntimeError, match="g0e1 readback mismatch for Q00"):
        configure_g0e1_reset(experiment, "Q00", confirm=False)


@pytest.mark.parametrize(("field", "value"), [("sideband", "U"), ("rfswitch", "block")])
def test_configuration_checks_mixer_readback(experiment, monkeypatch, field, value):
    """A mismatched mixer setting is detected even with matching oscillators."""
    _hardware(experiment, monkeypatch)
    backend = experiment.backend_controller
    dump_box = backend.dump_box

    def wrong_setting(box_id):
        settings = dump_box(box_id)
        if box_id == "A":
            settings["ports"][2][field] = value
        return settings

    monkeypatch.setattr(backend, "dump_box", wrong_setting)
    with pytest.raises(RuntimeError, match="g0e1 readback mismatch for Q00"):
        configure_g0e1_reset(experiment, "Q00", confirm=False)


def test_two_channel_configuration_rejects_ge_ef_gap_outside_safe_band(
    experiment, monkeypatch
):
    """Two-channel ports reject a GE/EF gap that cannot fit the safe AWG band."""
    push = _hardware(experiment, monkeypatch)
    before = experiment.experiment_system
    _set_frequencies(experiment, "control_frequency_ef", Q04=4.1)

    with pytest.raises(ValueError, match=r"Q04.*GE.*EF.*share"):
        configure_g0e1_reset(
            experiment, "Q04", placement_center_frequencies={"Q04": 5.25}, confirm=False
        )
    assert experiment.experiment_system is before
    push.assert_not_called()


def test_three_channel_configuration_splits_ge_ef_and_retains_cr(
    experiment, monkeypatch
):
    """EF moves to channel 1 with an eligible CR when GE/EF cannot share channel 0."""
    _hardware(experiment, monkeypatch)
    _set_frequencies(experiment, "control_frequency_ef", Q00=7.35)
    _set_frequencies(experiment, "control_frequency", Q01=7.65)
    report = configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies={"Q00": 8.8}, confirm=False
    )

    assert report is not None
    assert report["Q00"].channels == {
        0: ("Q00",),
        1: ("Q00-ef", "Q00-CR", "Q00-Q01"),
        2: ("Q00-g0e1",),
    }
    for label in ("Q00", "Q00-ef", "Q00-Q01"):
        target = experiment.targets[label]
        assert abs(target.frequency - target.fine_frequency) <= 0.2


@pytest.mark.parametrize(("qubit", "center"), [("Q00", 8.96), ("Q04", 5.475)])
def test_prepare_quel1_uses_dedicated_layout_and_aligns_reset(
    experiment, monkeypatch, save_reset_settings, qubit, center
):
    """Automatic reset uses the saved RF frequency and preserves word alignment."""
    push = _hardware(experiment, monkeypatch)
    configure_g0e1_reset(
        experiment, qubit, placement_center_frequencies={qubit: center}, confirm=False
    )
    monkeypatch.setattr(
        experiment,
        "get_pi_pulse",
        lambda _: Rect(duration=10, amplitude=0.3, sampling_period=2.0),
    )
    frequency = center + 0.01
    path = save_reset_settings(qubit, g0e1_frequency_ghz=frequency)

    reset = prepare_g0e1_reset(experiment, qubit, path=path)

    assert reset.duration == 40
    assert reset.get_frequency(f"{qubit}-g0e1") == center
    assert reset.get_frequency(qubit) == experiment.targets[qubit].frequency
    assert reset.get_pulse_ranges([qubit])[qubit] == [range(13, 18)]
    experiment.register_reset_schedule(qubit, reset)

    alias = f"{qubit}-g0e1"
    with PulseSchedule() as body:
        body.add(qubit, Rect(duration=8, amplitude=0.2, sampling_period=2))
    schedule = experiment.measurement_service.build_measurement_schedule(
        body,
        reset="required",
        final_measurement=True,
        readout_amplification=False,
        readout_amplitudes={qubit: 0.2},
        readout_duration=128,
    )
    backend = experiment.backend_controller
    adapter = Quel1MeasurementBackendAdapter(
        backend_controller=backend, experiment_system=experiment.experiment_system
    )
    request = adapter.build_execution_request(
        schedule=schedule,
        config=MeasurementConfig(
            n_shots=1,
            shot_interval=128,
            shot_averaging=True,
            time_integration=True,
            state_classification=False,
        ),
    )
    assert isinstance(request.payload, Quel1ExecutionPayload)
    assert request.payload.resource_map[alias][0]["target"]["frequency"] == center
    assert _generated_rf_frequency(request.payload, alias, experiment) == pytest.approx(
        frequency, abs=1e-9
    )
    assert backend.get_resource_map([alias])[alias][0]["target"]["frequency"] == center
    push.assert_called_once()


def _generated_rf_frequency(
    payload: Quel1ExecutionPayload, label: str, exp: Experiment
) -> float:
    """Recover the RF frequency from the driver carrier and the I/Q phase slope."""
    sequence = payload.gen_sampled_sequence[label]
    wave = sequence.sub_sequences[0]
    values = wave.real + 1j * wave.imag
    start = np.flatnonzero(np.abs(values) > 1e-12)[0]
    rotation = np.angle(values[start + 1] / values[start])
    sideband_sign = -1 if exp.targets[label].sideband == "L" else 1
    offset = sideband_sign * rotation / (2 * np.pi * sequence.sampling_period)
    return float(payload.resource_map[label][0]["target"]["frequency"] + offset)


@pytest.mark.parametrize(
    ("qubit", "center", "reset_channel", "split_ef"),
    [("Q00", 8.96, 2, False), ("Q00", 8.8, 2, True), ("Q04", 5.475, 1, False)],
    ids=["three-channels-shared-ge-ef", "three-channels-split-ge-ef", "two-channels"],
)
def test_evaluation_uses_configured_quel1_channels(
    experiment, monkeypatch, save_reset_settings, qubit, center, reset_channel, split_ef
):
    """GEF analysis uses the configured GE, EF, and reset channels and carriers."""
    push = _hardware(experiment, monkeypatch)
    if split_ef:
        _set_frequencies(experiment, "control_frequency_ef", Q00=7.35)
    configure_g0e1_reset(
        experiment, qubit, placement_center_frequencies={qubit: center}, confirm=False
    )
    monkeypatch.setattr(
        experiment.pulse,
        "get_drag_pi_pulse",
        lambda _, **kwargs: Rect(duration=10, amplitude=0.3, sampling_period=2),
    )
    backend = experiment.backend_controller
    readout = experiment.ctx.resolve_read_label(qubit)
    experiment.experiment_system.control_params.readout_amplitude[readout] = 0.2
    alias = f"{qubit}-g0e1"
    frequency = center + 0.01
    shot_counts = []
    states = "ggefef" + "gfe" * 2
    rng = np.random.default_rng(44)
    iq = {
        state: iq_center + 0.1 * (rng.normal(size=16) + 1j * rng.normal(size=16))
        for state, iq_center in zip("gef", (-2, 1j, 2), strict=True)
    }

    async def execute(*, request, **_):
        assert isinstance(request.payload, Quel1ExecutionPayload)
        payload = request.payload
        index = len(shot_counts)
        shot_counts.append(payload.repeats)
        resources = payload.resource_map
        if index < 6:
            assert alias not in resources
        else:
            assert resources[qubit][0]["channel_number"] == 0
            assert resources[f"{qubit}-ef"][0]["channel_number"] == int(split_ef)
            assert resources[alias][0]["channel_number"] == reset_channel
            assert resources[alias][0]["target"]["frequency"] == center
            assert _generated_rf_frequency(payload, alias, experiment) == pytest.approx(
                frequency, abs=1e-9
            )
        raw = np.resize(iq[states[index]], payload.repeats) * 2**32
        return Quel1BackendExecutionResult(
            status={}, data={readout: [np.zeros_like(raw), raw]}, config={}
        )

    monkeypatch.setattr(backend, "execute_async", execute)
    with experiment.use_reset("required"):
        result = evaluate_g0e1_reset(
            experiment,
            qubit,
            path=save_reset_settings(qubit, g0e1_frequency_ghz=frequency),
            drive_duration=12,
            n_shots=64,
            gef_calibration_n_shots=16,
            enable_tqdm=False,
            plot=False,
        )

    assert shot_counts == [16] * 6 + [64] * 6
    np.testing.assert_array_equal(result.data["drive_durations_ns"], [12])
    assert result.data["populations"].shape == (1, 2, 3)
    assert result.get_figure().to_dict()["data"][0]["type"] == "heatmap"
    assert "g0e1 amp 1 · Drive 12 ns" in result.get_figure().layout.title.text
    np.testing.assert_allclose(
        result.data["final_populations"], [[1, 0, 0]] * 2, atol=1e-6
    )
    assert backend.get_resource_map([alias])[alias][0]["target"]["frequency"] == center
    push.assert_called_once()


@pytest.mark.parametrize(
    ("qubit", "center", "reference", "channel", "frequency_options"),
    [
        ("Q00", 8.98, 8.96, 2, {}),
        ("Q04", 5.455, 5.465, 1, {"g0e1_coarse_center_frequency": 5.465}),
    ],
)
def test_calibration_uses_configured_quel1_carrier(
    experiment,
    monkeypatch,
    tmp_path,
    qubit,
    center,
    reference,
    channel,
    frequency_options,
):
    """Compile the fixed-carrier sweep on the dedicated channel with correct RF offsets."""
    push = _hardware(experiment, monkeypatch)
    configure_g0e1_reset(
        experiment, qubit, placement_center_frequencies={qubit: center}, confirm=False
    )
    monkeypatch.setattr(
        experiment.pulse, "x180", lambda _: Rect(duration=10, amplitude=0.3)
    )
    monkeypatch.setattr(
        experiment, "calc_control_amplitude", lambda _, rate: rate / 0.5
    )
    backend = experiment.backend_controller
    adapter = Quel1MeasurementBackendAdapter(
        backend_controller=backend, experiment_system=experiment.experiment_system
    )
    alias = f"{qubit}-g0e1"
    acquired = {qubit: GefPopulationCalibration(qubit, np.zeros((3, 5)), {}, {}, 10)}
    resonance = reference - 0.01
    tau = 300.36

    def measure(exp, *, sequences, n_shots, progress_label, **_):
        fits = {}
        for name, pulse_schedule in sequences.items():
            assert pulse_schedule.get_frequency(alias) == center
            duration = pulse_schedule.duration
            schedule = exp.build_measurement_schedule(
                pulse_schedule,
                final_measurement=True,
                readout_amplification=False,
                readout_amplitudes={qubit: 0.2},
                readout_duration=128,
            )
            adapter.validate_schedule(schedule)
            request = adapter.build_execution_request(
                schedule=schedule,
                config=MeasurementConfig(
                    n_shots=n_shots,
                    shot_interval=128,
                    shot_averaging=False,
                    time_integration=True,
                    state_classification=False,
                ),
            )
            assert isinstance(request.payload, Quel1ExecutionPayload)
            entry = request.payload.resource_map[alias][0]
            assert entry["channel_number"] == channel
            assert entry["target"]["frequency"] == center
            if progress_label == "g0e1 decay":
                drive_duration = duration - 256
                if drive_duration:
                    assert _generated_rf_frequency(
                        request.payload, alias, exp
                    ) == pytest.approx(resonance, abs=1e-4)
                pe = 0.1 + 0.72 * (1 - np.exp(-drive_duration / tau))
            else:
                frequency = _generated_rf_frequency(request.payload, alias, exp)
                pe = 0.12 + 0.68 * np.exp(-0.5 * ((frequency - resonance) / 0.006) ** 2)
            fits[name] = {
                qubit: SimpleNamespace(
                    population=np.array([0.98 - pe, pe, 0.02]),
                    population_standard_error=np.full(3, 0.002),
                )
            }
        return Result(data={"fits": fits, "calibration": acquired})

    monkeypatch.setattr(acquisition, "measure_gef_populations", measure)
    result = calibrate_g0e1_reset(
        experiment, qubit, path=tmp_path / "reset.yaml", plot=False, **frequency_options
    )

    assert result.data["success"] is True, result.data["message"]
    np.testing.assert_allclose(
        result.data["sweeps"]["g0e1_coarse"].x,
        reference + np.arange(-75, 16, 6) / 1000,
    )
    assert result.data["tau_ge_ns"] == pytest.approx(tau)
    assert result.data["reset_parameters"]["drive_duration_ns"] == 3028
    assert backend.get_resource_map([alias])[alias][0]["target"]["frequency"] == center
    push.assert_called_once()


def test_calibration_rejects_out_of_band_quel1_sweep_before_acquisition(
    experiment, monkeypatch, tmp_path
):
    """Reject any coarse point outside the configured band before taking shots."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies={"Q00": 8.96}, confirm=False
    )
    reset = experiment.targets["Q00-g0e1"]
    outside_safe_band = reset.fine_frequency - 0.225
    assert abs(outside_safe_band - reset.channel.coarse_frequency / 1e9) <= 0.8
    monkeypatch.setattr(
        experiment.pulse, "x180", lambda _: Rect(duration=10, amplitude=0.3)
    )
    measure = Mock()
    monkeypatch.setattr(acquisition, "measure_gef_populations", measure)
    path = tmp_path / "reset.yaml"

    with pytest.raises(ValueError, match="outside the configured band"):
        calibrate_g0e1_reset(
            experiment,
            "Q00",
            path=path,
            g0e1_amplitude=1.0,
            g0e1_coarse_offsets=[outside_safe_band - reset.frequency, 0, 0.01],
            plot=False,
        )

    measure.assert_not_called()
    assert not path.exists()


def test_calibrate_quel1_requires_dedicated_configuration_before_rabi_conversion(
    experiment, monkeypatch, tmp_path
):
    """Report a missing g0e1 layout before trying to use GE Rabi calibration."""
    convert = Mock(side_effect=ValueError("Rabi parameters are not stored."))
    monkeypatch.setattr(experiment, "calc_control_amplitude", convert)

    with pytest.raises(ValueError, match="configure_g0e1_reset"):
        calibrate_g0e1_reset(
            experiment, "Q00", path=tmp_path / "reset.yaml", plot=False
        )

    convert.assert_not_called()


def test_prepare_quel1_requires_dedicated_configuration(
    experiment, monkeypatch, save_reset_settings
):
    """Ordinary configure leaves no reset channel for the preparation API."""
    monkeypatch.setattr(
        experiment,
        "get_pi_pulse",
        lambda _: Rect(duration=10, amplitude=0.3, sampling_period=2.0),
    )
    path = save_reset_settings("Q00", g0e1_frequency_ghz=8.96)

    with pytest.raises(ValueError, match="configure_g0e1_reset"):
        prepare_g0e1_reset(experiment, "Q00", path=path)


def test_prepare_quel1_detects_stale_port_settings(
    experiment, monkeypatch, save_reset_settings
):
    """A logical reset alias cannot substitute for matching hardware readback."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    monkeypatch.setattr(experiment.backend_controller, "dump_port", lambda *_: {})
    monkeypatch.setattr(
        experiment,
        "get_pi_pulse",
        lambda _: Rect(duration=10, amplitude=0.3, sampling_period=2.0),
    )
    path = save_reset_settings("Q00", g0e1_frequency_ghz=8.96)

    with pytest.raises(RuntimeError, match="readback mismatch"):
        prepare_g0e1_reset(experiment, "Q00", path=path)


def test_prepare_quel1_detects_stale_driver_carrier(
    experiment, monkeypatch, save_reset_settings
):
    """A baseband offset requires the driver and model to use the same carrier."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(
        experiment, "Q00", placement_center_frequencies={"Q00": 8.96}, confirm=False
    )
    experiment.backend_controller.modify_target_frequency("Q00-g0e1", 8.98)
    monkeypatch.setattr(
        experiment,
        "get_pi_pulse",
        lambda _: Rect(duration=10, amplitude=0.3, sampling_period=2.0),
    )
    path = save_reset_settings("Q00", g0e1_frequency_ghz=8.97)

    with pytest.raises(ValueError, match=r"Driver carrier.*Q00-g0e1"):
        prepare_g0e1_reset(experiment, "Q00", path=path)


def test_prepare_quel1_rejects_carrier_outside_configured_band(
    experiment, monkeypatch, save_reset_settings
):
    """A far-out saved reset carrier requires reconfiguration of the oscillators."""
    _hardware(experiment, monkeypatch)
    configure_g0e1_reset(experiment, "Q00", confirm=False)
    monkeypatch.setattr(
        experiment,
        "get_pi_pulse",
        lambda _: Rect(duration=10, amplitude=0.3, sampling_period=2.0),
    )
    path = save_reset_settings("Q00", g0e1_frequency_ghz=10.0)

    with pytest.raises(ValueError, match="configure_g0e1_reset"):
        prepare_g0e1_reset(experiment, "Q00", path=path)
