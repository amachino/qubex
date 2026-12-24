"""Tests for preparing a saved g0e1 reset on QuEL-3."""

import pytest

from qubex import contrib
from qubex.backend.quel3.models import InstrumentSpec
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.g0e1_reset import prepare_g0e1_reset
from qubex.experiment.experiment_exceptions import CalibrationMissingError
from qubex.system import TargetType


def test_prepare_reset_reads_saved_settings_and_reuses_alias(
    quel3_session, save_reset_settings
):
    """QuEL-3 uses the saved envelope and carrier, followed by the calibrated GE pulse."""
    exp, _ = quel3_session
    path = save_reset_settings("Q00", g0e1_amplitude=0.65)

    reset = prepare_g0e1_reset(exp, "Q00", path=path)
    prepare_g0e1_reset(exp, "Q00", path=path)

    assert reset.is_valid()
    assert reset.duration == pytest.approx(36)
    assert reset.get_frequencies() == {"Q00-g0e1": 5.6, "Q00": 5.0}
    assert abs(reset.get_sampled_sequence("Q00-g0e1")[25]) == pytest.approx(0.65)
    assert reset.get_pulse_ranges(["Q00"])["Q00"] == [range(65, 90)]
    exp.register_custom_target.assert_called_once_with(
        label="Q00-g0e1",
        frequency=5.6,
        box_id="Q3",
        port_number=2,
        qubit_label="Q00",
        target_type=TargetType.CTRL_RESET,
    )
    exp.get_pi_pulse.assert_not_called()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"g0e1_amplitude": 1.1}, "g0e1_amplitude"),
        ({"wait_duration_ns": 6.1}, "wait_duration_ns"),
        ({"drive_duration_ns": 4}, "drive_duration_ns"),
    ],
)
def test_invalid_saved_settings_fail_before_alias_deployment(
    quel3_session, save_reset_settings, settings, message
):
    """Malformed envelopes are rejected before any instrument write."""
    exp, _ = quel3_session
    path = save_reset_settings("Q00", **settings)

    with pytest.raises(ValueError, match=message):
        prepare_g0e1_reset(exp, "Q00", path=path)

    exp.register_custom_target.assert_not_called()


def test_prepare_reset_requires_calibrated_ge_inversion(
    quel3_session, save_reset_settings
):
    """Neither reset alias deployment nor an uncalibrated GE fallback occurs."""
    exp, _ = quel3_session
    exp.get_drag_pi_pulse.side_effect = CalibrationMissingError
    path = save_reset_settings("Q00")

    with pytest.raises(CalibrationMissingError):
        prepare_g0e1_reset(exp, "Q00", path=path)

    exp.register_custom_target.assert_not_called()


def test_prepare_reset_rejects_existing_alias_outside_deployed_range(
    quel3_session, save_reset_settings
):
    """An existing instrument outside the saved carrier range is not retuned."""
    exp, instruments = quel3_session
    instruments["Q00-g0e1"] = InstrumentSpec(
        alias="Q00-g0e1",
        port_id="Q3:tx_p02",
        role="TRANSMITTER",
        frequency_range_min_hz=5.2e9,
        frequency_range_max_hz=5.4e9,
    )
    path = save_reset_settings("Q00")

    with pytest.raises(ValueError, match="does not cover frequency"):
        prepare_g0e1_reset(exp, "Q00", path=path)

    exp.register_custom_target.assert_not_called()


def test_prepare_reset_is_exported_from_contrib():
    """Expose the g0e1 prepare function through both contrib entry points."""
    assert contrib.prepare_g0e1_reset is prepare_g0e1_reset
    assert experiment_contrib.prepare_g0e1_reset is prepare_g0e1_reset
