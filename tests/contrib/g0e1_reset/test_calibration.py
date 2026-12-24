"""Tests for calibrating and saving a single-tone g0e1 reset."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import plotly.graph_objects as go
import pytest
import yaml
from qxpulse import FlatTop, Rect

import qubex.contrib.experiment._reset.calibration as acquisition
from qubex import contrib
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.g0e1_reset import calibrate_g0e1_reset, prepare_g0e1_reset
from qubex.contrib.experiment.gef_population_estimation import GefPopulationCalibration
from qubex.experiment.models.result import Result
from qubex.system import TargetType


@pytest.fixture
def calibration_session(quel3_session, monkeypatch):
    """Supply the calibrations and resonator frequency used for the first sweep."""
    exp, _ = quel3_session
    system = exp.experiment_system
    system.measurement_defaults = None
    system.get_qubit = lambda _: SimpleNamespace(frequency=5.0, resonator="RQ00")
    system.get_resonator = lambda _: SimpleNamespace(
        frequency_e=6.2, frequency_g=6.19, frequency=6.18
    )
    exp.ctx.experiment_system = system
    exp.ctx.resolve_ge_label = lambda label: label
    exp.ctx.resolve_ef_label = lambda label: f"{label}-ef"
    exp.ctx.resolve_read_label = lambda label: f"R{label}"
    exp.calc_control_amplitude = Mock(side_effect=lambda _, rate: rate / 0.5)
    exp.pulse = SimpleNamespace(
        x180=lambda _: Rect(duration=10, amplitude=0.3, sampling_period=0.4)
    )
    exp.policy = "required"

    @contextmanager
    def use_reset(policy):
        previous, exp.policy = exp.policy, policy
        try:
            yield
        finally:
            exp.policy = previous

    exp.use_reset = use_reset
    monkeypatch.setattr(
        type(exp.backend_controller),
        "instrument_sampling_periods_fs",
        property(lambda _: {"Q00-g0e1": 400_000}),
    )
    return exp


def _gef_result(sequences, e_population, calibration):
    """Return GEF fits for one sweep with an e-population signal."""
    return Result(
        data={
            "calibration": calibration,
            "fits": {
                name: {
                    "Q00": SimpleNamespace(
                        population=np.array([0.98 - pe, pe, 0.02]),
                        population_standard_error=np.full(3, 0.002),
                    )
                }
                for name, pe in zip(sequences, e_population, strict=True)
            },
        }
    )


@pytest.mark.parametrize(
    (
        "options",
        "coarse_height",
        "fine_duration",
        "tau",
        "saved_duration",
        "decay_points",
        "amplitude",
    ),
    [
        ({}, 0.7, 132.8, 185.013, 1873.6, 6, 1.0),
        (
            {"target_ge_equivalent_rabi_frequency": 0.4},
            0.05,
            2048,
            1185.013,
            11873.6,
            6,
            0.8,
        ),
        (
            {"g0e1_coarse_duration": 32, "g0e1_amplitude": 0.65},
            0.7,
            32,
            28.013,
            303.6,
            5,
            0.65,
        ),
    ],
    ids=["default", "capped-fine-duration", "two-ramps"],
)
def test_calibration_saves_frequency_and_ten_decay_times(
    calibration_session,
    save_reset_settings,
    monkeypatch,
    caplog,
    options,
    coarse_height,
    fine_duration,
    tau,
    saved_duration,
    decay_points,
    amplitude,
):
    """Calibrate the e-population peak and save ten time constants on the sample grid."""
    exp = calibration_session
    path = save_reset_settings("Q01")
    original = yaml.safe_load(path.read_text())
    assert isinstance(original, dict)
    original["metadata"] = {"note": "Keep existing calibration metadata"}
    path.write_text(yaml.safe_dump(original))
    acquired = {"Q00": GefPopulationCalibration("Q00", np.zeros((3, 5)), {}, {}, 10)}
    batches = []
    shown = []
    frequency = 5.5905

    def measure(experiment, *, sequences, calibration, n_bootstrap, **_):
        assert experiment.policy == "off"
        assert n_bootstrap == 0
        assert calibration is (acquired if batches else None)
        index = len(batches)
        schedules = list(sequences.values())
        batches.append(schedules)
        assert all(schedule.labels == ["Q00-g0e1"] for schedule in schedules)
        driven = schedules[0 if index < 2 else 1]
        expected_pulse = FlatTop(
            duration=driven.duration - 256,
            tau=16,
            amplitude=amplitude,
            sampling_period=0.4,
        )
        assert np.max(np.abs(driven.get_sampled_sequence("Q00-g0e1"))) == pytest.approx(
            np.max(np.abs(expected_pulse.values))
        )
        if index < 2:
            assert all(
                schedule.get_frequency("Q00-g0e1") == 5.6 for schedule in schedules
            )
            expected = (
                5.6 + np.arange(-75, 16, 6) / 1000
                if index == 0
                else 5.591 + np.arange(-6, 7) * 0.0015
            )
            samples = np.stack(
                [
                    schedule.get_sampled_sequence("Q00-g0e1")[1:3]
                    for schedule in schedules
                ]
            )
            frequencies = 5.6 - np.angle(samples[:, 1] / samples[:, 0]) / (
                2 * np.pi * 0.4
            )
            np.testing.assert_allclose(frequencies, expected, atol=1e-12)
            height = coarse_height if index == 0 else 0.7
            pe = 0.1 + height * np.exp(-0.5 * ((frequencies - frequency) / 0.004) ** 2)
        else:
            assert schedules[0].duration == pytest.approx(256)
            assert schedules[0].get_pulse_ranges(["Q00-g0e1"])["Q00-g0e1"] == []
            durations = np.array([schedule.duration - 256 for schedule in schedules])
            pe = 0.1 + 0.72 * (1 - np.exp(-durations / tau))
            pe[0] = 0.02
        return _gef_result(sequences, pe, acquired)

    def show(figure):
        [title] = figure.layout.annotations
        stage = title.text.split("<br>", 1)[0]
        shown.append(
            (stage, len(batches), any(trace.name == "Fit" for trace in figure.data))
        )

    monkeypatch.setattr(acquisition, "measure_gef_populations", measure)
    monkeypatch.setattr(go.Figure, "show", show)
    result = calibrate_g0e1_reset(
        exp,
        "Q00",
        path=path,
        **options,
        plot=True,
        enable_tqdm=False,
    )

    assert exp.policy == "required"
    assert shown == [
        ("g0e1_coarse", 1, False),
        ("g0e1_fine", 2, True),
        ("g0e1_decay", 3, True),
    ]
    exp.register_custom_target.assert_called_once()
    if "g0e1_amplitude" in options:
        exp.calc_control_amplitude.assert_not_called()
    else:
        exp.calc_control_amplitude.assert_called_once_with(
            "Q00", options.get("target_ge_equivalent_rabi_frequency", 1.0)
        )
    assert [len(batch) for batch in batches] == [16, 13, decay_points]
    assert result.data["success"] is True
    assert result.data["tau_ge_ns"] == pytest.approx(tau)
    if fine_duration == 2048:
        assert "estimated g0e1 fine duration" in caplog.text
        assert "using 2048 ns" in caplog.text
    decay = result.data["sweeps"]["g0e1_decay"]
    assert result.data["sweeps"]["g0e1_coarse"].drive_duration_ns == pytest.approx(
        options.get("g0e1_coarse_duration", 256)
    )
    assert result.data["sweeps"]["g0e1_fine"].drive_duration_ns == pytest.approx(
        fine_duration
    )
    if fine_duration == 32:
        np.testing.assert_allclose(decay.x, [0, 32, 64, 96, 128])
    figure = result.get_figure("g0e1_decay")
    [decay_title] = [annotation.text for annotation in figure.layout.annotations]
    assert f"g0e1 amp {amplitude:g}" in decay_title
    assert f"Drive sweep 0–{decay.x[-1]:g} ns" in decay_title
    frequency_figure = result.get_figure("g0e1_frequency")
    coarse_title, fine_title = [
        annotation.text for annotation in frequency_figure.layout.annotations
    ]
    assert f"g0e1 amp {amplitude:g}" in coarse_title
    assert f"Drive {options.get('g0e1_coarse_duration', 256):g} ns" in coarse_title
    assert f"Drive {fine_duration:g} ns" in fine_title
    traces = figure.to_dict()["data"]
    assert figure.layout.width == 600
    assert traces[1]["x"][0] == 0
    assert traces[1]["y"][0] == pytest.approx(0.02)
    assert traces[-1]["x"][0] == decay.x[1]
    assert result.data["reset_parameters"]["g0e1_frequency_ghz"] == pytest.approx(
        frequency, abs=1e-4
    )
    assert result.data["reset_parameters"]["drive_duration_ns"] == pytest.approx(
        saved_duration
    )
    assert result.data["reset_parameters"]["g0e1_amplitude"] == pytest.approx(amplitude)
    saved = yaml.safe_load(path.read_text())
    assert isinstance(saved, dict)
    entries = saved["data"]
    assert entries["Q00"] == result.data["reset_parameters"]
    assert entries["Q01"] == original["data"]["Q01"]
    assert saved["metadata"] == original["metadata"]
    assert prepare_g0e1_reset(exp, "Q00", path=path).is_valid()


@pytest.mark.parametrize(
    ("fine_population", "expected_frequency", "fit_window"),
    [
        (
            [
                0.30,
                0.37,
                0.49,
                0.54624,
                0.56244,
                0.56097,
                0.56616,
                0.57241,
                0.56613,
                0.57209,
                0.54961,
                0.56029,
                0.44,
            ],
            5.593261117,
            (2, 11),
        ),
        ([0.20] + [0.50] * 7 + [0.20] * 5, 5.5835, None),
        ([0.50] * 5 + [0.20] * 8, 5.582, None),
        ([0.20] * 8 + [0.50] * 5, 5.594, None),
        (
            [
                0.11,
                0.12,
                0.13,
                0.14,
                0.15,
                0.20,
                0.588,
                0.43,
                0.53,
                0.55,
                0.582,
                0.592,
                0.60,
            ],
            5.600,
            None,
        ),
    ],
    ids=[
        "broad-interior-peak",
        "flat-peak",
        "flat-left-edge",
        "flat-right-edge",
        "measured-edge-peak",
    ],
)
def test_calibration_uses_the_selected_fine_frequency_for_decay(
    calibration_session,
    monkeypatch,
    tmp_path,
    fine_population,
    expected_frequency,
    fit_window,
):
    """Pass the fitted or measured e-population peak frequency to the decay sweep."""
    acquired = {"Q00": GefPopulationCalibration("Q00", np.zeros((3, 5)), {}, {}, 10)}

    def measure(exp, *, sequences, progress_label, **_):
        if progress_label == "g0e1 coarse":
            offsets = np.arange(len(sequences)) - 11
            population = 0.1 + 0.7 * np.exp(-0.5 * (offsets / 2) ** 2)
        elif progress_label == "g0e1 fine":
            population = fine_population
        else:
            assert progress_label == "g0e1 decay"
            for schedule in sequences.values():
                assert schedule.get_frequency("Q00-g0e1") == pytest.approx(
                    expected_frequency, abs=1e-8
                )
            durations = np.array(
                [schedule.duration - 256 for schedule in sequences.values()]
            )
            population = 0.1 + 0.72 * (1 - np.exp(-durations / 150))
        return _gef_result(sequences, population, acquired)

    monkeypatch.setattr(acquisition, "measure_gef_populations", measure)
    result = calibrate_g0e1_reset(
        calibration_session, "Q00", path=tmp_path / "reset.yaml", plot=False
    )

    assert result.data["success"] is True, result.data["message"]
    assert result.data["g0e1_frequency_ghz"] == pytest.approx(
        expected_frequency, abs=1e-8
    )
    fine = result.data["sweeps"]["g0e1_fine"]
    if fit_window is None:
        assert fine.fit is None
    else:
        assert fine.fit is not None
        np.testing.assert_allclose(
            fine.fit[0][[0, -1]], fine.x[list(fit_window)], rtol=0, atol=1e-12
        )


@pytest.mark.parametrize(
    ("options", "conversion_error", "message"),
    [
        (
            {},
            ValueError("Rabi parameters are not stored."),
            r"obtain_rabi_params.*g0e1_amplitude",
        ),
        (
            {},
            TypeError("Rabi frequency is None."),
            r"obtain_rabi_params.*g0e1_amplitude",
        ),
        (
            {"g0e1_amplitude": 0.8, "target_ge_equivalent_rabi_frequency": 0.4},
            None,
            "Specify either",
        ),
    ],
)
def test_calibration_rejects_unusable_drive_amplitude(
    calibration_session, options, conversion_error, message
):
    """Stop before deploying an alias if the drive amplitude cannot be resolved."""
    exp = calibration_session
    exp.calc_control_amplitude.side_effect = conversion_error

    with pytest.raises(ValueError, match=message):
        calibrate_g0e1_reset(exp, "Q00", plot=False, **options)

    exp.register_custom_target.assert_not_called()


def test_calibration_rejects_too_few_driven_durations_before_acquisition(
    calibration_session, monkeypatch, tmp_path
):
    """Reject a decay grid that counts the drive-off reference as a fitted point."""
    monkeypatch.setattr(
        acquisition,
        "measure_gef_populations",
        lambda *args, **kwargs: pytest.fail("Invalid decay grid reached acquisition."),
    )
    with pytest.raises(ValueError, match="four positive factors"):
        calibrate_g0e1_reset(
            calibration_session,
            "Q00",
            path=tmp_path / "g0e1_reset.yaml",
            g0e1_decay_duration_factors=[0, 0.5, 1, 2],
            plot=False,
        )

    calibration_session.register_custom_target.assert_not_called()


def test_decay_fit_uses_the_first_driven_point_as_its_time_origin():
    """Resolve the time constant when extrapolation to zero would exceed the fit bounds."""
    durations = np.array([0.0, 32.0, 52.0, 72.0, 132.0, 232.0])
    population = 0.9 - 0.75 * np.exp(-(durations - durations[1]) / 50)
    population[0] = 0.02
    sweep = acquisition._Sweep(  # noqa: SLF001
        durations,
        np.column_stack((0.98 - population, population, np.full(6, 0.02))),
        np.full((6, 3), 0.002),
        "Drive duration (ns)",
    )

    tau = acquisition._decay_time(sweep, 1, "g0e1_decay")  # noqa: SLF001

    assert tau == pytest.approx(50)
    assert sweep.fit is not None
    np.testing.assert_allclose(sweep.fit[0][[0, -1]], durations[[1, -1]])


@pytest.mark.parametrize(
    ("frequency_options", "reference"),
    [({}, 5.6), ({"g0e1_coarse_center_frequency": 5.61}, 5.61)],
)
def test_recalibration_uses_selected_reference_with_a_saved_frequency_and_alias(
    calibration_session, save_reset_settings, monkeypatch, frequency_options, reference
):
    """Sweep around the selected reference when a calibration and alias already exist."""
    exp = calibration_session
    path = save_reset_settings("Q00", g0e1_frequency_ghz=5.59)
    previous = path.read_bytes()
    exp.register_custom_target(
        label="Q00-g0e1",
        frequency=5.59,
        box_id="Q3",
        port_number=2,
        qubit_label="Q00",
        target_type=TargetType.CTRL_RESET,
    )
    exp.register_custom_target.reset_mock()
    monkeypatch.setattr(
        acquisition,
        "measure_gef_populations",
        lambda _, **opts: _gef_result(
            opts["sequences"], [0.4] * len(opts["sequences"]), {}
        ),
    )

    result = calibrate_g0e1_reset(
        exp, "Q00", path=path, plot=False, **frequency_options
    )

    assert result.data["success"] is False
    assert result.data["failed_stage"] == "g0e1_coarse"
    assert list(result.data["sweeps"]) == ["g0e1_coarse"]
    np.testing.assert_allclose(
        result.data["sweeps"]["g0e1_coarse"].x,
        reference + np.arange(-75, 16, 6) / 1000,
    )
    exp.register_custom_target.assert_not_called()
    assert path.read_bytes() == previous


def test_calibration_is_exported_from_contrib():
    """Expose the g0e1 calibration through both contrib entry points."""
    assert contrib.calibrate_g0e1_reset is calibrate_g0e1_reset
    assert experiment_contrib.calibrate_g0e1_reset is calibrate_g0e1_reset
