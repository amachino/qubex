"""Tests for calibrating and saving a single-tone g0e1 reset."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from qxpulse import Rect

import qubex.contrib.experiment._reset.calibration as acquisition
from qubex import contrib
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.g0e1_reset import calibrate_g0e1_reset, prepare_g0e1_reset
from qubex.contrib.experiment.gef_population_estimation import GefPopulationCalibration
from qubex.experiment.models.result import Result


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
    exp.ctx.resolve_ef_label = lambda label: f"{label}-ef"
    exp.ctx.resolve_read_label = lambda label: f"R{label}"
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
    ("fine_options", "fine_duration", "tau", "saved_duration", "decay_points"),
    [
        ({"g0e1_fine_duration_bounds_ns": (128, 2048)}, 286, 185.013, 1873.6, 6),
        ({"g0e1_fine_duration_bounds_ns": (38.7, 38.8)}, 38.8, 55.013, 573.6, 5),
        ({"g0e1_coarse_duration_ns": 32}, 32, 28.013, 303.6, 5),
    ],
    ids=["explicit-bounds", "single-sample-grid-point", "default-two-ramps"],
)
def test_calibration_saves_frequency_and_ten_decay_times(
    calibration_session,
    save_reset_settings,
    monkeypatch,
    fine_options,
    fine_duration,
    tau,
    saved_duration,
    decay_points,
):
    """Calibrate the e-population peak and save ten time constants on the sample grid."""
    exp = calibration_session
    path = save_reset_settings("Q01")
    original = yaml.safe_load(path.read_text())
    original["metadata"] = {"note": "Keep existing calibration metadata"}
    path.write_text(yaml.safe_dump(original))
    acquired = {"Q00": GefPopulationCalibration("Q00", np.zeros((3, 5)), {}, {}, 10)}
    batches = []
    frequency = 5.5905

    def measure(experiment, *, sequences, calibration, n_bootstrap, **_):
        assert experiment.policy == "off"
        assert n_bootstrap == 0
        assert calibration is (acquired if batches else None)
        index = len(batches)
        schedules = list(sequences.values())
        batches.append(schedules)
        assert all(schedule.labels == ["Q00-g0e1"] for schedule in schedules)
        if index < 2:
            assert all(
                schedule.get_frequency("Q00-g0e1") == 5.6 for schedule in schedules
            )
            expected = (
                5.6 + np.arange(-80, 11, 6) / 1000
                if index == 0
                else 5.592 + np.arange(-6, 7) / 1000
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
            pe = 0.1 + 0.7 * np.exp(-0.5 * ((frequencies - frequency) / 0.004) ** 2)
        else:
            assert schedules[0].duration == pytest.approx(256)
            assert schedules[0].get_pulse_ranges(["Q00-g0e1"])["Q00-g0e1"] == []
            durations = np.array([schedule.duration - 256 for schedule in schedules])
            pe = 0.1 + 0.72 * (1 - np.exp(-durations / tau))
            pe[0] = 0.02
        return _gef_result(sequences, pe, acquired)

    monkeypatch.setattr(acquisition, "measure_gef_populations", measure)
    result = calibrate_g0e1_reset(
        exp,
        "Q00",
        path=path,
        **fine_options,
        plot=False,
        enable_tqdm=False,
    )

    assert exp.policy == "required"
    exp.register_custom_target.assert_called_once()
    assert [len(batch) for batch in batches] == [16, 13, decay_points]
    assert result.data["success"] is True
    assert result.data["tau_ge_ns"] == pytest.approx(tau)
    decay = result.data["sweeps"]["g0e1_decay"]
    assert result.data["sweeps"]["g0e1_fine"].drive_duration_ns == pytest.approx(
        fine_duration
    )
    if fine_duration == 32:
        np.testing.assert_allclose(decay.x, [0, 32, 64, 96, 128])
    figure = result.get_figure("g0e1_decay")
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
    assert result.data["reset_parameters"]["g0e1_amplitude"] == 1.0
    saved = yaml.safe_load(path.read_text())
    entries = saved["data"]
    assert entries["Q00"] == result.data["reset_parameters"]
    assert entries["Q01"] == original["data"]["Q01"]
    assert saved["metadata"] == original["metadata"]
    assert prepare_g0e1_reset(exp, "Q00", path=path).is_valid()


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


def test_unresolved_peak_leaves_saved_settings_intact(
    calibration_session, save_reset_settings, monkeypatch
):
    """A flat sweep returns diagnostics without replacing a previous calibration."""
    path = save_reset_settings("Q00")
    previous = path.read_bytes()
    monkeypatch.setattr(
        acquisition,
        "measure_gef_populations",
        lambda _, **opts: _gef_result(
            opts["sequences"], [0.4] * len(opts["sequences"]), {}
        ),
    )

    result = calibrate_g0e1_reset(calibration_session, "Q00", path=path, plot=False)

    assert result.data["success"] is False
    assert result.data["failed_stage"] == "g0e1_coarse"
    assert list(result.data["sweeps"]) == ["g0e1_coarse"]
    assert path.read_bytes() == previous


def test_calibration_is_exported_from_contrib():
    """Expose the g0e1 calibration through both contrib entry points."""
    assert contrib.calibrate_g0e1_reset is calibrate_g0e1_reset
    assert experiment_contrib.calibrate_g0e1_reset is calibrate_g0e1_reset
