"""Tests for contributed native ECR calibration and construction."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from plotly.graph_objects import Figure

from qubex import contrib
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.native_ecr import (
    _compensate_pi,
    _extra_points,
    _StarkShift,
    calibrate_native_ecr,
    measure_cr_stark_shift,
    native_ecr,
)
from qubex.experiment.experiment_constants import CALIBRATION_SHOTS
from qubex.experiment.experiment_exceptions import CalibrationMissingError
from qubex.experiment.models.calibration_note import CalibrationNote
from qubex.measurement.measurement_constraint_profile import (
    MeasurementConstraintProfile,
)
from qubex.pulse import (
    Arbitrary,
    Drag,
    FlatTop,
    PulseSchedule,
    Rect,
    get_sampling_period,
)

_CONTROL = "Q0"
_TARGET = "Q1"
_CR = "Q0-Q1"
_NOTE_KEY = "native_ecr_params"
_READ = "RQ0"


def test_native_ecr_functions_are_exported_from_contrib() -> None:
    """Both contrib namespaces expose the original native ECR functions."""
    for function in (calibrate_native_ecr, measure_cr_stark_shift, native_ecr):
        name = function.__name__
        for package in (contrib, experiment_contrib):
            assert name in package.__all__
            assert getattr(package, name) is function


class _Sweeps:
    """Simulate target-Z readout with a known 90-degree crossing."""

    def __init__(self, root: float = 0.5) -> None:
        self.root = root
        self.flat = False
        self.calls: list[Any] = []
        self.ramsey_calls: list[Any] = []
        self.ramsey_shots: list[int] = []
        self.stark_shift = 0.007
        self.contrast = 0.9

    def sweep_parameter(self, sequence: Any, **kwargs: Any) -> Any:
        amplitudes = np.asarray(kwargs["sweep_range"])
        schedule = sequence(float(amplitudes[0])).repeated(kwargs.get("repetitions", 1))
        n = round(-schedule.get_sequence(_CR).final_frame_shift / np.pi)
        assert n in (1, 3, 5)
        self.calls.append(
            SimpleNamespace(
                amplitudes=amplitudes, schedule=schedule, n=n, n_shots=kwargs["n_shots"]
            )
        )
        initial_states = kwargs["initial_states"]
        assert initial_states[_CONTROL] == "0"
        sign = 1 if initial_states[_TARGET] == "0" else -1
        signal = (
            np.zeros_like(amplitudes)
            if self.flat
            else (1.02 - 0.04 * n)
            * np.cos(n * (np.pi / 2 + np.pi * (amplitudes - self.root)))
        )
        return SimpleNamespace(
            data={_TARGET: SimpleNamespace(normalized=0.1 + sign * signal)}
        )

    async def run_sweep_measurement(self, schedule: Any, **kwargs: Any) -> Any:
        assert kwargs["final_measurement"] is False
        points = [schedule(int(index)) for index in kwargs["sweep_values"]]
        self.ramsey_calls.append(points)
        self.ramsey_shots.append(kwargs["n_shots"])
        results = []
        for index, _ in enumerate(points):
            length, branch = divmod(index, 4)
            state, axis = divmod(branch, 2)
            # Opposite target-conditioned shifts cancel in the complex average.
            frequency = self.stark_shift + (-1) ** state * 0.001
            phase = -2 * np.pi * frequency * (length * 8)
            value = self.contrast * (np.cos(phase) if axis == 0 else np.sin(phase))
            results.append(
                SimpleNamespace(data={_CONTROL: [SimpleNamespace(kerneled=value)]})
            )
        return SimpleNamespace(results=results)


@pytest.fixture
def experiment(tmp_path: Path) -> Any:
    """Provide CR characterization and an offline measurement service."""
    note = CalibrationNote("chip", calibration_dir=tmp_path)
    note.update_cr_param(
        _CR,
        {
            "target": _CR,
            "duration": 0.0,
            "ramptime": 8.0,
            "cr_amplitude": 0.4,
            "cr_phase": 0.2,
            "cr_beta": 0.0,
            "cancel_amplitude": 0.1,
            "cancel_phase": 0.4,
            "cancel_beta": 0.0,
            "rotary_amplitude": 0.0,
            "zx_rotation_rate": 1 / (8 * 56 * 0.5),
        },
    )
    x180 = Drag(duration=24, amplitude=0.25, beta=0.4)
    x90 = FlatTop(duration=16, amplitude=0.12, tau=4)
    return SimpleNamespace(
        calib_note=note,
        ctx=SimpleNamespace(
            calib_note=note,
            calibration_valid_days=14,
            cr_pair=lambda _: (_CONTROL, _TARGET),
            measurement=SimpleNamespace(
                sampling_period=get_sampling_period(),
                constraint_profile=MeasurementConstraintProfile.quel1(),
            ),
            reset_awg_and_capunits=lambda **kwargs: None,
            resolve_read_label=lambda _: _READ,
            targets={
                label: SimpleNamespace(
                    channel=SimpleNamespace(port=SimpleNamespace(id=port))
                )
                for label, port in (
                    (_CONTROL, "control"),
                    (_CR, "control"),
                    (_TARGET, "target"),
                )
            },
            qubits={
                _CONTROL: SimpleNamespace(frequency=5.0),
                _TARGET: SimpleNamespace(frequency=5.2),
            },
        ),
        pulse=SimpleNamespace(
            get_drag_pi_pulse=lambda target: x180,
            x180=lambda target: x180,
            x90=lambda target: x90,
            readout=lambda target: Rect(duration=32, amplitude=0.1),
            rabi_params={_CONTROL: SimpleNamespace(normalize=np.real)},
            calc_control_amplitude=lambda target, rate: (
                rate * (5.0 if target == _CONTROL else 1.0)
            ),
        ),
        measurement_service=_Sweeps(),
    )


@pytest.mark.parametrize("shift", [0.007, -0.004])
def test_stark_ramsey_resolves_the_physical_frequency_sign(
    experiment: Any, shift: float
) -> None:
    """Control-only XY Ramsey keeps the interval fixed and recovers either Stark sign."""
    calibrate_native_ecr(experiment, _CR, zx45_duration=64, x180_overlap=4, plot=False)
    experiment.measurement_service.stark_shift = shift
    result = measure_cr_stark_shift(experiment, _CR, plot=False)

    assert result["shift_ghz"] == pytest.approx(shift, abs=1e-12)
    assert result["reference_amplitude"] == pytest.approx(0.5, abs=1e-8)
    assert result.figures is not None
    assert set(result.figures) == {"phase"}
    phase_plot = result.get_figure("phase").to_plotly_json()
    assert [trace["mode"] for trace in phase_plot["data"]] == ["lines", "markers"]
    assert "Reference CR amplitude = 0.500000" in phase_plot["layout"]["title"]["text"]
    assert f"Stark shift = {shift * 1000:+.2f}" in phase_plot["layout"]["title"]["text"]
    (points,) = experiment.measurement_service.ramsey_calls
    assert experiment.measurement_service.ramsey_shots == [CALIBRATION_SHOTS]
    assert len(points) == 52
    assert len({point.duration for point in points}) == 1
    assert _READ in points[0].labels
    assert len(points[0].get_sequence(_CR).get_flattened_waveforms()) >= 1
    assert np.count_nonzero(points[0].values[_CR]) == 16 // round(get_sampling_period())


def test_standalone_stark_ramsey_uses_the_tomography_estimate(experiment: Any) -> None:
    """Without saved native ECR parameters, measure at the estimated gate amplitude."""
    result = measure_cr_stark_shift(experiment, _CR, plot=False)

    rate = experiment.ctx.calib_note.cr_params[_CR]["zx_rotation_rate"]
    assert result["reference_amplitude"] == pytest.approx(1 / (8 * rate * (80 - 8)))


def test_stark_calibration_handles_a_one_sample_cr_flat_top(experiment: Any) -> None:
    """With no ramps, even the shortest flat top needs no DRAG derivative."""
    seed = experiment.calib_note.cr_params[_CR]
    seed["ramptime"] = 0.0
    seed["cancel_beta"] = 0.125
    experiment.measurement_service.stark_shift = 0.0
    dt = get_sampling_period()

    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=56,
        stark_compensation=True,
        stark_flattop_lengths=[0.0, dt, 2 * dt],
        plot=False,
    )

    assert result["success"] is True
    (points,) = experiment.measurement_service.ramsey_calls
    assert np.count_nonzero(points[0].values[_CR]) == 0
    assert np.count_nonzero(points[4].values[_CR]) == 1


def test_stark_ramsey_uses_the_registered_cr_label(experiment: Any) -> None:
    """Use the supplied CR label to find tomography data for the directed pair."""
    label = "CR01"
    note = experiment.ctx.calib_note
    note.update_cr_param(label, {**note.cr_params[_CR], "target": label})
    note.remove_cr_param(_CR)
    experiment.ctx.targets[label] = experiment.ctx.targets[_CR]

    result = measure_cr_stark_shift(experiment, label, plot=False)

    assert result["success"] is True
    (points,) = experiment.measurement_service.ramsey_calls
    assert label in points[-1].labels


def test_standalone_stark_ramsey_limits_drives_on_the_same_output(
    experiment: Any,
) -> None:
    """An inferred reference fits the simultaneous CR and target envelopes."""
    cr = experiment.ctx.calib_note.cr_params[_CR]
    cr["cancel_amplitude"] = 0.8
    cr["cancel_phase"] = 0.0
    experiment.ctx.targets[_TARGET].channel.port.id = "control"

    result = measure_cr_stark_shift(experiment, _CR, plot=False)

    (points,) = experiment.measurement_service.ramsey_calls
    cr_iq = abs(points[-1].values[_CR])
    cancel_iq = abs(points[-1].values[_TARGET])
    active = cr_iq > 0
    assert np.max(cr_iq[active] + cancel_iq[active]) == pytest.approx(1.0)
    assert result["reference_amplitude"] == pytest.approx(np.max(cr_iq))


def test_stark_compensation_is_applied_before_the_final_sweep(experiment: Any) -> None:
    """The compensated sweep measures one reference and rebuilds the same corrected pulse."""
    experiment.measurement_service.root = 0.54
    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        x180_overlap=8,
        stark_compensation=True,
        n_shots=512,
        plot=False,
    )

    assert experiment.measurement_service.ramsey_shots == [512]
    assert {call.n_shots for call in experiment.measurement_service.calls} == {512}
    assert result["stark_ramsey"]["reference_amplitude"] == pytest.approx(0.5)
    assert result["stark_ramsey"]["stderr_ghz"] >= 0
    assert result["success"] is True
    assert result["root"] == pytest.approx(0.54)
    assert result["amplitude_range"][-1] == pytest.approx(0.58)
    assert result.figures is not None
    assert set(result.figures) == {"stark_phase"}
    experiment.calib_note.save()
    reloaded = CalibrationNote("chip", file_path=experiment.calib_note.file_path)
    saved = reloaded.get_property(_NOTE_KEY, _CR, valid_days=14)
    assert saved == result["native_ecr_calibration"]
    assert saved["zx45_duration"] == 64.0
    assert saved["stark_shift"] == pytest.approx(0.007)
    assert saved["stark_shift_reference_amplitude"] == pytest.approx(0.5)
    expected_beta = -1 / (2 * np.pi * (5.0 - 5.2))
    assert saved["cr_beta"] == pytest.approx(expected_beta)
    assert {"duration", "shift_ghz", "stderr_ghz"}.isdisjoint(saved)
    experiment.calib_note = reloaded
    experiment.ctx.calib_note = reloaded
    plain = native_ecr(experiment, _CR, stark_compensation=False)
    corrected = native_ecr(experiment, _CR)
    for label in (_CR, _TARGET):
        np.testing.assert_array_equal(plain.values[label], corrected.values[label])
    np.testing.assert_allclose(
        abs(plain.values[_CONTROL]), abs(corrected.values[_CONTROL]), atol=1e-12
    )
    assert not np.allclose(plain.values[_CONTROL], corrected.values[_CONTROL])
    np.testing.assert_allclose(
        corrected.values[_CONTROL], result["pulse_schedule"].values[_CONTROL]
    )
    first_trial = experiment.measurement_service.calls[0]
    ramsey_point = experiment.measurement_service.ramsey_calls[0][0]
    for sequence in (ramsey_point, first_trial.schedule):
        lobe = next(
            wave
            for wave in sequence.get_sequence(_CR).get_flattened_waveforms()
            if isinstance(wave, FlatTop)
        )
        assert lobe.beta == pytest.approx(expected_beta)
    trial = native_ecr(experiment, _CR, cr_amplitude=float(first_trial.amplitudes[0]))
    np.testing.assert_allclose(
        first_trial.schedule.values[_CONTROL], trial.values[_CONTROL], atol=1e-12
    )
    amplitude = 0.9 * float(result["root"])
    smaller = native_ecr(experiment, _CR, cr_amplitude=amplitude)
    # The ge amplitude is unchanged. Only the phase correction scales.
    active = abs(plain.values[_CONTROL]) > 1e-12
    phase = np.angle(
        corrected.values[_CONTROL][active] / plain.values[_CONTROL][active]
    )
    smaller_phase = np.angle(
        smaller.values[_CONTROL][active] / plain.values[_CONTROL][active]
    )
    np.testing.assert_allclose(smaller_phase, 0.81 * phase, atol=1e-12)


@pytest.mark.parametrize("shift", [-0.006, 0.006])
def test_pi_chirp_is_centered_and_tracks_the_complex_cr_power(shift: float) -> None:
    """RF frequency follows IQ power in both lobes and vanishes in the gap."""
    cr = np.array([0.4 + 0.1j, 0.2 - 0.15j, 0, 0, 0, -0.2 - 0.15j, -0.4 + 0.1j])
    pi = Arbitrary(np.linspace(0.2, 0.6, cr.size) + 0.1j)
    reference = _StarkShift(shift, 0.4)
    corrected = _compensate_pi(pi, cr, reference)
    phase = np.unwrap(np.angle(corrected.values / pi.values))
    np.testing.assert_allclose(phase, -phase[::-1], atol=1e-12)
    assert phase[cr.size // 2] == pytest.approx(0, abs=1e-12)

    # RF phase has the opposite sign to the library's complex envelope.
    measured_frequency = -np.diff(phase) / (2 * np.pi * pi.sampling_period)
    expected = shift * (np.abs(cr) / reference.reference_amplitude) ** 2
    np.testing.assert_allclose(
        measured_frequency, (expected[:-1] + expected[1:]) / 2, atol=1e-12
    )
    np.testing.assert_allclose(measured_frequency[2:4], 0, atol=1e-12)
    np.testing.assert_allclose(abs(corrected.values), abs(pi.values), atol=1e-12)


def test_disabling_cr_drag_overrides_the_characterization_beta(experiment: Any) -> None:
    """Disabling CR DRAG preserves the separate cancel-tone coefficient."""
    seed = experiment.calib_note.cr_params[_CR]
    seed["cr_beta"] = 0.25
    seed["cancel_beta"] = 0.125

    result = calibrate_native_ecr(
        experiment, _CR, zx45_duration=64, use_drag=False, plot=False
    )

    entry = result["native_ecr_calibration"]
    assert entry["cr_beta"] == 0.0
    assert entry["cancel_beta"] == 0.125
    assert seed["cr_beta"] == 0.25
    trial = experiment.measurement_service.calls[0].schedule
    first_lobe = trial.get_sequence(_CR).get_flattened_waveforms()[0]
    assert isinstance(first_lobe, FlatTop)
    assert first_lobe.beta is None


def test_cr_drag_requires_nonzero_detuning_before_acquisition(experiment: Any) -> None:
    """Reject degenerate frequencies before either measurement stage."""
    experiment.ctx.qubits[_TARGET].frequency = experiment.ctx.qubits[_CONTROL].frequency

    with pytest.raises(ValueError, match="CR DRAG requires a finite, nonzero detuning"):
        calibrate_native_ecr(experiment, _CR, stark_compensation=True, plot=False)

    assert experiment.measurement_service.ramsey_calls == []
    assert experiment.measurement_service.calls == []


def test_zero_stark_shift_preserves_the_original_pi(experiment: Any) -> None:
    """Zero correction leaves the original calibrated samples exactly intact."""
    experiment.measurement_service.stark_shift = 0.0
    experiment.measurement_service.root = 0.47
    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        x180_overlap=8,
        stark_compensation=True,
        plot=False,
    )

    assert result["stark_ramsey"]["shift_ghz"] == 0.0
    plain = native_ecr(experiment, _CR, stark_compensation=False)
    corrected = native_ecr(experiment, _CR, stark_compensation=True)
    for label in (_CONTROL, _CR, _TARGET):
        np.testing.assert_array_equal(corrected.values[label], plain.values[label])


@pytest.mark.parametrize("stark_compensation", [False, True])
def test_playback_checks_the_shared_output(
    experiment: Any, stark_compensation: bool
) -> None:
    """Individually valid overlapping tones can exceed the shared output limit."""
    experiment.measurement_service.root = 0.47
    calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        x180_overlap=12,
        stark_compensation=stark_compensation,
        plot=False,
    )
    experiment.calib_note.get_property(_NOTE_KEY, _CR)["x180_amplitude"] = 0.98

    with pytest.raises(ValueError, match="shared output"):
        native_ecr(experiment, _CR)


def test_calibration_requires_a_control_drag_pi_pulse(experiment: Any) -> None:
    """Reject missing DRAG π data before either measurement stage."""

    def missing(target: str) -> None:
        raise CalibrationMissingError(
            "DRAG π pulse parameters are not stored.", target=target
        )

    experiment.pulse.get_drag_pi_pulse = missing
    with pytest.raises(CalibrationMissingError, match="DRAG π pulse parameters"):
        calibrate_native_ecr(experiment, _CR, stark_compensation=True, plot=False)

    assert experiment.measurement_service.ramsey_calls == []
    assert experiment.measurement_service.calls == []


def test_saved_ecr_requires_the_saved_control_drag_parameters(experiment: Any) -> None:
    """Request recalibration if a saved XI180 parameter is missing."""
    calibrate_native_ecr(experiment, _CR, zx45_duration=64, plot=False)
    experiment.calib_note.get_property(_NOTE_KEY, _CR).pop("x180_beta", None)

    with pytest.raises(ValueError, match=r"x180_beta.*Recalibrate native ECR"):
        native_ecr(experiment, _CR)


@pytest.mark.parametrize("rebuild", [False, True])
def test_native_ecr_rejects_a_zero_amplitude_control_pi(
    experiment: Any, rebuild: bool
) -> None:
    """Validate the XI180 amplitude both during calibration and when rebuilding."""
    if rebuild:
        calibrate_native_ecr(experiment, _CR, zx45_duration=64, plot=False)
        experiment.calib_note.get_property(_NOTE_KEY, _CR)["x180_amplitude"] = 0.0
        with pytest.raises(ValueError, match="control X180 has zero amplitude"):
            native_ecr(experiment, _CR)
    else:
        experiment.pulse.get_drag_pi_pulse = lambda _: Drag(
            duration=24, amplitude=0.0, beta=0.4
        )
        with pytest.raises(ValueError, match="control X180 has zero amplitude"):
            calibrate_native_ecr(
                experiment, _CR, zx45_duration=64, stark_compensation=True, plot=False
            )
        assert experiment.measurement_service.calls == []
        assert experiment.measurement_service.ramsey_calls == []


def test_uncorrected_calibration_respects_the_shared_output_limit(
    experiment: Any,
) -> None:
    """Reject an overlapping grid above the shared output limit before measurement."""
    experiment.pulse.get_drag_pi_pulse = lambda _: Drag(
        duration=24, amplitude=0.98, beta=0.1
    )
    with pytest.raises(ValueError, match="CR amplitude limit"):
        calibrate_native_ecr(
            experiment,
            _CR,
            zx45_duration=64,
            x180_overlap=12,
            amplitude_range=[0.4, 0.5],
            plot=False,
        )

    assert experiment.measurement_service.calls == []


@pytest.mark.parametrize("plot", [False, True])
def test_low_contrast_stark_fit_never_reaches_amplitude_calibration(
    experiment: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    plot: bool,
) -> None:
    """An unresolvable Ramsey result leaves existing calibration data intact."""
    shown = []
    monkeypatch.setattr(Figure, "show", lambda figure: shown.append(figure))
    experiment.measurement_service.contrast = 0.01
    note = experiment.ctx.calib_note
    note.put_property(_NOTE_KEY, _CR, {"cr_amplitude": 0.3})

    result = calibrate_native_ecr(
        experiment, _CR, zx45_duration=64, stark_compensation=True, plot=plot
    )

    assert result["success"] is False
    assert "contrast" in str(result["message"])
    assert "pulse_schedule" not in result
    assert experiment.measurement_service.calls == []
    assert note.get_property(_NOTE_KEY, _CR)["cr_amplitude"] == 0.3
    assert result.figure is None
    assert "xy" in result
    assert "contrast" in result
    assert shown == []
    assert (str(result["message"]) in capsys.readouterr().out) is plot


def test_stark_sweep_rejects_explicit_amplitudes_above_the_output_limit(
    experiment: Any,
) -> None:
    """An explicit sweep above the output limit fails before acquisition."""
    with pytest.raises(ValueError, match="CR amplitude limit"):
        calibrate_native_ecr(
            experiment,
            _CR,
            zx45_duration=64,
            stark_compensation=True,
            max_amplitude=0.52,
            amplitude_range=np.linspace(0.43, 0.55, 15),
            plot=False,
        )

    assert experiment.measurement_service.ramsey_calls == []
    assert experiment.measurement_service.calls == []


@pytest.mark.parametrize("stop", [0.50, 0.56])
def test_stark_sweep_crosses_the_reference(experiment: Any, stop: float) -> None:
    """Both explicit and extended grids can measure above the Ramsey reference."""
    sweeps = experiment.measurement_service
    sweeps.root = 0.54

    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        stark_compensation=True,
        amplitude_range=np.linspace(0.40, stop, 21),
        plot=False,
    )

    (ramsey_points,) = sweeps.ramsey_calls
    samples = ramsey_points[-1].values[_CR]
    active = samples[samples != 0]
    # CR DRAG can make the ramp IQ magnitude larger than the flat-top amplitude.
    assert abs(active[len(active) // 2]) == pytest.approx(0.5)
    assert result["success"] is True
    assert result["root"] == pytest.approx(0.54)
    assert result["expansion_count"] == int(stop <= 0.50)


def test_stark_ramsey_uses_the_output_limit_when_prediction_is_higher(
    experiment: Any,
) -> None:
    """A prediction above the output limit still permits a capped Ramsey and grid."""
    sweeps = experiment.measurement_service
    sweeps.root = 0.43
    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        stark_compensation=True,
        max_amplitude=0.46,
        plot=False,
    )

    (ramsey_points,) = sweeps.ramsey_calls
    samples = ramsey_points[-1].values[_CR]
    active = samples[samples != 0]
    assert abs(active[len(active) // 2]) == pytest.approx(0.46)
    assert result["predicted_cr_amplitude"] == pytest.approx(0.5)
    assert result["amplitude_range"][-1] == pytest.approx(0.46)
    assert result["root"] == pytest.approx(0.43)


def test_calibration_persists_a_rebuildable_ecr(experiment: Any) -> None:
    """The calibrated gate is usable in memory and persists on explicit save."""
    note = experiment.calib_note
    initial_cr = dict(note.cr_params[_CR])
    result = calibrate_native_ecr(
        experiment, _CR, zx45_duration=64, x180_overlap=4, plot=False
    )
    assert result["root"] == pytest.approx(0.5, abs=1e-8)
    assert note.cr_params[_CR] == initial_cr
    assert not note.file_path.exists()
    np.testing.assert_allclose(
        native_ecr(experiment, _CR).values[_CR], result["pulse_schedule"].values[_CR]
    )

    experiment.calib_note.save()
    reloaded = CalibrationNote("chip", file_path=note.file_path)
    saved = reloaded.get_property(_NOTE_KEY, _CR, valid_days=14)
    assert saved["stark_shift"] is None
    assert saved["stark_shift_reference_amplitude"] is None
    assert saved["x180_overlap"] == 4.0
    assert saved["x180_duration"] == 24.0
    assert saved["x180_amplitude"] == 0.25
    assert saved["x180_beta"] == 0.4
    assert saved["cancel_amplitude"] == pytest.approx(0.125, abs=1e-8)
    assert saved["rotary_amplitude"] == pytest.approx(
        9 * initial_cr["zx_rotation_rate"] * 0.5, abs=1e-8
    )
    reloaded.remove_cr_param(_CR)
    experiment.calib_note = reloaded
    experiment.ctx.calib_note = reloaded
    pi = experiment.pulse.get_drag_pi_pulse(_CONTROL)
    updated_pi = Drag(duration=32, amplitude=0.32, beta=-0.1)
    experiment.pulse.get_drag_pi_pulse = lambda _: updated_pi
    experiment.pulse.x180 = lambda _: updated_pi
    rebuilt = native_ecr(experiment, _CR)
    assert rebuilt.duration == pytest.approx(144.0, abs=1e-9)
    dt = get_sampling_period()
    pi_start = round((64 - 4) / dt)
    np.testing.assert_allclose(
        rebuilt.values[_CONTROL][pi_start : pi_start + pi.length],
        pi.values,
        rtol=1e-7,
        atol=1e-12,
    )
    lobe_count = round(64 / dt)
    second_start = round((64 + 24 - 2 * 4) / dt)
    np.testing.assert_allclose(
        rebuilt.values[_CR][second_start : second_start + lobe_count],
        -rebuilt.values[_CR][:lobe_count],
        rtol=1e-7,
        atol=1e-12,
    )
    for label in (_CONTROL, _CR, _TARGET):
        np.testing.assert_allclose(
            rebuilt.values[label], result["pulse_schedule"].values[label]
        )

    repeated = next(
        call.schedule for call in experiment.measurement_service.calls if call.n == 3
    )
    block_samples = round(rebuilt.duration / get_sampling_period())
    for label in (_CONTROL, _CR, _TARGET):
        first, second, third = repeated.values[label].reshape(3, block_samples)
        np.testing.assert_allclose(
            second, first if label == _CONTROL else -first, atol=1e-12
        )
        np.testing.assert_allclose(third, first, atol=1e-12)


@pytest.mark.parametrize(
    ("start", "stop", "root"), [(0.43, 0.50, 0.522), (0.50, 0.57, 0.478)]
)
def test_boundary_adds_only_new_sweep_points(
    experiment: Any, start: float, stop: float, root: float
) -> None:
    """A boundary fit extends only the affected side and reuses prior data."""
    experiment.measurement_service.root = root
    initial = np.linspace(start, stop, 15)
    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        x180_overlap=4,
        amplitude_range=initial,
        store_params=False,
        plot=False,
    )
    assert result["root"] == pytest.approx(root, abs=1e-7)
    assert result["expansion_count"] == 1
    calls = experiment.measurement_service.calls
    assert len(calls) == 12
    extra = calls[6].amplitudes
    assert np.all(extra > stop) if root > stop else np.all(extra < start)
    np.testing.assert_allclose(
        result["amplitude_range"], np.sort(np.r_[initial, extra])
    )
    assert experiment.ctx.calib_note.get(_NOTE_KEY) == {}


def test_default_duration_comes_from_cr_rotation_rate(experiment: Any) -> None:
    """The default lobe length follows the Hamiltonian seed even if a ZX90 length is stored."""
    note = experiment.ctx.calib_note
    note.cr_params[_CR]["duration"] = 256.0
    rate = note.cr_params[_CR]["zx_rotation_rate"]
    experiment.measurement_service.root = 1 / (8 * rate * (80 - 8))

    result = calibrate_native_ecr(experiment, _CR, plot=False, store_params=False)

    assert result["native_ecr_calibration"]["zx45_duration"] == 80.0
    assert result["pulse_schedule"].duration == pytest.approx(184.0, abs=1e-9)


def test_default_sweep_stays_within_the_target_iq_limit(experiment: Any) -> None:
    """A strong target drive limits the sweep without discarding the usable points."""
    cr = experiment.ctx.calib_note.cr_params[_CR]
    cr["cancel_amplitude"] = 0.78
    cr["cancel_phase"] = 0.0
    experiment.measurement_service.root = 0.46

    result = calibrate_native_ecr(
        experiment, _CR, zx45_duration=64, store_params=False, plot=False
    )

    assert result["root"] == pytest.approx(0.46, abs=1e-7)
    target_drive = (
        cr["cancel_amplitude"] + 9 * cr["cr_amplitude"] * cr["zx_rotation_rate"]
    )
    amplitude_limit = cr["cr_amplitude"] / target_drive
    assert result["amplitude_range"][-1] == pytest.approx(amplitude_limit, abs=1e-12)


def test_upper_sweep_expansion_uses_available_headroom_between_grid_points(
    experiment: Any,
) -> None:
    """Measure the output limit itself when the next regular grid point exceeds it."""
    experiment.measurement_service.root = 0.513
    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        amplitude_range=np.linspace(0.4, 0.51, 12),
        max_amplitude=0.518,
        store_params=False,
        plot=False,
    )

    assert result["root"] == pytest.approx(0.513)
    assert result["amplitude_range"][-1] == pytest.approx(0.518)
    assert result["expansion_count"] == 1


@pytest.mark.parametrize(
    ("side", "amplitudes", "end"),
    [
        ("upper", [0.40, 0.45, 0.49999, 0.50], 0.55),
        ("lower", [0.40, 0.40001, 0.45, 0.50], 0.35),
    ],
)
def test_sweep_expansion_bounds_the_size_of_an_uneven_grid(
    side: Literal["upper", "lower"], amplitudes: list[float], end: float
) -> None:
    """Keep a tiny boundary step from scheduling thousands of extra measurements."""
    extra = _extra_points(np.asarray(amplitudes), side, limit=0.55)

    assert 1 <= len(extra) <= 17
    assert extra[-1 if side == "upper" else 0] == pytest.approx(end)


@pytest.mark.parametrize("plot", [True, False])
def test_calibration_reports_parameters_and_coherence_when_plotting(
    experiment: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    plot: bool,
) -> None:
    """Display the native gate report and waveform only when plotting is enabled."""
    coherence = {
        "t1": {_CONTROL: 115700, _TARGET: 114400},
        "t2_echo": {_CONTROL: 71300, _TARGET: 62300},
    }
    experiment.ctx.system_manager = SimpleNamespace(
        config_loader=SimpleNamespace(load_param_data=coherence.__getitem__)
    )
    shown = []
    monkeypatch.setattr(Figure, "show", lambda _: None)
    monkeypatch.setattr(
        PulseSchedule, "plot", lambda schedule, **_: shown.append(schedule)
    )

    result = calibrate_native_ecr(
        experiment, _CR, zx45_duration=64, x180_overlap=4, plot=plot
    )

    report = capsys.readouterr().out
    if plot:
        assert "Calibrated CR parameters:" in report
        assert "Native ECR coherence limit:" in report
        assert "144 ns" in report
        assert "115.7 μs" in report
        assert "Repeated-gate joint fit:" not in report
        assert shown == [result["pulse_schedule"]]
    else:
        assert report == ""
        assert shown == []
    annotations = result.get_figure().to_plotly_json()["layout"]["annotations"]
    assert any(item["showarrow"] and "0.500000" in item["text"] for item in annotations)


def test_stark_phase_is_displayed_once_before_the_amplitude_sweep(
    experiment: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Display the Ramsey phase, amplitude fit, and final waveform in order."""
    sweeps = experiment.measurement_service
    shown: list[tuple[object, int]] = []
    monkeypatch.setattr(
        Figure, "show", lambda figure: shown.append((figure, len(sweeps.calls)))
    )
    monkeypatch.setattr(
        PulseSchedule,
        "plot",
        lambda schedule, **_: shown.append((schedule, len(sweeps.calls))),
    )

    result = calibrate_native_ecr(
        experiment, _CR, zx45_duration=64, stark_compensation=True
    )

    assert shown == [
        (result.get_figure("stark_phase"), 0),
        (result.figure, 6),
        (result["pulse_schedule"], 6),
    ]


@pytest.mark.parametrize("plot", [True, False])
def test_calibration_reports_progress_for_ramsey_and_each_sweep(
    experiment: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    plot: bool,
) -> None:
    """Show the active sweep and completion count only when plotting is enabled."""
    experiment.measurement_service.root = 0.525
    monkeypatch.setattr(Figure, "show", lambda _: None)
    monkeypatch.setattr(PulseSchedule, "plot", lambda _, **__: None)

    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        stark_compensation=True,
        amplitude_range=np.linspace(0.42, 0.50, 17),
        plot=plot,
    )

    assert result["success"] is True
    assert result["expansion_count"] == 1
    output = capsys.readouterr().out
    if plot:
        assert "Stark Ramsey (Q0-Q1): measuring 52 sequences" in output
        assert "Stark Ramsey (Q0-Q1): measurement complete" in output
        assert (
            "CR amplitude calibration (Q0-Q1), initial sweep: 0/6 sweeps complete"
            in output
        )
        assert "measuring N=1, target=g" in output
        assert (
            "CR amplitude calibration (Q0-Q1), extension 1: 6/6 sweeps complete"
            in output
        )
    else:
        assert output == ""


def test_plot_renderer_failure_keeps_a_successful_result(
    experiment: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A renderer failure preserves the returned and registered calibration."""

    def unavailable(figure: Figure) -> None:
        raise ValueError("Renderer unavailable")

    monkeypatch.setattr(Figure, "show", unavailable)
    result = calibrate_native_ecr(experiment, _CR, zx45_duration=64)

    assert result.figure is not None
    assert result["root"] == pytest.approx(0.5, abs=1e-8)
    assert experiment.calib_note.get_property(_NOTE_KEY, _CR) is not None
    assert not experiment.calib_note.file_path.exists()


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("plot", [False, True])
def test_unsuccessful_calibration_displays_measurements(
    experiment: Any, monkeypatch: pytest.MonkeyPatch, flat: bool, plot: bool
) -> None:
    """Unsuccessful fits show the measured traces and retain the saved calibration."""
    sweeps = experiment.measurement_service
    sweeps.root = 0.58
    sweeps.flat = flat
    note = experiment.ctx.calib_note
    note.put_property(_NOTE_KEY, _CR, {"cr_amplitude": 0.3})
    shown = []
    monkeypatch.setattr(Figure, "show", lambda figure: shown.append(figure))
    message = "flat" if flat else "sweep boundary"

    result = calibrate_native_ecr(
        experiment,
        _CR,
        zx45_duration=64,
        x180_overlap=4,
        plot=plot,
        amplitude_range=np.linspace(0.43, 0.50, 15),
        max_expansions=1,
    )

    assert result["success"] is False
    assert message in str(result["message"])
    assert "pulse_schedule" not in result
    assert shown == ([result.figure] if plot else [])
    traces = result.get_figure().to_plotly_json()["data"]
    assert sum(trace.get("mode") == "markers" for trace in traces) == 3
    assert len(sweeps.calls) == (6 if flat else 12)
    assert note.get_property(_NOTE_KEY, _CR)["cr_amplitude"] == 0.3


@pytest.mark.parametrize("overlap", [1.0, 14.0])
def test_overlap_is_validated_before_acquisition(
    experiment: Any, overlap: float
) -> None:
    """Off-grid or oversized overlap fails before acquiring any sweep points."""
    with pytest.raises(ValueError, match="x180_overlap"):
        calibrate_native_ecr(experiment, _CR, zx45_duration=64, x180_overlap=overlap)
    assert experiment.measurement_service.calls == []
