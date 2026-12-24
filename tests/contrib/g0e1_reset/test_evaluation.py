"""Tests for evaluating g0e1 reset on QuEL-3 with synthetic GEF shots."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import plotly.graph_objects as go
import pytest
from qxpulse import Rect, Waveform

import qubex.contrib.experiment.gef_population_estimation as gef
from qubex import contrib
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.g0e1_reset import evaluate_g0e1_reset
from qubex.experiment.experiment_exceptions import CalibrationMissingError


@pytest.fixture
def evaluation_session(quel3_session, monkeypatch):
    """Provide calibrated analyzers and record the scoped shot reset policy."""
    exp, _ = quel3_session
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", exp.measurement.sampling_period)
    exp.experiment_system.measurement_defaults = None
    exp.ctx.experiment_system = exp.experiment_system
    exp.ctx.resolve_qubit_label = lambda label: label
    exp.ctx.resolve_ge_label = lambda label: label
    exp.ctx.resolve_ef_label = lambda label: f"{label}-ef"
    exp.ctx.resolve_read_label = lambda label: f"R{label}"
    exp.pulse = SimpleNamespace(x180=lambda _: Rect(duration=10, amplitude=0.3))
    exp.policy = "required"

    @contextmanager
    def use_reset(policy):
        previous, exp.policy = exp.policy, policy
        try:
            yield
        finally:
            exp.policy = previous

    exp.use_reset = use_reset
    return exp


@pytest.mark.parametrize("plot", [False, True])
def test_evaluation_measures_two_preparations_and_f_population(
    evaluation_session, save_reset_settings, monkeypatch, capsys, plot
):
    """Measure g/e preparations with GEF analyzers and a duration-matched idle control."""
    exp = evaluation_session
    batches = []
    shown = []
    rng = np.random.default_rng(31)
    iq = {
        state: center + 0.1 * (rng.normal(size=32) + 1j * rng.normal(size=32))
        for state, center in zip("gef", (-2, 1j, 2), strict=True)
    }

    def measure(experiment, schedules, *, n_shots, **_):
        assert experiment.policy == "off"
        batches.append((schedules, n_shots))
        states = ("ggefef", "gfeegf" * 3, "gfegfefegegf")[len(batches) - 1]
        return [
            {"Q00": np.resize(iq[state], n_shots)}
            for _, state in zip(schedules, states, strict=True)
        ]

    monkeypatch.setattr(gef, "measure_single_shot_batch", measure)
    monkeypatch.setattr(go.Figure, "show", lambda figure: shown.append(figure))
    result = evaluate_g0e1_reset(
        exp,
        "Q00",
        path=save_reset_settings("Q00"),
        sweep_duration=True,
        n_shots=128,
        sweep_n_shots=32,
        gef_calibration_n_shots=32,
        final_n_bootstrap=4,
        measure_off_reference=True,
        enable_tqdm=False,
        plot=plot,
    )

    assert capsys.readouterr().out == ""

    assert exp.policy == "required"
    exp.register_custom_target.assert_called_once()
    assert [(len(schedules), shots) for schedules, shots in batches] == [
        (6, 32),
        (18, 32),
        (12, 128),
    ]
    sweep, _ = batches[1]
    assert all("Q00-g0e1" not in schedule.labels for schedule in sweep[:6])
    endpoint, _ = batches[2]
    for on, off, offset in (
        (endpoint[0], endpoint[3], 0),
        (endpoint[6], endpoint[9], 25),
    ):
        assert on.duration == pytest.approx(off.duration)
        assert on.get_frequency("Q00-g0e1") == 5.6
        assert on.get_frequency("Q00") is None
        assert on.get_pulse_ranges(["Q00-g0e1"])["Q00-g0e1"] == [
            range(offset, offset + 50)
        ]
        assert off.get_pulse_ranges(["Q00-g0e1"])["Q00-g0e1"] == []
        assert on.get_pulse_ranges(["Q00"])["Q00"][-1] == range(
            offset + 65, offset + 90
        )
        assert off.get_pulse_ranges(["Q00"])["Q00"] == ([range(25)] if offset else [])

    data = result.data
    assert data["prepared_state_order"] == ("g", "e")
    assert data["state_order"] == ("g", "e", "f")
    np.testing.assert_allclose(data["drive_durations_ns"], [0, 8, 16, 20])
    assert data["populations"].shape == (4, 2, 3)
    np.testing.assert_allclose(
        data["final_populations"], [[1, 0, 0], [0, 0, 1]], atol=1e-6
    )
    np.testing.assert_allclose(data["final_excitation"], [0, 1], atol=1e-6)
    np.testing.assert_allclose(
        data["off_reference"]["populations"], [[1, 0, 0], [0, 1, 0]], atol=1e-6
    )
    assert (
        set(data["final_bootstrap"])
        == set(data["off_reference"]["bootstrap"])
        == {"g", "e"}
    )
    figure = result.get_figure()
    assert "g0e1 amp 1 · Drive sweep 0–20 ns" in figure.layout.title.text
    traces = figure.to_dict()["data"]
    assert all(trace["mode"] == "markers" for trace in traces)
    assert len(traces) == 6
    assert [figure.layout.xaxis.type, figure.layout.xaxis2.type] == ["linear", "linear"]
    assert figure.layout.width == 600
    assert tuple(traces[0]["x"]) == (0, 8, 16, 20)
    matrix = result.get_figure("final_populations")
    assert "g0e1 amp 1 · Drive 20 ns" in matrix.layout.title.text
    [heatmap] = matrix.to_dict()["data"]
    assert heatmap["type"] == "heatmap"
    assert (heatmap["zmin"], heatmap["zmax"]) == (0, 0.05)
    assert tuple(heatmap["x"]) == ("g", "e")
    assert tuple(heatmap["y"]) == ("g", "e", "f")
    np.testing.assert_allclose(heatmap["z"], np.asarray(data["final_populations"]).T)
    assert shown == ([figure, matrix] if plot else [])


@pytest.mark.parametrize("label", ["Q00", "Q00-ef", "RQ00", "Q00-g0e1"])
def test_evaluation_rejects_temporary_carriers_before_alias_deployment(
    evaluation_session, save_reset_settings, label
):
    """Temporary frequencies cannot alter the reset or GEF diagnostics."""
    exp = evaluation_session
    exp.ctx.frequency_overrides[label] = 5.1
    with pytest.raises(ValueError, match=rf"temporary.*{label}"):
        evaluate_g0e1_reset(exp, "Q00", path=save_reset_settings("Q00"), plot=False)
    exp.register_custom_target.assert_not_called()


def test_duration_override_cannot_mask_an_invalid_saved_drive(
    evaluation_session, save_reset_settings
):
    """Reject a saved drive shorter than its two ramps before deploying the alias."""
    exp = evaluation_session
    path = save_reset_settings("Q00", drive_duration_ns=4, ramp_duration_ns=4)
    with pytest.raises(ValueError, match="drive_duration_ns"):
        evaluate_g0e1_reset(exp, "Q00", path=path, drive_duration=20, plot=False)
    exp.register_custom_target.assert_not_called()


def test_evaluation_checks_ef_calibration_before_alias_deployment(
    evaluation_session, save_reset_settings, monkeypatch
):
    """Missing EF analyzer calibration fails before a QuEL-3 alias is deployed."""
    exp = evaluation_session
    x180 = exp.pulse.x180

    def missing_ef(label):
        if label == "Q00-ef":
            raise CalibrationMissingError(target=label)
        return x180(label)

    monkeypatch.setattr(exp.pulse, "x180", missing_ef)
    with pytest.raises(CalibrationMissingError):
        evaluate_g0e1_reset(exp, "Q00", path=save_reset_settings("Q00"), plot=False)
    exp.register_custom_target.assert_not_called()


def test_evaluation_is_exported_from_contrib():
    """Expose g0e1 evaluation through both contrib entry points."""
    assert contrib.evaluate_g0e1_reset is evaluate_g0e1_reset
    assert experiment_contrib.evaluate_g0e1_reset is evaluate_g0e1_reset
