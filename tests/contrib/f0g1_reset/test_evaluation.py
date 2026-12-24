"""Tests for evaluating saved f0g1 reset settings."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import plotly.graph_objects as go
import pytest
import yaml
from qxpulse import Arbitrary, Waveform

import qubex.contrib.experiment._reset.evaluation as reset_evaluation
import qubex.contrib.experiment._reset.f0g1.evaluation as evaluation
import qubex.contrib.experiment.gef_population_estimation as gef
from qubex import contrib
from qubex.backend.quel3 import Quel3BackendController
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.f0g1_reset import evaluate_f0g1_reset
from qubex.experiment.models.result import Result


@pytest.fixture
def saved_reset(tmp_path):
    """Write a reset whose saved endpoint is between two powers of two."""
    path = tmp_path / "f0g1_reset.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "system_id": "144Qv3-quel3",
                "data": {
                    "Q064": {
                        "f0g1_amplitude": 0.95,
                        "f0g1_frequency_ghz": 1.645472,
                        "ef_reset_amplitude": 0.0055,
                        "ef_reset_frequency_ghz": 3.836944,
                        "drive_duration_ns": 130,
                        "ramp_duration_ns": 16,
                        "wait_duration_ns": 16,
                        "calibrated_at": "2026-12-08T05:00:00Z",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def session(monkeypatch):
    """Capture the submitted waveforms and counts at the GEF acquisition boundary."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 0.4)
    acquisitions = []
    preparations = []
    calibration = {
        "Q064": gef.GefPopulationCalibration(
            target="Q064",
            state_features=np.zeros((3, 5)),
            summaries={},
            raw_iq={f"c{index}": np.ones(2, dtype=complex) for index in range(1, 7)},
            analyzer_duration=16.0,
        )
    }
    exp = SimpleNamespace(
        backend_controller=object.__new__(Quel3BackendController),
        config_loader=SimpleNamespace(system_id="144Qv3-quel3"),
        is_connected=lambda: True,
        targets={"Q064": object()},
        qubit_labels=["Q064"],
        ctx=SimpleNamespace(
            measurement=SimpleNamespace(sampling_period=0.4),
            experiment_system=SimpleNamespace(measurement_defaults=None),
            frequency_overrides={},
            resolve_qubit_label=lambda target: target,
            resolve_ge_label=lambda target: target,
            resolve_ef_label=lambda target: f"{target}-ef",
            resolve_read_label=lambda target: f"{target}-read",
        ),
        pulse=SimpleNamespace(x180=lambda _: Arbitrary(np.full(20, 0.2))),
        policy="required",
    )

    @contextmanager
    def use_reset(policy):
        previous, exp.policy = exp.policy, policy
        try:
            yield
        finally:
            exp.policy = previous

    def measure(experiment, *, targets, sequences, **options):
        assert experiment is exp
        assert targets == ["Q064"]
        assert exp.policy == "off"
        acquisitions.append((sequences, options))
        standard_error = np.array([0.03, 0.04, 0.02])
        covariance = np.array(
            [
                [0.0009, -0.00105, 0.00015],
                [-0.00105, 0.0016, -0.00055],
                [0.00015, -0.00055, 0.0004],
            ]
        )
        return Result(
            data={
                "calibration": calibration,
                "fits": {
                    name: {
                        "Q064": SimpleNamespace(
                            population=np.array([0.8, 0.1, 0.1]),
                            population_standard_error=standard_error,
                            population_covariance=covariance,
                        )
                    }
                    for name in sequences
                },
                "bootstrap": {name: {"Q064": name} for name in sequences},
            }
        )

    exp.use_reset = use_reset
    monkeypatch.setattr(
        evaluation, "_prepare_reset_targets", lambda *args: preparations.append(args)
    )
    monkeypatch.setattr(reset_evaluation, "measure_gef_populations", measure)
    return SimpleNamespace(
        exp=exp,
        acquisitions=acquisitions,
        calibration=calibration,
        preparations=preparations,
    )


@pytest.mark.parametrize(
    "label", ["Q064", "Q064-ef", "Q064-read", "Q064-f0g1", "Q064-ef-reset"]
)
def test_evaluation_rejects_temporary_carrier_overrides(session, saved_reset, label):
    """Temporary carriers stop evaluation before alias setup or acquisition."""
    session.exp.ctx.frequency_overrides = {label: 4.2}
    with pytest.raises(ValueError, match=rf"temporary.*{label}"):
        evaluate_f0g1_reset(session.exp, "Q064", path=saved_reset, plot=False)
    assert not session.preparations
    assert not session.acquisitions


def test_evaluation_uses_one_calibration_and_distinct_shot_defaults(
    session, saved_reset
):
    """Acquire the zero point and doubled durations before the higher-precision endpoint."""
    result = evaluate_f0g1_reset(
        session.exp, "Q064", path=saved_reset, sweep_duration=True, plot=False
    )

    np.testing.assert_array_equal(
        result.data["drive_durations_ns"], [0, 32, 64, 128, 130]
    )
    assert len(session.preparations) == 1
    assert session.exp.policy == "required"
    (sweep, sweep_options), (final, final_options) = session.acquisitions
    assert len(sweep) == 12
    assert len(final) == 3
    assert sweep_options["calibration"] is None
    assert sweep_options["calibration_n_shots"] == 8192
    assert sweep_options["n_shots"] == 4096
    assert final_options["calibration"] is session.calibration
    assert final_options["n_shots"] == 16384
    assert result.data["measurement_options"]["n_shots"] == 16384
    assert result.data["measurement_options"]["sweep_n_shots"] == 4096
    assert result.data["measurement_options"]["gef_calibration_n_shots"] == 8192
    assert sweep_options["n_bootstrap"] == final_options["n_bootstrap"] == 0
    assert result.data.get("off_reference") is None

    for state, prep_length in zip("gef", (0, 8, 16), strict=True):
        baseline = sweep[f"{state}/0"]
        assert baseline.duration == pytest.approx(prep_length)
        assert baseline.labels == ["Q064", "Q064-ef"]
        schedule = final[f"{state}/4"]
        assert schedule.duration == pytest.approx(prep_length + 130 + 16)
        for alias, frequency in (("Q064-f0g1", 1.645472), ("Q064-ef-reset", 3.836944)):
            start = round(prep_length / 0.4)
            assert schedule.get_pulse_ranges([alias])[alias] == [
                range(start, start + 325)
            ]
            assert schedule.get_frequency(alias) == frequency
        assert schedule.get_frequency("Q064-ef") is None
    np.testing.assert_allclose(
        result.data["final_populations"], np.tile([0.8, 0.1, 0.1], (3, 1))
    )
    np.testing.assert_allclose(
        result.data["final_population_standard_error"],
        np.tile([0.03, 0.04, 0.02], (3, 1)),
    )
    np.testing.assert_allclose(
        result.data["final_excitation_standard_error"], [0.03] * 3
    )
    figure = result.get_figure()
    assert (
        "f0g1 amp 0.95 · ef-reset amp 0.0055 · Drive sweep 0–130 ns"
        in figure.layout.title.text
    )
    traces = figure.to_dict()["data"]
    assert all(trace["mode"] == "markers" for trace in traces)
    assert len(traces) == 9
    assert [
        axis.type
        for axis in (figure.layout.xaxis, figure.layout.xaxis2, figure.layout.xaxis3)
    ] == ["linear"] * 3
    assert figure.layout.width == 600
    assert tuple(traces[0]["x"]) == (0, 32, 64, 128, 130)
    assert traces[0]["y"][0] == pytest.approx(result.data["populations"][0, 0, 0])
    assert traces[0]["error_y"]["array"][-1] == pytest.approx(0.03)
    matrix = result.get_figure("final_populations")
    assert (
        "f0g1 amp 0.95 · ef-reset amp 0.0055 · Drive 130 ns" in matrix.layout.title.text
    )
    [heatmap] = matrix.to_dict()["data"]
    assert (heatmap["zmin"], heatmap["zmax"]) == (0, 0.05)
    assert tuple(heatmap["x"]) == tuple(heatmap["y"]) == ("g", "e", "f")
    np.testing.assert_allclose(
        heatmap["z"], np.asarray(result.data["final_populations"]).T
    )
    assert list(heatmap["text"][0]) == ["80.00%<br>± 3.00%"] * 3


def test_evaluation_can_measure_a_matched_off_reference(session, saved_reset):
    """Optional idle controls share the final endpoint and its GEF acquisition settings."""
    result = evaluate_f0g1_reset(
        session.exp,
        "Q064",
        path=saved_reset,
        drive_duration=64,
        n_shots=96,
        measure_off_reference=True,
        final_n_bootstrap=10,
        gef_calibration=session.calibration,
        plot=False,
    )

    np.testing.assert_array_equal(result.data["drive_durations_ns"], [64])
    [(final, final_options)] = session.acquisitions
    assert final_options["calibration"]["Q064"] is session.calibration["Q064"]
    assert final_options["n_shots"] == 96
    assert result.data["measurement_options"]["n_shots"] == 96
    assert result.data["measurement_options"]["sweep_n_shots"] is None
    assert final_options["n_bootstrap"] == 10
    for state in "gef":
        off = final[f"{state}/off"]
        assert off.duration == final[f"{state}/0"].duration
        assert not any(off.get_pulse_ranges(["Q064-f0g1", "Q064-ef-reset"]).values())
    reference = result.data["off_reference"]
    assert isinstance(reference, dict)
    assert reference["bootstrap"] == {state: f"{state}/off" for state in "gef"}
    assert result.data["final_bootstrap"] == {state: f"{state}/0" for state in "gef"}


def test_evaluation_runs_the_gef_fit_with_reset_carriers(
    monkeypatch, session, saved_reset
):
    """Real GEF analyzers preserve the reset carriers and fit synthetic IQ shots."""
    batches = []
    shown = []
    rng = np.random.default_rng(81)
    iq = {
        state: center + 0.1 * (rng.normal(size=20) + 1j * rng.normal(size=20))
        for state, center in zip("gef", (-2, 1j, 2), strict=True)
    }

    def measure(experiment, schedules, *, n_shots, **_):
        assert experiment.policy == "off"
        batches.append((len(schedules), n_shots))
        # Calibration states, followed by the S1/S4/S5 permutations for each prep.
        states = ("ggefef", "gfe" * 3)[len(batches) - 1]
        assert len(schedules) == len(states)
        for schedule in schedules:
            if len(batches) == 2:
                assert schedule.get_frequency("Q064-f0g1") == 1.645472
                assert schedule.get_frequency("Q064-ef-reset") == 3.836944
            else:
                assert "Q064-f0g1" not in schedule.labels
        return [{"Q064": np.resize(iq[state], n_shots)} for state in states]

    monkeypatch.setattr(
        reset_evaluation, "measure_gef_populations", gef.measure_gef_populations
    )
    monkeypatch.setattr(gef, "measure_single_shot_batch", measure)
    monkeypatch.setattr(go.Figure, "show", lambda figure: shown.append(figure))
    result = evaluate_f0g1_reset(
        session.exp,
        "Q064",
        path=saved_reset,
        n_shots=80,
        gef_calibration_n_shots=20,
        enable_tqdm=False,
    )

    assert batches == [(6, 20), (9, 80)]
    np.testing.assert_array_equal(result.data["drive_durations_ns"], [130])
    assert result.data["populations"].shape == (1, 3, 3)
    assert result.get_figure() is result.get_figure("final_populations")
    assert result.get_figure().to_dict()["data"][0]["type"] == "heatmap"
    assert shown == [result.get_figure()]
    np.testing.assert_allclose(
        result.data["final_populations"], np.tile([1.0, 0.0, 0.0], (3, 1)), atol=1e-6
    )


@pytest.mark.parametrize("maximum", [0, 16, 64.1])
def test_invalid_duration_is_rejected_before_deployment(session, saved_reset, maximum):
    """Invalid maximum durations cause no deployment or measurement."""
    with pytest.raises(ValueError, match="drive_duration"):
        evaluate_f0g1_reset(
            session.exp,
            "Q064",
            path=saved_reset,
            drive_duration=maximum,
            plot=False,
        )

    assert not session.preparations
    assert not session.acquisitions


def test_missing_calibration_iq_is_rejected_before_deployment(session, saved_reset):
    """Bootstrap requires reusable calibration IQ before the first acquisition."""
    calibration = replace(session.calibration["Q064"], raw_iq={})
    with pytest.raises(ValueError, match="missing `c1` raw IQ"):
        evaluate_f0g1_reset(
            session.exp,
            "Q064",
            path=saved_reset,
            gef_calibration={"Q064": calibration},
            final_n_bootstrap=10,
            plot=False,
        )

    assert not session.preparations
    assert not session.acquisitions


def test_population_figure_displays_full_endpoint_error_bars():
    """All panels keep a common y range that includes the final error bars."""
    populations = np.tile([0.98, 0.02, 0.0], (2, 3, 1))
    standard_error = np.full((3, 3), 0.15)
    figure = reset_evaluation._population_figure(  # noqa: SLF001
        "Q064",
        np.array([0.0, 32.0]),
        populations,
        standard_error,
        reset_name="f0g1",
        prepared_states=("g", "e", "f"),
        amplitude_details="f0g1 amp 0.95 · ef-reset amp 0.0055",
    )

    ranges = [
        axis.range
        for axis in (figure.layout.yaxis, figure.layout.yaxis2, figure.layout.yaxis3)
    ]
    assert ranges[0] == ranges[1] == ranges[2]
    lower, upper = ranges[0]
    assert lower < -0.15
    assert upper > 1.13


def test_evaluate_is_exported_from_contrib():
    """Expose the evaluation workflow through both contrib entry points."""
    assert contrib.evaluate_f0g1_reset is evaluate_f0g1_reset
    assert experiment_contrib.evaluate_f0g1_reset is evaluate_f0g1_reset
