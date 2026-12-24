"""Tests for evaluating the f0g1 and native ECR pair reset."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import plotly.graph_objects as go
import pytest
from qxpulse import Arbitrary, Blank, PulseSchedule, Waveform

import qubex.contrib.experiment._reset.f0g1.pair as pair
from qubex import contrib
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.f0g1_reset import evaluate_f0g1_pair_reset
from qubex.contrib.experiment.gef_population_estimation import GefPopulationCalibration
from qubex.experiment.models.result import Result


@pytest.fixture
def session(monkeypatch):
    """Record one acquisition and return distinct fitted populations for each cell."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 0.4)
    lengths = {"Q064": 3, "Q064-ef": 5, "Q065": 2, "Q065-ef": 4}
    exp = SimpleNamespace(
        ctx=SimpleNamespace(
            resolve_ge_label=lambda target: target,
            resolve_ef_label=lambda target: f"{target}-ef",
            resolve_read_label=lambda target: f"R{target}",
            experiment_system=SimpleNamespace(measurement_defaults=None),
            frequency_overrides={},
        ),
        pulse=SimpleNamespace(
            x180=lambda label: Arbitrary([0.3] * lengths[label]),
        ),
        reset_policy="required",
    )

    @contextmanager
    def use_reset(policy):
        previous, exp.reset_policy = exp.reset_policy, policy
        try:
            yield
        finally:
            exp.reset_policy = previous

    exp.use_reset = use_reset
    calibration = {
        qubit: GefPopulationCalibration(
            target=qubit,
            state_features=np.zeros((3, 5)),
            summaries={},
            raw_iq={},
            analyzer_duration=0.0,
        )
        for qubit in ("Q064", "Q065")
    }
    with PulseSchedule() as reset:
        reset.add("Q064-f0g1", Arbitrary([0.4]))
        reset.add("Q064-f0g1", Blank(0.8))
        reset.set_frequency("Q064-f0g1", 1.6)
    prepare = Mock(return_value=reset)
    monkeypatch.setattr(pair, "prepare_f0g1_pair_reset", prepare)

    def measure(experiment, *, targets, sequences, **options):
        assert experiment is exp
        assert exp.reset_policy == "off"
        covariance = np.array([[9, -2, -7], [-2, 4, -2], [-7, -2, 9]]) * 1e-4
        fits = {}
        for name in sequences:
            control, target = name.split("/")
            residual = (1 + "gef".index(control) + 3 * "ge".index(target)) / 100
            fits[name] = {}
            for offset, qubit in zip((0, 0.1), targets, strict=True):
                excited = residual + offset
                fits[name][qubit] = SimpleNamespace(
                    population=np.array([1 - excited, excited * 0.75, excited * 0.25]),
                    population_covariance=covariance,
                    population_standard_error=np.sqrt(np.diag(covariance)),
                )
        return Result(
            data={
                "fits": fits,
                "calibration": calibration,
                "measurement_options": options,
            }
        )

    acquire = Mock(side_effect=measure)
    show = Mock()
    monkeypatch.setattr(pair, "measure_gef_populations", acquire)
    monkeypatch.setattr(go.Figure, "show", show)
    return SimpleNamespace(
        exp=exp, calibration=calibration, prepare=prepare, acquire=acquire, show=show
    )


def test_pair_evaluation_batches_end_aligned_preparations(session, tmp_path):
    """All six preparations finish together before a single reset in each shot."""
    path = tmp_path / "f0g1_reset.yaml"
    result = evaluate_f0g1_pair_reset(
        session.exp, "Q064", "Q065", path=path, plot=False
    )

    session.prepare.assert_called_once_with(session.exp, "Q064", "Q065", path=path)
    session.acquire.assert_called_once()
    options = session.acquire.call_args.kwargs
    assert options["targets"] == ["Q064", "Q065"]
    assert options["n_shots"] == 16384
    assert options["calibration_n_shots"] == 8192
    assert result.data["measurement_options"]["gef_calibration_n_shots"] == 8192
    assert options["n_bootstrap"] == 0
    assert options["calibration"] is None
    assert session.exp.reset_policy == "required"
    assert len(result.get_figure().to_dict()["data"]) == 2
    session.show.assert_not_called()

    sequences = options["sequences"]
    assert list(sequences) == ["g/g", "e/g", "f/g", "g/e", "e/e", "f/e"]
    expected_control = {
        "g": ([], []),
        "e": ([range(5, 8)], []),
        "f": ([range(0, 3)], [range(3, 8)]),
    }
    for name, schedule in sequences.items():
        control, target = name.split("/")
        ranges = schedule.get_pulse_ranges()
        assert schedule.is_valid()
        assert schedule.length == 11
        assert (ranges["Q064"], ranges["Q064-ef"]) == expected_control[control]
        assert ranges["Q065"] == ([range(6, 8)] if target == "e" else [])
        assert not ranges["Q065-ef"]
        assert ranges["Q064-f0g1"] == [range(8, 9)]
        assert schedule.get_frequency("Q064-f0g1") == pytest.approx(1.6, abs=1e-12)


def test_pair_evaluation_plots_separate_populations_with_combined_color(session):
    """Each cell shows separate e and f estimates and errors with color based on the sum."""
    session.exp.ctx.frequency_overrides = {"Q066": 4.2}
    result = evaluate_f0g1_pair_reset(
        session.exp,
        "Q064",
        "Q065",
        gef_calibration=session.calibration,
        n_shots=32,
        shot_interval=1000,
    )

    options = session.acquire.call_args.kwargs
    assert options["calibration"] == session.calibration
    assert result.data["measurement_options"]["gef_calibration_n_shots"] is None
    assert options["n_shots"] == 32
    assert options["shot_interval"] == 1000
    assert result.data["control_state_order"] == ("g", "e", "f")
    assert result.data["target_state_order"] == ("g", "e")
    expected_control = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]])
    figure = result.get_figure().to_dict()
    session.show.assert_called_once()
    for trace, qubit, expected in zip(
        figure["data"],
        ("Q064", "Q065"),
        (expected_control, expected_control + 0.1),
        strict=True,
    ):
        residual = result.data["residual_excitation"][qubit]
        errors = result.data["residual_excitation_standard_error"][qubit]
        np.testing.assert_allclose(residual, expected, atol=1e-12)
        np.testing.assert_allclose(errors, np.full((2, 3), 0.03), atol=1e-12)
        np.testing.assert_allclose(trace["z"], expected, atol=1e-12)
        assert tuple(trace["x"]) == ("g", "e", "f")
        assert tuple(trace["y"]) == ("g", "e")
        assert trace["coloraxis"] == "coloraxis"
        assert trace["text"] == [
            [
                f"e {value * 0.75:.2%} ± 2.00%<br>f {value * 0.25:.2%} ± 3.00%"
                for value in row
            ]
            for row in expected
        ]
    layout = figure["layout"]
    assert layout["yaxis"]["autorange"] == layout["yaxis2"]["autorange"] == "reversed"
    assert layout["coloraxis"]["cmin"] == 0.0
    assert layout["coloraxis"]["cmax"] == pytest.approx(0.1, abs=1e-12)


@pytest.mark.parametrize(
    "label",
    ["Q064", "Q065-ef", "RQ065", "Q064-Q065", "Q064-f0g1", "Q064-ef-reset"],
)
def test_pair_evaluation_rejects_temporary_calibrated_carrier_overrides(session, label):
    """Detuning a gate or diagnostic channel is detected before hardware preparation."""
    session.exp.ctx.frequency_overrides = {label: 4.2}

    with pytest.raises(ValueError, match=rf"temporary.*{label}"):
        evaluate_f0g1_pair_reset(session.exp, "Q064", "Q065", plot=False)

    session.prepare.assert_not_called()
    session.acquire.assert_not_called()


def test_pair_evaluation_rejects_identical_qubits_before_pulse_lookup(session):
    """An invalid pair fails before looking up any pulse calibration."""
    session.exp.pulse.x180 = Mock(side_effect=AssertionError("Unexpected pulse lookup"))
    with pytest.raises(ValueError, match="distinct"):
        evaluate_f0g1_pair_reset(session.exp, "Q064", "Q064")
    session.prepare.assert_not_called()
    session.acquire.assert_not_called()


def test_pair_evaluation_is_exported_from_contrib():
    """Both contrib entry points expose pair reset evaluation."""
    assert contrib.evaluate_f0g1_pair_reset is evaluate_f0g1_pair_reset
    assert experiment_contrib.evaluate_f0g1_pair_reset is evaluate_f0g1_pair_reset
