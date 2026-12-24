"""Prepare and evaluate a two-qubit reset with f0g1 and native ECR."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from qxpulse import CrossResonance, PulseSchedule, VirtualZ

from qubex.contrib.experiment._reset.waveforms import _append_reset, _grid_duration
from qubex.contrib.experiment._single_shot_batch import _resolve_shot_interval
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    _DEFAULT_N_SHOTS,
    GefPopulationCalibration,
    GefPopulationFit,
    _resolve_shot_count,
    _validate_calibration,
    measure_gef_populations,
)
from qubex.experiment.models.result import Result

from .pulses import (
    _preparations,
    _validate_diagnostic_carriers,
    prepare_f0g1_reset,
)

if TYPE_CHECKING:
    from qubex.experiment import Experiment

_CONTROL_STATES = ("g", "e", "f")
_TARGET_STATES = ("g", "e")
_DEFAULT_PAIR_EVALUATION_SHOTS = 4 * _DEFAULT_N_SHOTS


def _pair_cr_label(control_qubit: str, target_qubit: str) -> str:
    """Return the directional CR label for a distinct pair."""
    if control_qubit == target_qubit:
        raise ValueError("A pair reset requires distinct control and target qubits.")
    return f"{control_qubit}-{target_qubit}"


def _build_native_ecr(
    exp: Experiment,
    control_qubit: str,
    target_qubit: str,
    cr_label: str,
) -> PulseSchedule:
    """Build one echoed ZX90 block up to the last CR lobe."""
    cr_target = exp.targets.get(cr_label)
    if (
        cr_target is None
        or not cr_target.is_cr
        or exp.ctx.resolve_2q_qubits(cr_label) != (control_qubit, target_qubit)
    ):
        raise ValueError(f"No configured CR channel for {cr_label!r}.")

    calibration = exp.ctx.calib_note.get_cr_param(
        cr_label, valid_days=exp.ctx.calibration_valid_days
    )
    if calibration is None:
        raise ValueError(f"No valid ZX90 calibration for {cr_label!r}.")

    duration = _grid_duration(
        f"ZX90 CR duration for {cr_label!r}",
        calibration["duration"],
        exp.ctx.measurement.sampling_period,
    )
    amplitude = calibration["cr_amplitude"]
    ramptime = calibration["ramptime"]
    pulse_parameters = (
        ramptime,
        amplitude,
        calibration["cr_phase"],
        calibration["cr_beta"],
        calibration["cancel_amplitude"],
        calibration["cancel_phase"],
        calibration["cancel_beta"],
        calibration["rotary_amplitude"],
    )
    if not all(math.isfinite(value) for value in pulse_parameters):
        raise ValueError(
            f"ZX90 calibration for {cr_label!r} requires finite pulse parameters."
        )
    if duration <= 0 or ramptime < 0 or amplitude == 0:
        raise ValueError(
            f"ZX90 calibration for {cr_label!r} needs a positive CR duration "
            "with nonnegative ramp time and a nonzero CR amplitude."
        )

    # Match the compensation tone used by PulseService.zx90.
    cancel = (
        calibration["cancel_amplitude"] * np.exp(1j * calibration["cancel_phase"])
        + calibration["rotary_amplitude"]
    )
    lobe = CrossResonance(
        control_qubit=control_qubit,
        target_qubit=target_qubit,
        cr_amplitude=amplitude,
        cr_duration=duration,
        cr_ramptime=ramptime,
        cr_phase=calibration["cr_phase"],
        cr_beta=calibration["cr_beta"],
        cancel_amplitude=np.abs(cancel),
        cancel_phase=np.angle(cancel),
        cancel_beta=calibration["cancel_beta"],
        echo=False,
    )
    with PulseSchedule([control_qubit, cr_label, target_qubit]) as native_ecr:
        native_ecr.call(lobe)
        native_ecr.barrier()
        native_ecr.add(control_qubit, exp.pulse.x180(control_qubit))
        native_ecr.barrier()
        native_ecr.call(lobe.scaled(-1))
    return native_ecr


def prepare_f0g1_pair_reset(
    exp: Experiment,
    control_qubit: str,
    target_qubit: str,
    *,
    path: Path | str | None = None,
) -> PulseSchedule:
    """
    Prepare a pair reset using f0g1 on the control and two native ECR blocks.

    Parameters
    ----------
    exp : Experiment
        Connected and configured QuEL-3 experiment.
    control_qubit : str
        Control qubit with a saved f0g1 reset and a valid directional ZX90.
    target_qubit : str
        Target qubit of that ZX90 calibration.
    path : Path | str | None, optional
        Saved f0g1 settings. Defaults to `.calibration/<system_id>/f0g1_reset.yaml`.

    Returns
    -------
    PulseSchedule
        Complete reset block for registration with
        `exp.register_reset_schedule((control_qubit, target_qubit), schedule)`.

    Notes
    -----
    The state transfer operates in the target qubit's g/e subspace.
    """
    cr_label = _pair_cr_label(control_qubit, target_qubit)
    native_ecr = _build_native_ecr(exp, control_qubit, target_qubit, cr_label)
    y90 = exp.pulse.y90(control_qubit)
    x90 = exp.pulse.x90(control_qubit)
    reset = prepare_f0g1_reset(exp, control_qubit, path=path)

    target_frame_channels = (target_qubit, cr_label)
    with PulseSchedule([control_qubit, target_qubit, cr_label, *reset.labels]) as pair:
        pair.call(reset)
        pair.barrier()
        pair.add(control_qubit, y90)
        pair.barrier()
        pair.call(native_ecr)
        pair.barrier()
        pair.add(control_qubit, x90)
        # The CR drive and the compensation tone both act in the target frame.
        for label in target_frame_channels:
            pair.add(label, VirtualZ(-np.pi / 2))
        pair.barrier()
        pair.call(native_ecr)
        pair.barrier()
        for label in target_frame_channels:
            pair.add(label, VirtualZ(np.pi / 2))
        pair.call(reset)
        pair.set_frequencies(reset.get_frequencies())
    return pair


def _pair_preparations(
    exp: Experiment, control_qubit: str, target_qubit: str
) -> dict[str, PulseSchedule]:
    """Prepare all inputs on a common timeline ending at the reset start."""
    control_inputs = _preparations(exp, control_qubit)
    target_inputs = _preparations(exp, target_qubit)
    duration = max(control_inputs["f"].duration, target_inputs["e"].duration)
    control_preparations = {
        state: control_inputs[state].padded(duration, pad_side="left")
        for state in _CONTROL_STATES
    }
    target_preparations = {
        state: target_inputs[state].padded(duration, pad_side="left")
        for state in _TARGET_STATES
    }

    preparations = {}
    for target_state, target_preparation in target_preparations.items():
        for control_state, control_preparation in control_preparations.items():
            with PulseSchedule() as preparation:
                preparation.call(control_preparation)
                preparation.call(target_preparation)
            preparations[f"{control_state}/{target_state}"] = preparation
    return preparations


def _population_text(fit: GefPopulationFit) -> str:
    """Format the excited-state populations with their individual standard errors."""
    _, e, f = fit.population
    _, e_error, f_error = fit.population_standard_error
    return f"e {e:.2%} ± {e_error:.2%}<br>f {f:.2%} ± {f_error:.2%}"


def _residual_excitation_figure(
    control_qubit: str,
    target_qubit: str,
    residual_excitation: Mapping[str, NDArray[np.float64]],
    grids: Mapping[str, list[list[GefPopulationFit]]],
) -> go.Figure:
    """Show both marginal excitation matrices with a common color scale."""
    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=(f"Control {control_qubit}", f"Target {target_qubit}"),
    )
    for column, qubit in enumerate((control_qubit, target_qubit), start=1):
        figure.add_trace(
            go.Heatmap(
                z=residual_excitation[qubit],
                x=_CONTROL_STATES,
                y=_TARGET_STATES,
                text=[[_population_text(fit) for fit in row] for row in grids[qubit]],
                textfont_size=11,
                texttemplate="%{text}",
                coloraxis="coloraxis",
                hovertemplate=(
                    "Initial control %{x}<br>Initial target %{y}<br>"
                    "%{text}<extra></extra>"
                ),
            ),
            row=1,
            col=column,
        )
    figure.update_xaxes(title_text="Initial control state")
    figure.update_yaxes(autorange="reversed")
    figure.update_yaxes(title_text="Initial target state", row=1, col=1)
    figure.update_layout(
        title="Pair reset residual excitation",
        width=880,
        height=270,
        margin=dict(l=50, r=10, t=70, b=45),
        template="plotly_white",
        coloraxis={
            "colorscale": "Blues",
            "cmin": 0.0,
            "cmax": 0.1,
            "colorbar": {
                "title": "P(e) + P(f)",
                "thickness": 14,
                "tickvals": [0, 0.02, 0.04, 0.06, 0.08, 0.1],
                "ticktext": ["0%", "2%", "4%", "6%", "8%", "≥10%"],
            },
        },
    )
    return figure


def evaluate_f0g1_pair_reset(
    exp: Experiment,
    control_qubit: str,
    target_qubit: str,
    *,
    path: Path | str | None = None,
    gef_calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_PAIR_EVALUATION_SHOTS,
    gef_calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    shot_interval: float | None = None,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> Result:
    """
    Measure the residual excitation of both qubits after a calibrated pair reset.

    Parameters
    ----------
    exp : Experiment
        Connected and configured QuEL-3 experiment with calibrated GE and EF π pulses.
    control_qubit, target_qubit : str
        Ordered qubit labels of the pair reset.
    path : Path | str | None, optional
        Saved f0g1 settings. Defaults to `.calibration/<system_id>/f0g1_reset.yaml`.
    gef_calibration : Mapping[str, GefPopulationCalibration] | None, optional
        Reusable GEF population estimation calibration for both qubits.
        Defaults to None, which acquires a calibration.
    n_shots : int, optional
        Shots per initial-state pair and GEF measurement configuration.
        Defaults to 16384.
    gef_calibration_n_shots : int, optional
        Shots per GEF configuration for a new calibration. Defaults to 8192.
    shot_interval : float | None, optional
        Shot interval in ns. Defaults to the configured measurement interval.
    enable_tqdm : bool, optional
        Show GEF acquisition progress. Defaults to True.
    plot : bool, optional
        Display the returned heatmaps. Defaults to True.

    Returns
    -------
    Result
        Per-qubit marginal GEF populations and residual excitation with analytic
        standard errors conditional on the GEF calibration. Matrix rows are
        target preparations g/e and columns are control preparations g/e/f.
        Heatmap colors show P(e) + P(f), saturating at 10%. Each cell lists
        P(e) and P(f) separately with their respective standard errors.

    Notes
    -----
    Temporary frequency overrides on the reset tones or the pair's GE, EF,
    readout, or CR channels raise an error before acquisition.
    """
    cr_label = _pair_cr_label(control_qubit, target_qubit)
    targets = [control_qubit, target_qubit]
    n_shots = _resolve_shot_count(
        n_shots, name="n_shots", default=_DEFAULT_PAIR_EVALUATION_SHOTS
    )
    calibration_shots = None
    if gef_calibration is None:
        calibration_shots = _resolve_shot_count(
            gef_calibration_n_shots,
            name="gef_calibration_n_shots",
            default=_DEFAULT_CALIBRATION_N_SHOTS,
        )
    else:
        gef_calibration = _validate_calibration(targets, gef_calibration)
    interval = _resolve_shot_interval(exp, shot_interval)
    for option, value in (("plot", plot), ("enable_tqdm", enable_tqdm)):
        if not isinstance(value, bool):
            raise TypeError(f"{option} must be boolean.")

    _validate_diagnostic_carriers(
        exp,
        targets,
        extra_channels=(
            f"{control_qubit}-f0g1",
            f"{control_qubit}-ef-reset",
            cr_label,
        ),
    )
    preparations = _pair_preparations(exp, control_qubit, target_qubit)
    reset = prepare_f0g1_pair_reset(exp, control_qubit, target_qubit, path=path)
    sequences = {
        name: _append_reset(preparation, reset)
        for name, preparation in preparations.items()
    }
    with exp.use_reset("off"):
        acquisition = measure_gef_populations(
            exp,
            targets=targets,
            sequences=sequences,
            calibration=gef_calibration,
            n_shots=n_shots,
            calibration_n_shots=calibration_shots,
            shot_interval=interval,
            n_bootstrap=0,
            enable_tqdm=enable_tqdm,
            progress_label="f0g1 pair reset",
        )

    fits = cast(Mapping[str, Mapping[str, GefPopulationFit]], acquisition.data["fits"])
    grids = {}
    populations = {}
    residual_excitation = {}
    standard_error = {}
    for qubit in targets:
        grid = [
            [fits[f"{control}/{target}"][qubit] for control in _CONTROL_STATES]
            for target in _TARGET_STATES
        ]
        grids[qubit] = grid
        population = np.asarray([[fit.population for fit in row] for row in grid])
        covariance = np.asarray(
            [[fit.population_covariance for fit in row] for row in grid]
        )
        populations[qubit] = population
        residual_excitation[qubit] = population[..., 1:].sum(axis=-1)
        variance = covariance[..., 1:, 1:].sum(axis=(-2, -1))
        standard_error[qubit] = np.sqrt(np.maximum(0.0, variance))

    figure = _residual_excitation_figure(
        control_qubit, target_qubit, residual_excitation, grids
    )
    if plot:
        figure.show()
    measurement_options = dict(
        cast(Mapping[str, object], acquisition.data["measurement_options"])
    )
    measurement_options["gef_calibration_n_shots"] = measurement_options.pop(
        "calibration_n_shots"
    )
    return Result(
        data={
            "control_qubit": control_qubit,
            "target_qubit": target_qubit,
            "control_state_order": _CONTROL_STATES,
            "target_state_order": _TARGET_STATES,
            "state_order": _CONTROL_STATES,
            "populations": populations,
            "residual_excitation": residual_excitation,
            "residual_excitation_standard_error": standard_error,
            "calibration": acquisition.data["calibration"],
            "measurement_options": measurement_options,
        },
        figure=figure,
    )
