"""Shared acquisition and results for single-qubit reset evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import cast

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from qxpulse import Blank, PulseSchedule
from qxvisualizer import DEFAULT_WIDTH

from qubex.analysis import fitting
from qubex.contrib.experiment._single_shot_batch import _resolve_shot_interval
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    _DEFAULT_N_SHOTS,
    GefPopulationBootstrap,
    GefPopulationCalibration,
    GefPopulationFit,
    _normalize_bootstrap_calibration_iq,
    _resolve_shot_count,
    _validate_calibration,
    _validate_nonnegative_integer,
    measure_gef_populations,
)
from qubex.experiment import Experiment
from qubex.experiment.models.result import Result

from .waveforms import _append_reset, _grid_duration

_STATES = ("g", "e", "f")
_DEFAULT_FINAL_EVALUATION_SHOTS = 4 * _DEFAULT_N_SHOTS


@dataclass(frozen=True)
class _EvaluationOptions:
    """Validated acquisition and display options for reset evaluation."""

    n_shots: int
    sweep_n_shots: int
    gef_calibration_n_shots: int | None
    final_n_bootstrap: int
    shot_interval: float
    sweep_duration: bool
    measure_off_reference: bool
    enable_tqdm: bool
    plot: bool


def _resolve_evaluation_options(
    exp: Experiment,
    *,
    gef_calibration: Mapping[str, GefPopulationCalibration] | None,
    n_shots: int,
    sweep_n_shots: int,
    gef_calibration_n_shots: int,
    final_n_bootstrap: int,
    shot_interval: float | None,
    sweep_duration: bool,
    measure_off_reference: bool,
    enable_tqdm: bool,
    plot: bool,
) -> _EvaluationOptions:
    """Validate the common options before configuring aliases or measuring."""
    n_shots = _resolve_shot_count(
        n_shots, name="n_shots", default=_DEFAULT_FINAL_EVALUATION_SHOTS
    )
    sweep_n_shots = _resolve_shot_count(
        sweep_n_shots, name="sweep_n_shots", default=_DEFAULT_N_SHOTS
    )
    calibration_shots = (
        _resolve_shot_count(
            gef_calibration_n_shots,
            name="gef_calibration_n_shots",
            default=_DEFAULT_CALIBRATION_N_SHOTS,
        )
        if gef_calibration is None
        else None
    )
    final_n_bootstrap = _validate_nonnegative_integer(
        final_n_bootstrap, name="final_n_bootstrap"
    )
    interval = _resolve_shot_interval(exp, shot_interval)
    for name, value in (
        ("sweep_duration", sweep_duration),
        ("measure_off_reference", measure_off_reference),
        ("enable_tqdm", enable_tqdm),
        ("plot", plot),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean.")
    return _EvaluationOptions(
        n_shots=n_shots,
        sweep_n_shots=sweep_n_shots,
        gef_calibration_n_shots=calibration_shots,
        final_n_bootstrap=final_n_bootstrap,
        shot_interval=interval,
        sweep_duration=sweep_duration,
        measure_off_reference=measure_off_reference,
        enable_tqdm=enable_tqdm,
        plot=plot,
    )


def _evaluation_calibration(
    target: str,
    calibration: Mapping[str, GefPopulationCalibration] | None,
    final_n_bootstrap: int,
) -> Mapping[str, GefPopulationCalibration] | None:
    """Check reusable GEF calibration and any IQ required for bootstrapping."""
    if calibration is None:
        return None
    selected = _validate_calibration([target], calibration)
    if final_n_bootstrap:
        _normalize_bootstrap_calibration_iq(selected, [target])
    return selected


def _drive_durations(
    ramp: float, drive_duration: float, sampling_period: float, *, sweep_duration: bool
) -> NDArray[np.float64]:
    """Return the endpoint, preceded by zero and doubled drive lengths for a sweep."""
    if isinstance(drive_duration, bool) or not isinstance(drive_duration, Real):
        raise TypeError("drive_duration must be a real number.")
    samples = 2 * round(
        _grid_duration("ramp_duration_ns", ramp, sampling_period) / sampling_period
    )
    last = round(
        _grid_duration("drive_duration", drive_duration, sampling_period)
        / sampling_period
    )
    if samples == 0:
        raise ValueError("ramp_duration_ns must span at least one sample.")
    if last < samples:
        raise ValueError("drive_duration must cover both ramps.")

    durations = []
    if sweep_duration:
        durations.append(0)
        while samples < last:
            durations.append(samples)
            samples *= 2
    durations.append(last)
    return np.asarray(durations, dtype=np.float64) * sampling_period


def _blank_reference(reset: PulseSchedule) -> PulseSchedule:
    """Keep the endpoint timing and carriers with the reset pulses idle."""
    with PulseSchedule() as reference:
        for label in reset.labels:
            period = reset.get_sequence(label, copy=False).sampling_period
            reference.add(label, Blank(reset.duration, sampling_period=period))
        reference.set_frequencies(reset.get_frequencies())
    return reference


def _population_figure(
    target: str,
    durations: NDArray[np.float64],
    populations: NDArray[np.float64],
    final_standard_error: NDArray[np.float64],
    *,
    reset_name: str,
    prepared_states: tuple[str, ...],
    amplitude_details: str,
) -> go.Figure:
    """Plot the full sweep on a linear axis with analytic errors at the endpoint."""
    figure = make_subplots(
        rows=len(prepared_states),
        cols=1,
        shared_xaxes=True,
        subplot_titles=tuple(f"Initial {state}" for state in prepared_states),
    )
    for row in range(len(prepared_states)):
        for column, state in enumerate(_STATES):
            error = np.zeros(durations.size)
            error[-1] = final_standard_error[row, column]
            figure.add_trace(
                go.Scatter(
                    x=durations,
                    y=populations[:, row, column],
                    error_y={"type": "data", "array": error},
                    mode="markers",
                    marker={"color": fitting.COLORS[column]},
                    name=f"P_{state}",
                    legendgroup=state,
                    showlegend=row == 0,
                ),
                row=row + 1,
                col=1,
            )
    lower = min(0.0, float(np.min(populations[-1] - final_standard_error)))
    upper = max(1.0, float(np.max(populations[-1] + final_standard_error)))
    figure.update_yaxes(title_text="Population", range=[lower - 0.03, upper + 0.03])
    figure.update_xaxes(type="linear")
    figure.update_xaxes(
        title_text="Drive duration (ns)", row=len(prepared_states), col=1
    )
    figure.update_layout(
        title=(
            f"{reset_name} reset: {target}<br>"
            f"<sup>{amplitude_details} · Drive sweep {durations[0]:g}–{durations[-1]:g} ns</sup>"
        ),
        template="plotly_white",
        width=DEFAULT_WIDTH,
        height=250 * len(prepared_states),
    )
    return figure


def _final_population_figure(
    target: str,
    duration: float,
    populations: NDArray[np.float64],
    standard_error: NDArray[np.float64],
    *,
    reset_name: str,
    prepared_states: tuple[str, ...],
    amplitude_details: str,
) -> go.Figure:
    """Show the final populations and standard errors by initial state."""
    color_max = 0.05
    values = populations.T
    text = [
        [
            f"{value:.2%}<br>± {error:.2%}"
            for value, error in zip(row, errors, strict=True)
        ]
        for row, errors in zip(values, standard_error.T, strict=True)
    ]
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=prepared_states,
            y=_STATES,
            text=text,
            texttemplate="%{text}",
            hovertemplate="Initial %{x}<br>Final %{y}<br>%{text}<extra></extra>",
            colorscale="Blues",
            zmin=0,
            zmax=color_max,
            colorbar={
                "title": f"Population<br>(saturated ≥ {color_max:.0%})",
                "tickformat": ".0%",
            },
        )
    )
    figure.update_xaxes(title_text="Initial state")
    figure.update_yaxes(title_text="Final state", autorange="reversed")
    figure.update_layout(
        title=(
            f"{reset_name} reset final populations for {target}"
            f"<br><sup>{amplitude_details} · Drive {duration:g} ns · estimate ± standard error</sup>"
        ),
        template="plotly_white",
        width=DEFAULT_WIDTH,
        height=400,
    )
    return figure


def _evaluate_reset(
    exp: Experiment,
    target: str,
    *,
    reset_name: str,
    durations: NDArray[np.float64],
    preparations: Mapping[str, PulseSchedule],
    resets: Sequence[PulseSchedule],
    parameters: dict[str, object],
    drive_amplitudes: Sequence[tuple[str, float]],
    calibration: Mapping[str, GefPopulationCalibration] | None,
    options: _EvaluationOptions,
) -> Result:
    """Acquire the final reset populations and optional duration sweep."""
    prepared_states = tuple(preparations)
    last = len(durations) - 1
    endpoint = resets[-1]
    reference = _blank_reference(endpoint) if options.measure_off_reference else None
    final_schedules: dict[str, PulseSchedule] = {}
    for state, prep in preparations.items():
        final_schedules[f"{state}/{last}"] = _append_reset(prep, endpoint)
        if reference is not None:
            final_schedules[f"{state}/off"] = _append_reset(prep, reference)

    fits: dict[str, Mapping[str, GefPopulationFit]] = {}
    with exp.use_reset("off"):
        if options.sweep_duration:
            sweep_schedules = {
                f"{state}/0": prep for state, prep in preparations.items()
            }
            for index, reset in enumerate(resets[:-1], start=1):
                for state, prep in preparations.items():
                    sweep_schedules[f"{state}/{index}"] = _append_reset(prep, reset)
            sweep = measure_gef_populations(
                exp,
                targets=[target],
                sequences=sweep_schedules,
                calibration=calibration,
                calibration_n_shots=options.gef_calibration_n_shots,
                n_shots=options.sweep_n_shots,
                shot_interval=options.shot_interval,
                n_bootstrap=0,
                enable_tqdm=options.enable_tqdm,
                progress_label=f"{reset_name} reset sweep",
            )
            calibration = cast(
                Mapping[str, GefPopulationCalibration], sweep.data["calibration"]
            )
            fits.update(
                cast(Mapping[str, Mapping[str, GefPopulationFit]], sweep.data["fits"])
            )
        final = measure_gef_populations(
            exp,
            targets=[target],
            sequences=final_schedules,
            calibration=calibration,
            calibration_n_shots=options.gef_calibration_n_shots
            if calibration is None
            else None,
            n_shots=options.n_shots,
            shot_interval=options.shot_interval,
            n_bootstrap=options.final_n_bootstrap,
            enable_tqdm=options.enable_tqdm,
            progress_label=f"{reset_name} reset endpoint",
        )

    fits.update(cast(Mapping[str, Mapping[str, GefPopulationFit]], final.data["fits"]))
    grid = [
        [fits[f"{state}/{index}"][target] for state in prepared_states]
        for index in range(last + 1)
    ]
    populations = np.stack([[fit.population for fit in row] for row in grid])
    final_populations = populations[-1]
    standard_error = np.stack(
        [[fit.population_standard_error for fit in row] for row in grid]
    )
    final_standard_error = standard_error[-1]
    final_covariance = np.stack([fit.population_covariance for fit in grid[-1]])
    amplitude_details = " · ".join(
        f"{name} amp {amplitude:.4g}" for name, amplitude in drive_amplitudes
    )
    final_figure = _final_population_figure(
        target,
        durations[-1],
        final_populations,
        final_standard_error,
        reset_name=reset_name,
        prepared_states=prepared_states,
        amplitude_details=amplitude_details,
    )
    figure = final_figure
    if options.sweep_duration:
        figure = _population_figure(
            target,
            durations,
            populations,
            final_standard_error,
            reset_name=reset_name,
            prepared_states=prepared_states,
            amplitude_details=amplitude_details,
        )
    data: dict[str, object] = {
        "target": target,
        "state_order": _STATES,
        "drive_durations_ns": durations,
        "populations": populations,
        "population_standard_error": standard_error,
        "final_populations": final_populations,
        "final_population_standard_error": final_standard_error,
        "final_excitation": final_populations[:, 1:].sum(axis=-1),
        "final_excitation_standard_error": np.sqrt(
            np.maximum(0.0, final_covariance[:, 1:, 1:].sum(axis=(1, 2)))
        ),
        "calibration": final.data["calibration"],
        "reset_parameters": parameters,
        "measurement_options": {
            "n_shots": options.n_shots,
            "sweep_n_shots": options.sweep_n_shots if options.sweep_duration else None,
            "gef_calibration_n_shots": options.gef_calibration_n_shots,
            "final_n_bootstrap": options.final_n_bootstrap,
            "shot_interval_ns": options.shot_interval,
        },
    }
    if prepared_states != _STATES:
        data["prepared_state_order"] = prepared_states

    bootstrap = None
    if options.final_n_bootstrap:
        bootstrap = cast(
            Mapping[str, Mapping[str, GefPopulationBootstrap]], final.data["bootstrap"]
        )
        data["final_bootstrap"] = {
            state: bootstrap[f"{state}/{last}"][target] for state in prepared_states
        }
    if options.measure_off_reference:
        reference_fits = [fits[f"{state}/off"][target] for state in prepared_states]
        off_reference: dict[str, object] = {
            "populations": np.stack([fit.population for fit in reference_fits]),
            "population_standard_error": np.stack(
                [fit.population_standard_error for fit in reference_fits]
            ),
        }
        if bootstrap is not None:
            off_reference["bootstrap"] = {
                state: bootstrap[f"{state}/off"][target] for state in prepared_states
            }
        data["off_reference"] = off_reference
    if options.plot:
        figure.show()
        if options.sweep_duration:
            final_figure.show()
    return Result(data=data, figure=figure, figures={"final_populations": final_figure})
