"""Shared sweep acquisition, fitting, and plotting for reset calibrations."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from typing import cast

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike, NDArray
from plotly.subplots import make_subplots
from qxpulse import PulseSchedule
from qxvisualizer import DEFAULT_WIDTH
from scipy.optimize import curve_fit

from qubex.analysis.fitting import COLORS, func_exp_decay
from qubex.contrib.experiment._single_shot_batch import _resolve_shot_interval
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    GefPopulationCalibration,
    GefPopulationFit,
    _resolve_shot_count,
    _validate_calibration,
    measure_gef_populations,
)
from qubex.experiment import Experiment

from .waveforms import _drive_pulse, _grid_duration, _ResetTone

logger = logging.getLogger(__name__)

_DEFAULT_N_SHOTS = 2048
_MAX_FINE_DURATION_NS = 2048.0
_DEFAULT_DECAY_FACTORS = (0, 0.25, 0.5, 1, 2, 4)
_MIN_DRIVEN_POINTS = 4
_MIN_FINE_FIT_POINTS = 5


class _UnresolvedCalibration(ValueError):
    """Indicate that acquired data could not resolve a calibration stage."""


@dataclass(frozen=True)
class _Selection:
    """Record the adopted estimate and the measured point supporting a fallback."""

    value: float
    source: str
    reason: str | None = None
    point: tuple[int, int] | None = None


@dataclass
class _Sweep:
    """Store the measured GEF populations and an optional fit overlay."""

    x: NDArray[np.float64]
    populations: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    axis: str
    fit: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    drive_duration_ns: float | None = None
    drive_amplitudes: tuple[tuple[str, float], ...] = ()
    selection: _Selection | None = None

    def select(
        self,
        value: float,
        source: str,
        *,
        reason: str | None = None,
        point: tuple[int, int] | None = None,
    ) -> float:
        """Store the adopted value and its provenance."""
        self.selection = _Selection(value, source, reason, point)
        return value


def _positive(name: str, value: float) -> float:
    """Validate one physical or sweep parameter that must be positive."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return resolved


def _resolve_drive_amplitude(
    exp: Experiment,
    target: str,
    *,
    amplitude_name: str,
    amplitude: float | None,
    target_ge_equivalent_rabi_frequency: float | None,
    default_ge_rabi_frequency_ghz: float,
    automatic_limit: float,
) -> float:
    """Use a manual amplitude or convert and cap a GE-equivalent drive rate."""
    if amplitude is not None:
        if target_ge_equivalent_rabi_frequency is not None:
            raise ValueError(
                f"Specify either {amplitude_name} or target_ge_equivalent_rabi_frequency."
            )
        return _positive(amplitude_name, amplitude)

    rate = (
        default_ge_rabi_frequency_ghz
        if target_ge_equivalent_rabi_frequency is None
        else _positive(
            "target_ge_equivalent_rabi_frequency", target_ge_equivalent_rabi_frequency
        )
    )
    ge_label = exp.ctx.resolve_ge_label(target)
    try:
        requested = _positive(
            "GE-equivalent control amplitude",
            exp.calc_control_amplitude(ge_label, rate),
        )
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"Cannot convert the GE Rabi frequency for {ge_label!r}. "
            f"Run obtain_rabi_params() or specify {amplitude_name} directly."
        ) from exc
    return min(requested, automatic_limit)


def _grid(name: str, values: ArrayLike, minimum_size: int = 3) -> NDArray[np.float64]:
    """Require finite, strictly increasing sweep coordinates."""
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or raw.size < minimum_size:
        raise ValueError(f"{name} must contain at least {minimum_size} coordinates.")
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in raw):
        raise TypeError(f"{name} must contain real numbers.")
    grid = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError(f"{name} must be finite and strictly increasing.")
    return grid


def _decay_factors(name: str, values: ArrayLike | None) -> NDArray[np.float64] | None:
    """Validate the driven points before starting the frequency sweeps."""
    if values is None:
        return None
    factors = _grid(name, values, _MIN_DRIVEN_POINTS)
    if factors[0] < 0 or np.count_nonzero(factors > 0) < _MIN_DRIVEN_POINTS:
        raise ValueError(
            f"{name} must be nonnegative and include four positive factors."
        )
    return factors


def _round_duration(duration: float, period: float, *, round_up: bool) -> float:
    """Round a duration in the requested direction, allowing grid roundoff."""
    samples = duration / period
    nearest = round(samples)
    if math.isclose(samples, nearest, rel_tol=0, abs_tol=1e-8):
        return nearest * period
    count = math.ceil(samples) if round_up else math.floor(samples)
    return count * period


class _CalibrationAcquisition:
    """Acquire and retain sweeps that share one GEF calibration."""

    def __init__(
        self,
        exp: Experiment,
        target: str,
        *,
        sampling_period: float,
        ramp_duration_ns: float,
        rate_power: int,
        wait_duration_ns: float,
        calibration: Mapping[str, GefPopulationCalibration] | None,
        n_shots: int,
        calibration_n_shots: int,
        shot_interval: float | None,
        enable_tqdm: bool,
        plot: bool,
    ) -> None:
        self.exp = exp
        self.target = target
        self.period = sampling_period
        self.ramp = _grid_duration(
            "ramp_duration",
            _positive("ramp_duration", ramp_duration_ns),
            self.period,
        )
        if isinstance(wait_duration_ns, bool) or not isinstance(wait_duration_ns, Real):
            raise TypeError("wait_duration must be a real number.")
        self.wait = _grid_duration("wait_duration", wait_duration_ns, self.period)
        if self.ramp == 0 or wait_duration_ns < 0:
            raise ValueError("A reset requires a positive ramp and nonnegative wait.")
        # The flat section contributes its full length, so only sample the two ramps.
        ramp_pair_duration = 2 * self.ramp
        envelope = _drive_pulse(ramp_pair_duration, self.ramp, self.period).values
        effective_ramp_duration = self.period * float(
            np.sum(np.abs(envelope) ** rate_power)
        )
        self._ramp_duration_loss = ramp_pair_duration - effective_ramp_duration
        if calibration is not None:
            _validate_calibration([target], calibration)
        self.calibration = calibration
        self.n_shots = _resolve_shot_count(
            n_shots, name="n_shots", default=_DEFAULT_N_SHOTS
        )
        self.calibration_n_shots = None
        if calibration is None:
            self.calibration_n_shots = _resolve_shot_count(
                calibration_n_shots,
                name="gef_calibration_n_shots",
                default=_DEFAULT_CALIBRATION_N_SHOTS,
            )
        self.shot_interval = _resolve_shot_interval(exp, shot_interval)
        self.enable_tqdm = enable_tqdm
        self.plot = plot
        self.sweeps: dict[str, _Sweep] = {}

    def duration(self, value: float) -> float:
        """Make room for both ramps and align a derived duration to the backend grid."""
        return _round_duration(max(2 * self.ramp, value), self.period, round_up=True)

    def duration_for_effective_time(self, effective_duration: float) -> float:
        """Convert a full-amplitude drive time to a sampled pulse with ramps."""
        return self.duration(effective_duration + self._ramp_duration_loss)

    def decay_time(self, sweep: _Sweep, column: int, stage: str) -> float:
        """Fit the time constant or estimate it from the measured endpoint."""
        population = sweep.populations[:, column]
        if not np.all(np.isfinite(population)):
            raise ValueError(f"{stage}: populations must be finite.")
        try:
            tau = _decay_time(sweep, column, stage)
        except _UnresolvedCalibration as exc:
            reason = str(exc)
            positive = sweep.x[sweep.x > 0] - self._ramp_duration_loss
            lower, upper = float(positive[0]), float(positive[-1])
            reference_time = lower if sweep.x[0] > 0 else 0.0
            reference, endpoint = population[0], population[-1]
            if endpoint <= reference:
                estimate = math.inf
                reason += " The endpoint population did not exceed the reference."
            elif endpoint >= 1:
                estimate = 0.0
            else:
                transfer = (endpoint - reference) / (1 - reference)
                estimate = -(upper - reference_time) / math.log1p(-transfer)
            tau = float(np.clip(estimate, lower, upper))
            source = "endpoint"
            if tau != estimate:
                source = "endpoint_limited"
                bound = "lower" if estimate < lower else "upper"
                reason += f" Using the {bound} duration bound ({tau:g} ns)."
            return sweep.select(
                tau, source, reason=reason, point=(len(population) - 1, column)
            )
        return sweep.select(tau, "fit")

    def estimate_fine_duration(
        self,
        coarse_duration: float,
        coarse_population: float,
        target_population: float,
        *,
        limit: float,
        tone_name: str,
    ) -> float:
        """Estimate the fine pulse length from the coarse transfer and ramp loss."""
        # Keep the coarse transfer away from the logarithm's endpoints.
        epsilon = np.finfo(float).eps
        observed = float(np.clip(coarse_population, epsilon, 1 - epsilon))
        effective_coarse = coarse_duration - self._ramp_duration_loss
        effective_fine = (
            effective_coarse * math.log1p(-target_population) / math.log1p(-observed)
        )
        duration = self.duration_for_effective_time(effective_fine)
        if duration > limit:
            logger.warning(
                "%s: estimated %s fine duration %.6g ns exceeds the limit, using %g ns.",
                self.target,
                tone_name,
                duration,
                limit,
            )
        return min(duration, limit)

    def fine_duration_limit(self) -> float:
        """Return the fine pulse limit rounded down to the sampling grid."""
        limit = _round_duration(_MAX_FINE_DURATION_NS, self.period, round_up=False)
        if self.duration(0) > limit:
            raise ValueError(
                "Fine duration limit must include a sample grid point allowing both ramps."
            )
        return limit

    def decay_durations(
        self, duration: float, factors: NDArray[np.float64] | None, stage: str
    ) -> NDArray[np.float64]:
        """Keep the drive-off reference and require four distinct driven points."""
        selected = _DEFAULT_DECAY_FACTORS if factors is None else factors
        durations = np.unique(
            [self.duration(duration * factor) if factor else 0.0 for factor in selected]
        )
        if np.count_nonzero(durations > 0) >= _MIN_DRIVEN_POINTS:
            return durations
        if factors is None:
            # The default grid already contains duration, 2 × duration, and 4 × duration.
            return np.sort(np.append(durations, self.duration(3 * duration)))
        raise _UnresolvedCalibration(
            f"{stage}: at least four distinct positive durations are required on the sample grid."
        )

    def acquire(
        self,
        stage: str,
        coordinates: NDArray[np.float64],
        axis: str,
        schedules: Mapping[str, PulseSchedule],
        *,
        tones: Sequence[_ResetTone],
        drive_duration_ns: float | None = None,
    ) -> _Sweep:
        """Measure one sweep and retain the GEF calibration for the next stage."""
        with self.exp.use_reset("off"):
            result = measure_gef_populations(
                self.exp,
                targets=[self.target],
                sequences=schedules,
                calibration=self.calibration,
                n_shots=self.n_shots,
                calibration_n_shots=self.calibration_n_shots,
                shot_interval=self.shot_interval,
                n_bootstrap=0,
                enable_tqdm=self.enable_tqdm,
                progress_label=stage.replace("_", " "),
            )
        self.calibration = cast(
            Mapping[str, GefPopulationCalibration], result.data["calibration"]
        )
        fits = cast(Mapping[str, Mapping[str, GefPopulationFit]], result.data["fits"])
        selected = [fits[name][self.target] for name in schedules]
        sweep = _Sweep(
            coordinates,
            np.stack([fit.population for fit in selected]),
            np.stack([fit.population_standard_error for fit in selected]),
            axis,
            drive_duration_ns=drive_duration_ns,
            drive_amplitudes=tuple(
                (tone.label.removeprefix(f"{self.target}-"), tone.amplitude)
                for tone in tones
            ),
        )
        self.sweeps[stage] = sweep
        return sweep

    @contextmanager
    def show_stage(self, stage: str) -> Iterator[None]:
        """Display acquired data and any fit when a calibration stage ends."""
        try:
            yield
        finally:
            if self.plot and stage in self.sweeps:
                figure = _sweep_figure({stage: self.sweeps[stage]})
                try:
                    figure.show()
                except Exception as exc:
                    logger.warning(
                        "Could not display the %s calibration figure for %s: %s",
                        stage,
                        self.target,
                        exc,
                    )


def _peak_index(
    sweep: _Sweep,
    column: int,
    stage: str,
    *,
    dip: bool = False,
    allow_boundary: bool = False,
) -> int:
    """Require a peak that differs significantly from each measured side."""
    signal = sweep.populations[:, column]
    score = -signal if dip else signal
    peak = int(np.argmax(score))
    # Treat tied maxima as one peak so the contrast check is symmetric at both edges.
    left, right = _peak_region(score, peak, float(score[peak]))
    if not allow_boundary and (left == 0 or right == score.size):
        raise _UnresolvedCalibration(f"{stage}: maximum is at the sweep boundary.")
    if left == 0 and right == score.size:
        raise _UnresolvedCalibration(f"{stage}: peak contrast is unresolved.")

    errors = sweep.standard_error[:, column]
    for start, stop in ((0, left), (right, score.size)):
        if start == stop:
            continue
        shoulder = start + int(np.argmin(score[start:stop]))
        noise = np.hypot(errors[peak], errors[shoulder])
        if score[peak] - score[shoulder] <= max(2.0 * noise, 1e-8):
            raise _UnresolvedCalibration(f"{stage}: peak contrast is unresolved.")
    return peak


def _peak_region(
    population: NDArray[np.float64], peak: int, minimum: float
) -> tuple[int, int]:
    """Return half-open bounds for the contiguous samples at or above the threshold."""
    start, stop = peak, peak + 1
    while start > 0 and population[start - 1] >= minimum:
        start -= 1
    while stop < population.size and population[stop] >= minimum:
        stop += 1
    return start, stop


def _measured_peak_frequency(sweep: _Sweep, column: int, reason: str) -> float:
    """Adopt and mark the frequency with the largest measured population."""
    population = sweep.populations[:, column]
    if not np.all(np.isfinite(population)):
        raise ValueError("Peak populations must be finite.")
    peak = int(np.argmax(population))
    return sweep.select(
        float(sweep.x[peak]), "measured_peak", reason=reason, point=(peak, column)
    )


def _fine_peak_frequency(sweep: _Sweep, column: int, stage: str) -> float:
    """Adopt an in-window fitted frequency or the measured maximum."""
    if not np.all(np.isfinite(sweep.populations[:, column])):
        raise ValueError(f"{stage}: populations must be finite.")
    try:
        frequency = _fit_fine_peak(sweep, column, stage)
    except (_UnresolvedCalibration, np.linalg.LinAlgError) as exc:
        return _measured_peak_frequency(sweep, column, str(exc))
    return sweep.select(frequency, "fit")


def _fit_fine_peak(sweep: _Sweep, column: int, stage: str) -> float:
    """Estimate the frequency of a resolved, downward-opening quadratic peak."""
    frequencies = sweep.x
    population = sweep.populations[:, column]
    peak = _peak_index(sweep, column, stage, allow_boundary=True)
    peak_population = float(population[peak])

    start, stop = _peak_region(population, peak, 0.8 * peak_population)
    if stop - start < _MIN_FINE_FIT_POINTS:
        start = min(
            max(0, peak - _MIN_FINE_FIT_POINTS // 2),
            len(frequencies) - _MIN_FINE_FIT_POINTS,
        )
        stop = start + _MIN_FINE_FIT_POINTS
    reference = frequencies[peak]
    dx = (frequencies[start:stop] - reference) * 1e3
    # Subtract the peak so an exactly flat window gives zero curvature.
    relative_population = population[start:stop] - peak_population
    curvature, slope, intercept = np.polyfit(dx, relative_population, 2)
    if curvature < 0:
        center = -slope / (2 * curvature)
        if dx[0] <= center <= dx[-1]:
            fit_x = np.linspace(dx[0], dx[-1], 101)
            fit_y = peak_population + np.polyval((curvature, slope, intercept), fit_x)
            sweep.fit = (reference + fit_x * 1e-3, fit_y)
            return float(reference + center * 1e-3)

    raise _UnresolvedCalibration(f"{stage}: quadratic maximum is unresolved.")


def _decay_time(sweep: _Sweep, column: int, stage: str) -> float:
    """Fit the time constant of the population measured with the drive on."""
    driven = sweep.x > 0
    x = sweep.x[driven]
    # The common ramp correction cancels in elapsed time from the first driven point.
    elapsed = x - x[0]
    population = sweep.populations[driven, column]
    error = sweep.standard_error[driven, column]
    if population[-1] - population[0] <= max(2 * np.hypot(error[0], error[-1]), 1e-8):
        raise _UnresolvedCalibration(f"{stage}: increase in population is unresolved.")
    try:
        parameters, covariance = curve_fit(
            func_exp_decay,
            elapsed,
            1 - population,
            p0=(population[-1] - population[0], elapsed[-1] / 3, 1 - population[-1]),
            bounds=((0, np.finfo(float).eps, 0), (1, np.inf, 1)),
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        raise _UnresolvedCalibration(
            f"{stage}: exponential fit did not converge."
        ) from exc
    tau = parameters[1]
    tau_variance = covariance[1, 1]
    if not 0 < tau <= elapsed[-1] or not 0 <= tau_variance < tau**2:
        raise _UnresolvedCalibration(f"{stage}: fitted time constant is unresolved.")
    fine = np.linspace(x[0], x[-1], 201)
    excitation = np.asarray(func_exp_decay(fine - x[0], *parameters), dtype=np.float64)
    sweep.fit = (fine, 1.0 - excitation)
    return float(tau)


def _sweep_title(stage: str, sweep: _Sweep) -> str:
    """Label a calibration panel with its actual drive settings."""
    amplitudes = " · ".join(
        f"{name} amp {amplitude:.4g}" for name, amplitude in sweep.drive_amplitudes
    )
    duration = (
        f"Drive {sweep.drive_duration_ns:g} ns"
        if sweep.drive_duration_ns is not None
        else f"Drive sweep {sweep.x[0]:g}–{sweep.x[-1]:g} ns"
    )
    return f"{stage}<br><sup>{amplitudes} · {duration}</sup>"


def _sweep_figure(sweeps: Mapping[str, _Sweep]) -> go.Figure:
    """Plot the measured populations and available fits in stage order."""
    figure = make_subplots(
        rows=len(sweeps),
        cols=1,
        subplot_titles=tuple(
            _sweep_title(stage, sweep) for stage, sweep in sweeps.items()
        ),
    )
    for row, sweep in enumerate(sweeps.values(), start=1):
        for index, state in enumerate("gef"):
            figure.add_trace(
                go.Scatter(
                    x=sweep.x,
                    y=sweep.populations[:, index],
                    error_y={"array": sweep.standard_error[:, index]},
                    mode="markers",
                    name=f"P_{state}",
                    legendgroup=state,
                    showlegend=row == 1,
                    marker={"color": COLORS[index]},
                ),
                row=row,
                col=1,
            )
        if sweep.fit is not None:
            figure.add_trace(
                go.Scatter(x=sweep.fit[0], y=sweep.fit[1], mode="lines", name="Fit"),
                row=row,
                col=1,
            )
        selection = sweep.selection
        if selection is not None and selection.point is not None:
            point, column = selection.point
            unit = "GHz" if selection.source == "measured_peak" else "ns"
            figure.add_trace(
                go.Scatter(
                    x=[sweep.x[point]],
                    y=[sweep.populations[point, column]],
                    mode="markers",
                    name="Selected point",
                    marker={"symbol": "diamond-open", "size": 13, "color": "black"},
                    text=[
                        f"{selection.source}: {selection.value:g} {unit}<br>{selection.reason}"
                    ],
                    hovertemplate="%{text}<extra></extra>",
                ),
                row=row,
                col=1,
            )
        figure.update_xaxes(title_text=sweep.axis, row=row, col=1)
        figure.update_yaxes(title_text="Population", row=row, col=1)
    figure.update_layout(
        template="plotly_white", width=DEFAULT_WIDTH, height=330 * len(sweeps)
    )
    return figure


def _sweep_figures(
    sweeps: Mapping[str, _Sweep], groups: Mapping[str, Sequence[str]]
) -> dict[str, go.Figure]:
    """Build named figures for all measured stages, including failed fits."""
    figures = {}
    for group, stages in groups.items():
        measured = {stage: sweeps[stage] for stage in stages if stage in sweeps}
        if measured:
            figures[group] = _sweep_figure(measured)
    return figures
