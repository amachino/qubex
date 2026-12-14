"""Shared acquisition, validation, and storage for reset calibrations."""

from __future__ import annotations

import math
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import cast

import numpy as np
import plotly.graph_objects as go
import yaml
from numpy.typing import ArrayLike, NDArray
from plotly.subplots import make_subplots
from qxpulse import PulseSchedule
from qxpulse.waveform import floor_to_sampling_period
from scipy.optimize import curve_fit

from qubex.analysis.fitting import COLORS, func_exp_decay
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    GefPopulationCalibration,
    GefPopulationFit,
    _resolve_shot_count,
    _resolve_shot_interval,
    _validate_calibration,
    measure_gef_populations,
)
from qubex.experiment import Experiment

from .support import _grid_duration

_DEFAULT_N_SHOTS = 2048
_RESET_FILE_LOCK = Lock()


class _UnresolvedCalibration(ValueError):
    """Indicate that acquired data could not resolve a calibration stage."""


@dataclass
class _Sweep:
    """Store the measured GEF populations and an optional fit overlay."""

    x: NDArray[np.float64]
    populations: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    axis: str
    fit: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    drive_duration_ns: float | None = None


def _positive(name: str, value: float) -> float:
    """Validate one physical or sweep parameter that must be positive."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return resolved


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


def _ceil_duration(duration: float, period: float) -> float:
    """Round a derived duration upward, preserving values already on the grid."""
    samples = duration / period
    nearest = round(samples)
    if math.isclose(samples, nearest, rel_tol=0, abs_tol=1e-8):
        return nearest * period
    return math.ceil(samples) * period


class _CalibrationAcquisition:
    """Acquire and retain sweeps that share one GEF calibration."""

    def __init__(
        self,
        exp: Experiment,
        target: str,
        *,
        sampling_period: float,
        ramp_duration_ns: float,
        wait_duration_ns: float,
        calibration: Mapping[str, GefPopulationCalibration] | None,
        n_shots: int,
        calibration_n_shots: int,
        shot_interval: float | None,
        enable_tqdm: bool,
    ) -> None:
        self.exp = exp
        self.target = target
        self.period = sampling_period
        self.ramp = _grid_duration(
            "ramp_duration_ns",
            _positive("ramp_duration_ns", ramp_duration_ns),
            self.period,
        )
        if isinstance(wait_duration_ns, bool) or not isinstance(wait_duration_ns, Real):
            raise TypeError("wait_duration_ns must be a real number.")
        self.wait = _grid_duration("wait_duration_ns", wait_duration_ns, self.period)
        if self.ramp == 0 or wait_duration_ns < 0:
            raise ValueError("A reset requires a positive ramp and nonnegative wait.")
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
                name="calibration_n_shots",
                default=_DEFAULT_CALIBRATION_N_SHOTS,
            )
        self.shot_interval = _resolve_shot_interval(exp, shot_interval)
        self.enable_tqdm = enable_tqdm
        self.sweeps: dict[str, _Sweep] = {}

    def duration(self, value: float) -> float:
        """Make room for both ramps and align a derived duration to the backend grid."""
        return _ceil_duration(max(2 * self.ramp, value), self.period)

    def fine_duration_bounds(self, bounds: NDArray[np.float64]) -> tuple[float, float]:
        """Find valid fine pulse durations on the sampling grid within the bounds."""
        lower = self.duration(float(bounds[0]))
        upper = _grid_duration(
            "fine duration upper bound",
            floor_to_sampling_period(float(bounds[1]), self.period),
            self.period,
        )
        if lower > upper:
            raise ValueError(
                "Fine duration bounds must include a sample grid point allowing both ramps."
            )
        return lower, upper

    def acquire(
        self,
        stage: str,
        coordinates: NDArray[np.float64],
        axis: str,
        schedules: Mapping[str, PulseSchedule],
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
        )
        self.sweeps[stage] = sweep
        return sweep


def _peak_index(sweep: _Sweep, column: int, stage: str, *, dip: bool = False) -> int:
    """Require an interior peak distinguishable from both sides of the sweep."""
    signal = sweep.populations[:, column]
    score = -signal if dip else signal
    peak = int(np.argmax(score))
    if not 0 < peak < score.size - 1:
        raise _UnresolvedCalibration(f"{stage}: maximum is at the sweep boundary.")

    left = int(np.argmin(score[:peak]))
    right = peak + 1 + int(np.argmin(score[peak + 1 :]))
    errors = sweep.standard_error[:, column]
    for shoulder in (left, right):
        noise = np.hypot(errors[peak], errors[shoulder])
        if score[peak] - score[shoulder] <= max(2.0 * noise, 1e-8):
            raise _UnresolvedCalibration(f"{stage}: peak contrast is unresolved.")
    return peak


def _quadratic_center(sweep: _Sweep, index: int, column: int, stage: str) -> float:
    """Interpolate a population peak using up to five nearby measured samples."""
    x = sweep.x
    window = slice(max(index - 2, 0), index + 3)
    reference = x[index]
    dx = (x[window] - reference) * 1e3
    curvature, slope, offset = np.polyfit(dx, sweep.populations[window, column], 2)
    if curvature >= 0:
        raise _UnresolvedCalibration(f"{stage}: no downward curvature at the peak.")
    center = reference - slope / (2 * curvature) * 1e-3
    if not x[index - 1] < center < x[index + 1]:
        raise _UnresolvedCalibration(f"{stage}: fitted peak is outside its bracket.")
    fine = np.linspace(dx[0], dx[-1], 101)
    sweep.fit = (reference + fine * 1e-3, np.polyval((curvature, slope, offset), fine))
    return float(center)


def _decay_time(sweep: _Sweep, column: int, stage: str) -> float:
    """Fit the time constant of an increasing population with a free asymptote."""
    x = sweep.x
    population = sweep.populations[:, column]
    error = sweep.standard_error[:, column]
    if population[-1] - population[0] <= max(2 * np.hypot(error[0], error[-1]), 1e-8):
        raise _UnresolvedCalibration(f"{stage}: increase in population is unresolved.")
    try:
        parameters, covariance = curve_fit(
            func_exp_decay,
            x,
            1 - population,
            p0=(population[-1] - population[0], x[-1] / 3, 1 - population[-1]),
            bounds=((0, np.finfo(float).eps, 0), (1, np.inf, 1)),
        )
    except (RuntimeError, ValueError) as exc:
        raise _UnresolvedCalibration(
            f"{stage}: exponential fit did not converge."
        ) from exc
    tau = parameters[1]
    tau_variance = covariance[1, 1]
    if not 0 < tau <= x[-1] or not 0 <= tau_variance < tau**2:
        raise _UnresolvedCalibration(f"{stage}: fitted time constant is unresolved.")
    fine = np.linspace(x[0], x[-1], 201)
    excitation = np.asarray(func_exp_decay(fine, *parameters), dtype=np.float64)
    sweep.fit = (fine, 1.0 - excitation)
    return float(tau)


def _sweep_figures(
    sweeps: Mapping[str, _Sweep], groups: Mapping[str, Sequence[str]]
) -> dict[str, go.Figure]:
    """Build named figures for all measured stages, including failed fits."""
    figures = {}
    for group, stages in groups.items():
        measured = [key for key in stages if key in sweeps]
        if not measured:
            continue
        figure = make_subplots(rows=len(measured), cols=1, subplot_titles=measured)
        for row, key in enumerate(measured, start=1):
            sweep = sweeps[key]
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
                    go.Scatter(
                        x=sweep.fit[0], y=sweep.fit[1], mode="lines", name="Fit"
                    ),
                    row=row,
                    col=1,
                )
            figure.update_xaxes(title_text=sweep.axis, row=row, col=1)
            figure.update_yaxes(title_text="Population", row=row, col=1)
        figure.update_layout(template="plotly_white", height=330 * len(measured))
        figures[group] = figure
    return figures


def _update_reset_file(
    destination: Path, update: Callable[[], dict[str, object]]
) -> None:
    """Build a YAML document under a lock and publish it with atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _RESET_FILE_LOCK, ExitStack() as scope:
        if os.name == "posix":
            import fcntl

            # Serialize read/merge/replace across processes without a lock file.
            directory = os.open(destination.parent, os.O_RDONLY)
            scope.callback(os.close, directory)
            fcntl.flock(directory, fcntl.LOCK_EX)
        document = update()
        try:
            mode = stat.S_IMODE(destination.stat().st_mode)
        except FileNotFoundError:
            mode = None
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                yaml.safe_dump(document, stream, sort_keys=False)
            if mode is not None:
                temporary.chmod(mode)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
