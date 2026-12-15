"""Calibrate and save a single-tone g0e1 reset on QuEL-1 or QuEL-3."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qubex.backend.quel1 import Quel1BackendController
from qubex.backend.quel3 import Quel3BackendController
from qubex.backend.quel3.models import InstrumentSpec
from qubex.contrib.experiment._reset.calibration import (
    _DEFAULT_DECAY_FACTORS,
    _DEFAULT_N_SHOTS,
    _CalibrationAcquisition,
    _decay_factors,
    _decay_time,
    _grid,
    _peak_index,
    _positive,
    _quadratic_center,
    _Sweep,
    _sweep_figures,
    _UnresolvedCalibration,
)
from qubex.contrib.experiment._reset.quel3 import _validate_instrument
from qubex.contrib.experiment._reset.waveforms import (
    _build_drive_block,
    _grid_duration,
    _ResetTone,
)
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    GefPopulationCalibration,
)
from qubex.experiment import Experiment
from qubex.experiment.models.result import Result
from qubex.system import Target

from .configuration import _estimate_reset_frequency
from .parameters import (
    _load_or_create_reset_file,
    _reset_path,
    _ResetParameters,
    _save_reset_calibration,
)
from .pulses import (
    _calibrated_reset_tone,
    _configured_reset_target,
    _prepare_reset_target,
    _validate_gef_carriers,
    _validate_quel1_carrier,
)

_G0E1_COARSE_OFFSETS = tuple(x / 1000 for x in range(-50, 11, 6))
_G0E1_FINE_OFFSETS = tuple(x / 1000 for x in range(-5, 6))
_E_POPULATION = 1
_SWEEP_GROUPS = {
    "g0e1_frequency": ("g0e1_coarse", "g0e1_fine"),
    "g0e1_decay": ("g0e1_decay",),
}


def _sweep_offsets(
    tone: _ResetTone,
    resource: Target | InstrumentSpec,
    period: float,
    frequencies: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Check the requested RF frequencies and their sampled baseband offsets."""
    for frequency in frequencies:
        if isinstance(resource, InstrumentSpec):
            _validate_instrument(resource, resource.port_id, float(frequency))
        else:
            _validate_quel1_carrier(resource, float(frequency))
    offsets = frequencies - tone.carrier_ghz
    if np.any(np.abs(offsets) >= 0.5 / period):
        raise ValueError(f"{tone.label!r} sweep exceeds the sampled baseband.")
    return offsets


def _frequency_sweep(
    run: _CalibrationAcquisition,
    stage: str,
    tone: _ResetTone,
    resource: Target | InstrumentSpec,
    period: float,
    frequencies: NDArray[np.float64],
    duration: float,
) -> _Sweep:
    """Sweep the tone's baseband offset while retaining a single RF carrier."""
    try:
        offsets = _sweep_offsets(tone, resource, period, frequencies)
    except ValueError as exc:
        if stage == "g0e1_fine":
            raise _UnresolvedCalibration(f"{stage}: {exc}") from exc
        raise

    schedules = {
        str(index): _build_drive_block(
            (replace(tone, detuning_ghz=float(offset)),),
            drive=duration,
            ramp=run.ramp,
            wait=run.wait,
            sampling_period=run.period,
        )
        for index, offset in enumerate(offsets)
    }
    sweep = run.acquire(stage, frequencies, "Frequency (GHz)", schedules)
    sweep.drive_duration_ns = duration
    return sweep


def _measure_decay(
    run: _CalibrationAcquisition,
    tone: _ResetTone,
    fine_duration: float,
    factors: NDArray[np.float64],
) -> float:
    """Measure the growth of the e population at the selected carrier."""
    stage = "g0e1_decay"
    durations = run.decay_durations(fine_duration, factors, stage)
    schedules = {
        str(index): _build_drive_block(
            (tone,),
            drive=float(duration),
            ramp=run.ramp,
            wait=run.wait,
            sampling_period=run.period,
        )
        for index, duration in enumerate(durations)
    }
    sweep = run.acquire(stage, durations, "Drive duration (ns)", schedules)
    return _decay_time(sweep, _E_POPULATION, stage)


def calibrate_g0e1_reset(
    exp: Experiment,
    target: str,
    *,
    path: Path | str | None = None,
    g0e1_amplitude: float = 1.0,
    drive_duration_factor: float = 10.0,
    ramp_duration_ns: float = 16,
    wait_duration_ns: float = 256,
    g0e1_coarse_offsets_ghz: ArrayLike = _G0E1_COARSE_OFFSETS,
    g0e1_coarse_duration_ns: float = 512,
    g0e1_fine_offsets_ghz: ArrayLike = _G0E1_FINE_OFFSETS,
    g0e1_fine_target_population: float = 0.5,
    g0e1_fine_duration_bounds_ns: tuple[float, float] = (128, 2048),
    g0e1_decay_duration_factors: ArrayLike = _DEFAULT_DECAY_FACTORS,
    calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    shot_interval: float | None = None,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> Result:
    """
    Calibrate the g0e1 tone from the e population and save the reset settings.

    Parameters
    ----------
    exp, target : Experiment, str
        Connected experiment and active qubit with calibrated GE and EF diagnostic
        pulses. Use `configure_g0e1_reset()` on QuEL-1 or `configure()` on QuEL-3.
    path : Path | str | None, optional
        Output file. Defaults to `.calibration/<system_id>/g0e1_reset.yaml`.
    g0e1_amplitude : float, optional
        Fixed normalized drive amplitude in (0, 1]. Defaults to 1.
    drive_duration_factor : float, optional
        Saved drive duration in units of the fitted time constant. Defaults to 10.
    ramp_duration_ns, wait_duration_ns : float, optional
        Time of each ramp and the post-drive wait in ns.
    g0e1_coarse_offsets_ghz, g0e1_fine_offsets_ghz : array_like, optional
        Offsets from the configured or estimated carrier and from the coarse peak.
        Fine offsets default to ±5 MHz in 1 MHz steps.
    g0e1_coarse_duration_ns : float, optional
        Coarse pulse duration in ns, including both ramps.
    g0e1_fine_target_population, g0e1_fine_duration_bounds_ns : float, tuple, optional
        Target transfer fraction above the coarse background and bounds on the
        fine pulse duration in ns.
    g0e1_decay_duration_factors : array_like, optional
        Multipliers of the fine duration. Zero measures a drive-off reference
        with the same post-drive wait. The fit uses at least four distinct
        positive durations on the sample grid.
    calibration : Mapping[str, GefPopulationCalibration] | None, optional
        Reusable GEF calibration keyed by qubit. When omitted, calibrate once.
    n_shots, calibration_n_shots : int, optional
        Shots per measurement configuration and per calibration configuration.
    shot_interval : float | None, optional
        Shot interval in ns. Defaults to the configured measurement interval.
    enable_tqdm, plot : bool, optional
        Control acquisition progress and figure display.

    Returns
    -------
    Result
        Acquired GEF sweeps, figures, success status, and reusable GEF calibration.
        On success, includes the fitted `tau_ge_ns`, saved parameters, and path.
        An unresolved stage returns the measured data and its failure reason.

    Notes
    -----
    The diagnostic starts in g and applies the single tone followed by a wait.
    QuEL-1 applies each RF offset in the waveform at the configured carrier.
    Use `evaluate_g0e1_reset()` to assess the full reset with the final GE inversion.
    Acquisition runs with automatic reset off. QuEL-3 may deploy the reset alias.
    """
    amplitude = _positive("g0e1_amplitude", g0e1_amplitude)
    if amplitude > 1:
        raise ValueError("g0e1_amplitude must be at most one.")
    drive_factor = _positive("drive_duration_factor", drive_duration_factor)
    fine_target = _positive("g0e1_fine_target_population", g0e1_fine_target_population)
    if fine_target >= 1:
        raise ValueError("g0e1_fine_target_population must be between zero and one.")
    coarse_offsets = _grid("g0e1_coarse_offsets_ghz", g0e1_coarse_offsets_ghz)
    fine_offsets = _grid("g0e1_fine_offsets_ghz", g0e1_fine_offsets_ghz, 5)
    bounds = _grid("g0e1_fine_duration_bounds_ns", g0e1_fine_duration_bounds_ns, 2)
    if bounds.size != 2 or bounds[0] <= 0:
        raise ValueError("Fine duration bounds must contain two positive values.")
    factors = _decay_factors("g0e1_decay_duration_factors", g0e1_decay_duration_factors)

    backend, ge, reset_label = _configured_reset_target(exp, target)
    ef_label = _validate_gef_carriers(exp, target)
    system_id = exp.config_loader.system_id
    destination = _reset_path(system_id, path).resolve()
    _load_or_create_reset_file(destination, system_id)
    run = _CalibrationAcquisition(
        exp,
        target,
        sampling_period=exp.measurement.sampling_period,
        ramp_duration_ns=ramp_duration_ns,
        wait_duration_ns=wait_duration_ns,
        calibration=calibration,
        n_shots=n_shots,
        calibration_n_shots=calibration_n_shots,
        shot_interval=shot_interval,
        enable_tqdm=enable_tqdm,
    )
    coarse_duration = _grid_duration(
        "g0e1_coarse_duration_ns",
        _positive("g0e1_coarse_duration_ns", g0e1_coarse_duration_ns),
        run.period,
    )
    if coarse_duration < 2 * run.ramp:
        raise ValueError("g0e1_coarse_duration_ns must allow for both ramps.")
    lower, upper = run.fine_duration_bounds(bounds)

    system = exp.experiment_system
    registered = system.gen_targets.get(reset_label)
    if registered is None and isinstance(backend, Quel1BackendController):
        raise ValueError(
            f"No configured g0e1 channel for {target!r}. Run configure_g0e1_reset first."
        )
    seed = (
        registered.frequency
        if registered is not None
        else _estimate_reset_frequency(system, target)
    )
    tone = _ResetTone(reset_label, _positive("g0e1 seed frequency", seed), amplitude)
    # Check diagnostic pulse availability before deploying a missing alias.
    exp.pulse.x180(ge.label)
    exp.pulse.x180(ef_label)
    resource = _prepare_reset_target(exp, backend, ge, reset_label, tone.carrier_ghz)
    period = run.period
    if isinstance(backend, Quel3BackendController):
        period = max(
            period, backend.instrument_sampling_periods_fs.get(reset_label, 0) * 1e-6
        )

    stage = "g0e1_coarse"
    coarse = _frequency_sweep(
        run,
        stage,
        tone,
        resource,
        period,
        tone.carrier_ghz + coarse_offsets,
        coarse_duration,
    )
    data: dict[str, object] = {"target": target, "sweeps": run.sweeps}
    try:
        peak = _peak_index(coarse, _E_POPULATION, stage)
        excited = coarse.populations[:, _E_POPULATION]
        baseline = float(excited.min())
        # Estimate the duration for the requested transfer fraction above the background.
        transferred = (excited[peak] - baseline) / (1 - baseline)
        epsilon = np.finfo(float).eps
        estimate = (
            coarse_duration
            * math.log1p(-fine_target)
            / math.log1p(-float(np.clip(transferred, epsilon, 1 - epsilon)))
        )
        duration = run.duration(float(np.clip(estimate, lower, upper)))
        stage = "g0e1_fine"
        fine = _frequency_sweep(
            run, stage, tone, resource, period, coarse.x[peak] + fine_offsets, duration
        )
        peak = _peak_index(fine, _E_POPULATION, stage)
        frequency = _quadratic_center(fine, peak, _E_POPULATION, stage)
        data["g0e1_frequency_ghz"] = frequency
        stage = "g0e1_decay"
        decay_tone = _calibrated_reset_tone(
            exp, backend, reset_label, frequency, amplitude, period
        )
        tau = _measure_decay(run, decay_tone, duration, factors)
    except _UnresolvedCalibration as exc:
        data.update(success=False, failed_stage=stage, message=str(exc))
    else:
        parameters = _ResetParameters(
            g0e1_frequency_ghz=frequency,
            g0e1_amplitude=amplitude,
            drive_duration_ns=run.duration(drive_factor * tau),
            ramp_duration_ns=run.ramp,
            wait_duration_ns=run.wait,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
        saved_parameters = _save_reset_calibration(
            destination, system_id, target, parameters
        )
        data.update(
            success=True,
            failed_stage=None,
            message=None,
            tau_ge_ns=tau,
            path=destination,
            reset_parameters=saved_parameters,
        )

    data["calibration"] = run.calibration
    figures = _sweep_figures(run.sweeps, _SWEEP_GROUPS)
    if plot:
        for figure in figures.values():
            figure.show()
    return Result(data=data, figure=figures.get("g0e1_frequency"), figures=figures)
