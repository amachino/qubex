"""Calibrate and save a single-tone g0e1 reset on QuEL-1 or QuEL-3."""

from __future__ import annotations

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
    _DEFAULT_N_SHOTS,
    _MIN_FINE_FIT_POINTS,
    _CalibrationAcquisition,
    _decay_factors,
    _fine_peak_frequency,
    _grid,
    _peak_index,
    _positive,
    _resolve_drive_amplitude,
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

_DEFAULT_GE_RABI_FREQUENCY_GHZ = 1.0
_G0E1_COARSE_OFFSETS = tuple(mhz / 1000 for mhz in range(-75, 16, 6))
_G0E1_FINE_OFFSETS = tuple(step * 0.0015 for step in range(-6, 7))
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
    return run.acquire(
        stage,
        frequencies,
        "Frequency (GHz)",
        schedules,
        tones=(tone,),
        drive_duration_ns=duration,
    )


def _measure_decay(
    run: _CalibrationAcquisition,
    tone: _ResetTone,
    fine_duration: float,
    factors: NDArray[np.float64] | None,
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
    sweep = run.acquire(
        stage, durations, "Drive duration (ns)", schedules, tones=(tone,)
    )
    return run.decay_time(sweep, _E_POPULATION, stage)


def calibrate_g0e1_reset(
    exp: Experiment,
    target: str,
    *,
    path: Path | str | None = None,
    g0e1_coarse_center_frequency: float | None = None,
    g0e1_amplitude: float | None = None,
    target_ge_equivalent_rabi_frequency: float | None = None,
    drive_duration_factor: float = 10.0,
    ramp_duration: float = 16,
    wait_duration: float = 256,
    g0e1_coarse_offsets: ArrayLike = _G0E1_COARSE_OFFSETS,
    g0e1_coarse_duration: float = 256,
    g0e1_fine_offsets: ArrayLike = _G0E1_FINE_OFFSETS,
    g0e1_fine_target_transfer_fraction: float = 0.5,
    g0e1_decay_duration_factors: ArrayLike | None = None,
    gef_calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    gef_calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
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
    g0e1_coarse_center_frequency : float or None
        Absolute center of the coarse g0e1 sweep in GHz. Defaults to the
        estimate from the configured GE and resonator frequencies. On QuEL-1,
        the requested sweep must fit the configured channel.
    g0e1_amplitude : float or None
        Normalized drive amplitude in (0, 1]. Defaults to None, which uses
        the GE-equivalent target Rabi frequency.
    target_ge_equivalent_rabi_frequency : float or None
        Target GE Rabi frequency in GHz for converting to the g0e1 amplitude
        using the stored GE Rabi calibration. Defaults to 1.0 GHz when neither
        drive option is given. The converted amplitude is capped at 1.0.
        Specify at most one drive option.
    drive_duration_factor : float
        Effective drive time of the saved reset in units of the fitted time
        constant. Defaults to 10.0. The saved pulse length includes the ramp
        correction.
    ramp_duration, wait_duration : float
        Duration of each ramp and of the post-drive wait, in ns. Defaults to
        16 ns and 256 ns, respectively.
    g0e1_coarse_offsets, g0e1_fine_offsets : array_like
        Offsets in GHz relative to the coarse center and the coarse peak,
        respectively. Default sweeps span -75 to +15 MHz in 6 MHz steps
        (coarse) and ±9 MHz in 1.5 MHz steps (fine).
        The fine fit uses the contiguous region around the e-population peak
        at or above 80% of its value. If this region has fewer than five samples,
        use a five-sample window around the peak. If the fit has no maximum
        inside its window or the peak contrast is unresolved, use the measured
        frequency with the largest e population.
    g0e1_coarse_duration : float
        Coarse drive duration in ns including both ramps. Defaults to 256 ns.
    g0e1_fine_target_transfer_fraction : float
        Fraction of the population outside e at the coarse background that
        should transfer to e. Defaults to 0.5. The fine duration is at least
        two ramps and at most 2048 ns on the sampling grid. Estimates above
        that limit are logged and capped.
    g0e1_decay_duration_factors : array_like or None
        Multipliers of the fine drive duration. Defaults to
        (0, 0.25, 0.5, 1, 2, 4). Zero measures a drive-off reference with the
        same post-drive wait. The fit requires four distinct positive durations
        on the sampling grid. The default sweep adds a point at three times
        the fine duration if needed. An unresolved fit uses a bounded estimate
        from the final measured population.
    gef_calibration : Mapping[str, GefPopulationCalibration] or None
        GEF population estimation calibration keyed by qubit. Defaults to
        None, which acquires the calibration.
    n_shots, gef_calibration_n_shots : int
        Shots per sweep point and per GEF calibration configuration.
        Defaults to 2048 and 8192, respectively.
    shot_interval : float or None
        Shot interval in ns. Defaults to the configured measurement interval.
    enable_tqdm : bool
        Show acquisition progress. Defaults to True.
    plot : bool
        Display each completed stage with any available fit. Defaults to True.

    Returns
    -------
    Result
        Acquired GEF sweeps, figures, success status, and reusable GEF calibration.
        Each fine or decay sweep records the adopted estimate in its `selection` attribute.
        On success, includes the fitted `tau_ge_ns`, saved parameters, and path.
        An unresolved stage returns the measured data and its failure reason.

    Notes
    -----
    The diagnostic starts in g and applies the single tone followed by a wait.
    QuEL-1 applies each RF offset in the waveform at the configured carrier.
    Use `evaluate_g0e1_reset()` to assess the full reset with the final GE inversion.
    Acquisition runs with automatic reset off. QuEL-3 may deploy the reset alias.
    """
    drive_factor = _positive("drive_duration_factor", drive_duration_factor)
    fine_target = _positive(
        "g0e1_fine_target_transfer_fraction", g0e1_fine_target_transfer_fraction
    )
    if fine_target >= 1:
        raise ValueError(
            "g0e1_fine_target_transfer_fraction must be between zero and one."
        )
    coarse_offsets = _grid("g0e1_coarse_offsets", g0e1_coarse_offsets)
    fine_offsets = _grid("g0e1_fine_offsets", g0e1_fine_offsets, _MIN_FINE_FIT_POINTS)
    factors = _decay_factors("g0e1_decay_duration_factors", g0e1_decay_duration_factors)

    backend, ge, reset_label = _configured_reset_target(exp, target)
    system = exp.experiment_system
    registered = None
    if isinstance(backend, Quel1BackendController):
        registered = system.gen_targets.get(reset_label)
        if registered is None:
            raise ValueError(
                f"No configured g0e1 channel for {target!r}. Run configure_g0e1_reset first."
            )
    ef_label = _validate_gef_carriers(exp, target)
    amplitude = _resolve_drive_amplitude(
        exp,
        target,
        amplitude_name="g0e1_amplitude",
        amplitude=g0e1_amplitude,
        target_ge_equivalent_rabi_frequency=target_ge_equivalent_rabi_frequency,
        default_ge_rabi_frequency_ghz=_DEFAULT_GE_RABI_FREQUENCY_GHZ,
        automatic_limit=1.0,
    )
    if amplitude > 1:
        raise ValueError("g0e1_amplitude must be at most one.")
    system_id = exp.config_loader.system_id
    destination = _reset_path(system_id, path).resolve()
    _load_or_create_reset_file(destination, system_id)
    run = _CalibrationAcquisition(
        exp,
        target,
        sampling_period=exp.measurement.sampling_period,
        ramp_duration_ns=ramp_duration,
        rate_power=4,
        wait_duration_ns=wait_duration,
        calibration=gef_calibration,
        n_shots=n_shots,
        calibration_n_shots=gef_calibration_n_shots,
        shot_interval=shot_interval,
        enable_tqdm=enable_tqdm,
        plot=plot,
    )
    coarse_duration = _grid_duration(
        "g0e1_coarse_duration",
        _positive("g0e1_coarse_duration", g0e1_coarse_duration),
        run.period,
    )
    if coarse_duration < 2 * run.ramp:
        raise ValueError("g0e1_coarse_duration must allow for both ramps.")
    fine_duration_limit = run.fine_duration_limit()

    reference = _positive(
        "g0e1_coarse_center_frequency",
        _estimate_reset_frequency(system, target)
        if g0e1_coarse_center_frequency is None
        else g0e1_coarse_center_frequency,
    )
    carrier = reference if registered is None else registered.frequency
    tone = _ResetTone(reset_label, carrier, amplitude)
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
    with run.show_stage(stage):
        coarse = _frequency_sweep(
            run,
            stage,
            tone,
            resource,
            period,
            reference + coarse_offsets,
            coarse_duration,
        )
    data: dict[str, object] = {"target": target, "sweeps": run.sweeps}
    try:
        peak = _peak_index(coarse, _E_POPULATION, stage)
        excited = coarse.populations[:, _E_POPULATION]
        baseline = float(excited.min())
        # Estimate the duration for the requested transfer fraction above the background.
        transferred = (excited[peak] - baseline) / (1 - baseline)
        duration = run.estimate_fine_duration(
            coarse_duration,
            transferred,
            fine_target,
            limit=fine_duration_limit,
            tone_name="g0e1",
        )
        stage = "g0e1_fine"
        with run.show_stage(stage):
            fine = _frequency_sweep(
                run,
                stage,
                tone,
                resource,
                period,
                coarse.x[peak] + fine_offsets,
                duration,
            )
            frequency = _fine_peak_frequency(fine, _E_POPULATION, stage)
        data["g0e1_frequency_ghz"] = frequency
        stage = "g0e1_decay"
        decay_tone = _calibrated_reset_tone(
            exp, backend, reset_label, frequency, amplitude, period
        )
        with run.show_stage(stage):
            tau = _measure_decay(run, decay_tone, duration, factors)
    except _UnresolvedCalibration as exc:
        data.update(success=False, failed_stage=stage, message=str(exc))
    else:
        parameters = _ResetParameters(
            g0e1_frequency_ghz=frequency,
            g0e1_amplitude=amplitude,
            drive_duration_ns=run.duration_for_effective_time(drive_factor * tau),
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
    return Result(data=data, figure=figures.get("g0e1_frequency"), figures=figures)
