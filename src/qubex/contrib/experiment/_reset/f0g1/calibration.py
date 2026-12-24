"""Calibrate a two-tone f0g1 reset on a configured QuEL-3 experiment."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import curve_fit

from qubex.contrib.experiment._reset.calibration import (
    _DEFAULT_N_SHOTS,
    _MIN_FINE_FIT_POINTS,
    _CalibrationAcquisition,
    _decay_factors,
    _fine_peak_frequency,
    _grid,
    _measured_peak_frequency,
    _peak_index,
    _positive,
    _resolve_drive_amplitude,
    _Sweep,
    _sweep_figures,
    _UnresolvedCalibration,
)
from qubex.contrib.experiment._reset.quel3 import (
    _prepare_reset_targets,
    _validate_instrument,
)
from qubex.contrib.experiment._reset.waveforms import (
    _append_reset,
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

from .parameters import (
    _load_or_create_reset_file,
    _reset_path,
    _ResetParameters,
    _save_reset_calibration,
)
from .pulses import (
    _configured_backend,
    _preparations,
    _validate_diagnostic_carriers,
)

_DEFAULT_GE_RABI_FREQUENCY_GHZ = 1.0
_DEFAULT_F0G1_COARSE_DURATION_NS = 256
_DEFAULT_WAIT_DURATION_NS = 128
_F0G1_COARSE_OFFSETS = tuple(x / 1000 for x in range(-60, 61, 6))
_F0G1_FINE_OFFSETS = tuple(x * 1.5 / 1000 for x in range(-4, 5))
_EF_COARSE_OFFSETS = tuple(x / 1000 for x in range(-48, 13, 4))
_SWEEP_GROUPS = {
    "f0g1_frequency": ("f0g1_coarse", "f0g1_fine"),
    "f0g1_decay": ("f0g1_decay",),
    "ef_frequency": ("ef_coarse", "ef_fine"),
}


@dataclass(frozen=True)
class F0G1DriveCalibration:
    """Keep the single-tone measurements and settings needed to resume at ef."""

    system_id: str
    target: str
    amplitude: float
    frequency_ghz: float | None
    tau_fg_ns: float | None
    ramp_duration_ns: float
    wait_duration_ns: float
    calibration: Mapping[str, GefPopulationCalibration] | None
    sweeps: dict[str, _Sweep]
    figures: dict[str, go.Figure]
    failed_stage: str | None = None
    message: str | None = None

    @property
    def success(self) -> bool:
        """Report whether both the frequency and time constant were resolved."""
        return self.frequency_ghz is not None and self.tau_fg_ns is not None


class _CalibrationRun(_CalibrationAcquisition):
    """Construct and validate the f0g1 and EF calibration pulses."""

    def __init__(
        self,
        exp: Experiment,
        target: str,
        *,
        ramp_duration_ns: float,
        wait_duration_ns: float,
        calibration: Mapping[str, GefPopulationCalibration] | None,
        n_shots: int,
        calibration_n_shots: int,
        shot_interval: float | None,
        enable_tqdm: bool,
        plot: bool,
    ) -> None:
        self.backend = _configured_backend(exp, target)
        super().__init__(
            exp,
            target,
            sampling_period=exp.ctx.measurement.sampling_period,
            ramp_duration_ns=ramp_duration_ns,
            rate_power=2,
            wait_duration_ns=wait_duration_ns,
            calibration=calibration,
            n_shots=n_shots,
            calibration_n_shots=calibration_n_shots,
            shot_interval=shot_interval,
            enable_tqdm=enable_tqdm,
            plot=plot,
        )
        self.preparations = _preparations(exp, target)
        self.stage = ""

    def frequency_sweep(
        self,
        stage: str,
        state: str,
        fixed: tuple[_ResetTone, ...],
        swept: _ResetTone,
        frequencies: NDArray[np.float64],
        duration: float,
    ) -> _Sweep:
        """Sweep the last tone in baseband while keeping its carrier fixed."""
        return self.measure(
            stage,
            state,
            frequencies,
            "Frequency (GHz)",
            [
                (
                    duration,
                    (*fixed, replace(swept, detuning_ghz=float(f - swept.carrier_ghz))),
                )
                for f in frequencies
            ],
        )

    def measure(
        self,
        stage: str,
        state: str,
        coordinates: NDArray[np.float64],
        axis: str,
        points: Sequence[tuple[float, tuple[_ResetTone, ...]]],
    ) -> _Sweep:
        """Validate sweep frequencies before acquiring one batch of prepared shots."""
        self.stage = stage
        try:
            self._validate_sweep_band(points)
        except ValueError as exc:
            if stage in ("f0g1_fine", "ef_fine", "ef_refinement"):
                raise _UnresolvedCalibration(f"{stage}: {exc}") from exc
            raise

        schedules = {
            str(index): _append_reset(
                self.preparations[state],
                _build_drive_block(
                    tones,
                    drive=duration,
                    ramp=self.ramp,
                    wait=self.wait,
                    sampling_period=self.period,
                ),
            )
            for index, (duration, tones) in enumerate(points)
        }
        first_duration, first_tones = points[0]
        is_fixed_duration = all(duration == first_duration for duration, _ in points)
        return self.acquire(
            stage,
            coordinates,
            axis,
            schedules,
            tones=first_tones,
            drive_duration_ns=first_duration if is_fixed_duration else None,
        )

    def _validate_sweep_band(
        self, points: Sequence[tuple[float, tuple[_ResetTone, ...]]]
    ) -> None:
        """Check RF frequencies and baseband offsets against the deployed instruments."""
        carriers = {tone.label: tone.carrier_ghz for tone in points[0][1]}
        instruments = _prepare_reset_targets(
            self.exp, self.backend, self.target, carriers
        )
        instrument_periods = self.backend.instrument_sampling_periods_fs
        periods = {
            label: max(self.period, instrument_periods.get(label, 0) * 1e-6)
            for label in instruments
        }
        for _, tones in points:
            for tone in tones:
                spec = instruments[tone.label]
                _validate_instrument(
                    spec, spec.port_id, tone.carrier_ghz + tone.detuning_ghz
                )
                if abs(tone.detuning_ghz) >= 0.5 / periods[tone.label]:
                    raise ValueError(
                        f"{tone.label!r} sweep exceeds the sampled baseband."
                    )


def _find_f0g1_frequency(
    run: _CalibrationRun,
    tone: _ResetTone,
    coarse_offsets: NDArray[np.float64],
    fine_offsets: NDArray[np.float64],
    coarse_duration: float,
    target_population: float,
    fine_duration_limit: float,
) -> tuple[float, float]:
    """Resolve the single-tone frequency with a contrast-adjusted fine sweep."""
    stage = "f0g1_coarse"
    with run.show_stage(stage):
        coarse = run.frequency_sweep(
            stage, "f", (), tone, tone.carrier_ghz + coarse_offsets, coarse_duration
        )
    peak = _peak_index(coarse, 0, stage)
    ground = float(coarse.populations[peak, 0])
    duration = run.estimate_fine_duration(
        coarse_duration,
        ground,
        target_population,
        limit=fine_duration_limit,
        tone_name="f0g1",
    )
    stage = "f0g1_fine"
    with run.show_stage(stage):
        fine = run.frequency_sweep(
            stage, "f", (), tone, coarse.x[peak] + fine_offsets, duration
        )
        frequency = _fine_peak_frequency(fine, 0, stage)
    return frequency, duration


def _measure_f0g1_decay(
    run: _CalibrationRun,
    tone: _ResetTone,
    duration: float,
    factors: NDArray[np.float64] | None,
) -> float:
    """Resolve the population time constant at the selected f0g1 frequency."""
    stage = "f0g1_decay"
    run.stage = stage
    with run.show_stage(stage):
        durations = run.decay_durations(duration, factors, stage)
        sweep = run.measure(
            stage,
            "f",
            durations,
            "Drive duration (ns)",
            [(float(time), (tone,)) for time in durations],
        )
        return run.decay_time(sweep, 0, stage)


def calibrate_f0g1_drive(
    exp: Experiment,
    target: str,
    *,
    f0g1_amplitude: float | None = None,
    target_ge_equivalent_rabi_frequency: float | None = None,
    f0g1_coarse_center_frequency: float | None = None,
    ramp_duration: float = 16,
    wait_duration: float = _DEFAULT_WAIT_DURATION_NS,
    f0g1_coarse_offsets: ArrayLike = _F0G1_COARSE_OFFSETS,
    f0g1_coarse_duration: float = _DEFAULT_F0G1_COARSE_DURATION_NS,
    f0g1_fine_offsets: ArrayLike = _F0G1_FINE_OFFSETS,
    f0g1_fine_target_population: float = 0.5,
    f0g1_decay_duration_factors: ArrayLike | None = None,
    gef_calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    gef_calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    shot_interval: float | None = None,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> F0G1DriveCalibration:
    """
    Calibrate the f0g1-only frequency and decay in a configured QuEL-3 session.

    Parameters
    ----------
    exp, target : Experiment, str
        Connected and configured experiment and active qubit label.
    f0g1_amplitude : float or None
        Normalized drive amplitude in (0, 1). Defaults to None, which uses
        the GE-equivalent target Rabi frequency.
    target_ge_equivalent_rabi_frequency : float or None
        Target GE Rabi frequency in GHz for converting to the f0g1 amplitude
        using the stored GE Rabi calibration. Defaults to 1.0 GHz when neither
        drive option is given. The converted amplitude is capped at 0.95 to
        leave room for the EF tone. Specify at most one drive option.
    f0g1_coarse_center_frequency : float or None
        Absolute center of the coarse f0g1 sweep in GHz. Defaults to the
        configured GE plus EF frequencies minus the configured readout frequency.
    ramp_duration, wait_duration : float
        Duration of each ramp and of the post-drive wait, in ns. Defaults to
        16 ns and 128 ns, respectively.
    f0g1_coarse_offsets, f0g1_fine_offsets : array_like
        Offsets in GHz relative to the coarse center and the coarse peak,
        respectively. Default sweeps span ±60 MHz in 6 MHz steps (coarse)
        and ±6 MHz in 1.5 MHz steps (fine).
        The fine fit uses the contiguous region around the ground population peak
        at or above 80% of its value. If this region has fewer than five samples,
        use a five-sample window around the peak. If the fit has no maximum
        inside its window or the peak contrast is unresolved, use the measured
        frequency with the largest ground population.
    f0g1_coarse_duration : float
        Coarse drive duration in ns including the ramps. Defaults to 256 ns.
    f0g1_fine_target_population : float
        Target ground population used to estimate the fine drive duration.
        Defaults to 0.5. The duration is at least two ramps and at most 2048 ns
        on the sampling grid. Estimates above that limit are logged and capped.
    f0g1_decay_duration_factors : array_like or None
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
    F0G1DriveCalibration
        Single-tone settings, decay time in ns, and all acquired sweeps and figures.
        An unresolved stage includes its reason and any measured data.

    Notes
    -----
    May deploy a reset-tone alias and acquire a GEF calibration. Acquires
    shots with automatic reset temporarily off. Temporary frequency overrides
    on the f0g1, GE, EF, or readout channels raise an error.
    """
    if _positive("f0g1_fine_target_population", f0g1_fine_target_population) >= 1:
        raise ValueError("f0g1_fine_target_population must be between zero and one.")
    coarse_offsets = _grid("f0g1_coarse_offsets", f0g1_coarse_offsets)
    fine_offsets = _grid("f0g1_fine_offsets", f0g1_fine_offsets, _MIN_FINE_FIT_POINTS)
    factors = _decay_factors("f0g1_decay_duration_factors", f0g1_decay_duration_factors)

    _validate_diagnostic_carriers(exp, [target], extra_channels=(f"{target}-f0g1",))
    run = _CalibrationRun(
        exp,
        target,
        ramp_duration_ns=ramp_duration,
        wait_duration_ns=wait_duration,
        calibration=gef_calibration,
        n_shots=n_shots,
        calibration_n_shots=gef_calibration_n_shots,
        shot_interval=shot_interval,
        enable_tqdm=enable_tqdm,
        plot=plot,
    )
    amplitude = _resolve_drive_amplitude(
        exp,
        target,
        amplitude_name="f0g1_amplitude",
        amplitude=f0g1_amplitude,
        target_ge_equivalent_rabi_frequency=target_ge_equivalent_rabi_frequency,
        default_ge_rabi_frequency_ghz=_DEFAULT_GE_RABI_FREQUENCY_GHZ,
        automatic_limit=0.95,
    )
    if amplitude >= 1:
        raise ValueError("f0g1_amplitude must leave room for the ef reset tone.")
    coarse_duration = _grid_duration(
        "f0g1_coarse_duration",
        _positive("f0g1_coarse_duration", f0g1_coarse_duration),
        run.period,
    )
    if coarse_duration < 2 * run.ramp:
        raise ValueError("f0g1_coarse_duration must allow for both ramps.")
    fine_duration_limit = run.fine_duration_limit()
    reference = f0g1_coarse_center_frequency
    if reference is None:
        ge = exp.targets[exp.ctx.resolve_ge_label(target)].frequency
        ef = exp.targets[exp.ctx.resolve_ef_label(target)].frequency
        readout = exp.targets[exp.ctx.resolve_read_label(target)].frequency
        reference = (
            _positive("ge frequency", ge)
            + _positive("ef frequency", ef)
            - _positive("readout frequency", readout)
        )
    tone = _ResetTone(
        f"{target}-f0g1",
        _positive("f0g1_coarse_center_frequency", reference),
        amplitude,
    )
    frequency = tau = None
    failed_stage = message = None
    try:
        frequency, duration = _find_f0g1_frequency(
            run,
            tone,
            coarse_offsets,
            fine_offsets,
            coarse_duration,
            f0g1_fine_target_population,
            fine_duration_limit,
        )
        tau = _measure_f0g1_decay(
            run, replace(tone, carrier_ghz=frequency), duration, factors
        )
    except _UnresolvedCalibration as exc:
        failed_stage, message = run.stage, str(exc)

    figures = _sweep_figures(run.sweeps, _SWEEP_GROUPS)
    return F0G1DriveCalibration(
        exp.config_loader.system_id,
        target,
        amplitude,
        frequency,
        tau,
        run.ramp,
        run.wait,
        run.calibration,
        run.sweeps,
        figures,
        failed_stage,
        message,
    )


def _join_sweeps(first: _Sweep, second: _Sweep) -> _Sweep:
    """Combine a frequency sweep and its additional points in frequency order."""
    x = np.r_[first.x, second.x]
    order = np.argsort(x)
    return replace(
        first,
        x=x[order],
        populations=np.concatenate((first.populations, second.populations))[order],
        standard_error=np.concatenate((first.standard_error, second.standard_error))[
            order
        ],
        fit=None,
        selection=None,
    )


def _gaussian(
    x: NDArray[np.float64], baseline: float, height: float, center: float, width: float
) -> NDArray[np.float64]:
    """Evaluate a positive Gaussian peak above a constant background."""
    return baseline + height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _gaussian_center(sweep: _Sweep, index: int, *, fine_spacing_ghz: float) -> float:
    """Fit the EF peak with a center tolerance of one original fine-grid step."""
    reference = sweep.x[index]
    dx = (sweep.x - reference) * 1e3
    y = sweep.populations[:, 0]
    baseline = float(np.min(y))
    span = float(np.ptp(dx))
    minimum_width = float(np.min(np.diff(dx))) / 2
    try:
        params, _ = curve_fit(
            _gaussian,
            dx,
            y,
            p0=(baseline, float(y[index] - baseline), 0, span / 8),
            bounds=((0, 0, dx[0], minimum_width), (1, 1, dx[-1], span)),
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise _UnresolvedCalibration("ef_fine: Gaussian fit did not converge.") from exc
    center = params[2]
    if not dx[0] < center < dx[-1] or abs(center) * 1e-3 > fine_spacing_ghz:
        raise _UnresolvedCalibration("ef_fine: fitted peak center is unresolved.")
    fine = np.linspace(dx[0], dx[-1], 201)
    sweep.fit = (reference + fine * 1e-3, _gaussian(fine, *params))
    return float(reference + center * 1e-3)


def _calibrate_ef_tone(
    run: _CalibrationRun,
    f0g1: _ResetTone,
    ef: _ResetTone,
    amplitudes: dict[str, float],
    coarse_offsets: NDArray[np.float64],
    fine_offsets: NDArray[np.float64],
    refine_ef_frequency: bool,
    coarse_duration: float,
    fine_duration: float,
) -> float:
    """Find ef with a coarse probe followed by the production two-tone pulse."""
    stage = "ef_coarse"
    with run.show_stage(stage):
        coarse = run.frequency_sweep(
            stage,
            "e",
            (f0g1,),
            replace(ef, amplitude=amplitudes["coarse_applied"]),
            ef.carrier_ghz + coarse_offsets,
            coarse_duration,
        )
    candidate = coarse.x[_peak_index(coarse, 1, stage, dip=True)]
    stage = "ef_fine"
    with run.show_stage(stage):
        fine = run.frequency_sweep(
            stage, "e", (f0g1,), ef, candidate + fine_offsets, fine_duration
        )
        try:
            peak = _peak_index(fine, 0, stage)
        except _UnresolvedCalibration as exc:
            return _measured_peak_frequency(fine, 0, str(exc))
        fine_spacing_ghz = float(np.median(np.diff(fine_offsets)))
        added = None
        if refine_ef_frequency:
            extra = fine.x[peak] + fine_spacing_ghz * np.array([-1.5, -0.5, 0.5, 1.5])
            extra = extra[(extra > fine.x[0]) & (extra < fine.x[-1])]
            extra = extra[
                ~np.any(np.isclose(extra[:, None], fine.x, atol=1e-12, rtol=0), axis=1)
            ]
            if extra.size:
                added = run.frequency_sweep(
                    "ef_refinement", "e", (f0g1,), ef, extra, fine_duration
                )
                fine = run.sweeps[stage] = _join_sweeps(fine, added)
        try:
            if added is not None:
                peak = _peak_index(fine, 0, stage)
            frequency = _gaussian_center(fine, peak, fine_spacing_ghz=fine_spacing_ghz)
        except _UnresolvedCalibration as exc:
            return _measured_peak_frequency(fine, 0, str(exc))
        return fine.select(frequency, "fit")


def calibrate_f0g1_reset(
    exp: Experiment,
    target: str,
    *,
    path: Path | str | None = None,
    f0g1_drive_calibration: F0G1DriveCalibration | None = None,
    f0g1_amplitude: float | None = None,
    target_ge_equivalent_rabi_frequency: float | None = None,
    f0g1_coarse_center_frequency: float | None = None,
    drive_duration_factor: float = 20.0,
    ramp_duration: float = 16,
    wait_duration: float = _DEFAULT_WAIT_DURATION_NS,
    f0g1_coarse_offsets: ArrayLike = _F0G1_COARSE_OFFSETS,
    f0g1_coarse_duration: float = _DEFAULT_F0G1_COARSE_DURATION_NS,
    f0g1_fine_offsets: ArrayLike = _F0G1_FINE_OFFSETS,
    f0g1_fine_target_population: float = 0.5,
    f0g1_decay_duration_factors: ArrayLike | None = None,
    ef_reset_rabi_scale: float = 2.0,
    ef_coarse_rabi_frequency: float = 0.004,
    ef_coarse_offsets: ArrayLike = _EF_COARSE_OFFSETS,
    ef_coarse_duration_factor: float = 5.0,
    ef_fine_offsets: ArrayLike | None = None,
    ef_fine_duration_factor: float = 5.0,
    refine_ef_frequency: bool = True,
    gef_calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    gef_calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    shot_interval: float | None = None,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> Result:
    """
    Calibrate a two-tone reset and save the settings after both stages succeed.

    Parameters
    ----------
    exp, target : Experiment, str
        Connected and configured experiment and active qubit label.
    path : Path | str | None
        Output file. Defaults to `.calibration/<system_id>/f0g1_reset.yaml`.
    f0g1_drive_calibration : F0G1DriveCalibration or None
        Successful single-tone result from `calibrate_f0g1_drive()` for the
        same system and qubit. Uses its f0g1 frequency, amplitude, time constant
        and timings to start directly at EF calibration. Defaults to None,
        which performs both calibrations.
    f0g1_amplitude : float or None
        Normalized f0g1 amplitude in (0, 1). Defaults to None, which uses
        the GE-equivalent target Rabi frequency.
    target_ge_equivalent_rabi_frequency : float or None
        Target GE Rabi frequency in GHz for converting to the f0g1 amplitude
        using the stored GE Rabi calibration. Defaults to 1.0 GHz when neither
        drive option is given. The converted amplitude is capped at 0.95.
        Specify at most one drive option.
    f0g1_coarse_center_frequency : float or None
        Absolute center of the coarse f0g1 sweep in GHz. Defaults to the
        configured GE plus EF frequencies minus the configured readout frequency.
    drive_duration_factor : float
        Effective drive time of the saved reset in units of the f0g1 time
        constant. Defaults to 20.0. The saved pulse length includes the ramp
        correction.
    ramp_duration, wait_duration : float
        Duration of each ramp and of the post-drive wait, in ns. Defaults to
        16 ns and 128 ns, respectively.
    f0g1_coarse_offsets, f0g1_fine_offsets : array_like
        Offsets in GHz relative to the coarse center and the coarse peak,
        respectively. Default sweeps span ±60 MHz in 6 MHz steps (coarse)
        and ±6 MHz in 1.5 MHz steps (fine).
    f0g1_coarse_duration : float
        Coarse f0g1 drive duration in ns including the ramps. Defaults to 256 ns.
    f0g1_fine_target_population : float
        Target ground population used to estimate the fine drive duration.
        Defaults to 0.5. The duration is at least two ramps and at most 2048 ns
        on the sampling grid. Estimates above that limit are logged and capped.
    f0g1_decay_duration_factors : array_like or None
        Multipliers of the fine drive duration. Defaults to
        (0, 0.25, 0.5, 1, 2, 4), with zero measuring a drive-off reference.
        The default sweep adds 3 if needed to yield four distinct positive
        durations on the sampling grid.
    ef_reset_rabi_scale : float
        Multiplier of `1 / (4 * pi * tau_fg_ns)` for the production EF Rabi
        frequency in GHz. Defaults to 2.0.
    ef_coarse_rabi_frequency : float
        Rabi frequency in GHz for converting to the coarse EF probe amplitude.
        Defaults to 0.004 GHz.
    ef_coarse_offsets : array_like
        Offsets in GHz from the configured EF carrier. Defaults to -48 to
        +12 MHz in 4 MHz steps.
    ef_coarse_duration_factor : float
        Coarse EF drive duration in units of the f0g1 time constant. Defaults
        to 5.0. The drive includes the ramps and precedes the post-drive wait.
    ef_fine_offsets : array_like or None
        Offsets in GHz from the coarse EF candidate. Defaults to 13 equally
        spaced points with half-width `max(0.004, 0.002 + 2 * w)` GHz. The
        width scale `w` is the largest of the applied EF Rabi frequency, half
        the inverse fine drive duration, and `1 / (4 * pi * tau_fg_ns)`, all
        in GHz. An unresolved peak or fit uses the measured frequency with
        the largest ground population.
    ef_fine_duration_factor : float
        Fine and refinement EF drive duration in units of the f0g1 time
        constant. Defaults to 5.0. The drive includes the ramps and precedes
        the post-drive wait.
    refine_ef_frequency : bool
        Add up to four unmeasured points within the fine sweep at ±0.5 and
        ±1.5 times its median spacing from the measured peak. Defaults to True.
    gef_calibration : Mapping[str, GefPopulationCalibration] or None
        GEF population estimation calibration keyed by qubit. Defaults to None,
        which reuses the single-tone result's GEF calibration when available
        and acquires it otherwise.
    n_shots, gef_calibration_n_shots : int
        Shots per sweep point and per GEF calibration configuration.
        Defaults to 2048 and 8192, respectively.
    shot_interval : float or None
        Shot interval in ns. Defaults to the configured measurement interval.
    enable_tqdm : bool
        Show acquisition progress. Defaults to True.
    plot : bool
        Display each completed stage with any available fit. The EF fine figure
        includes any added refinement points. Defaults to True.

    Returns
    -------
    Result
        Measured sweeps, figures, success status, and `data["f0g1_calibration"]`
        for reusing the single-tone calibration in another EF scan. Each fine
        or decay sweep records the adopted estimate in its `selection` attribute.
        A successful result includes the saved parameters and output path.

    Notes
    -----
    Single-tone sweep settings apply when measuring f0g1. Resuming at EF
    uses the original ramp and wait durations. EF requires stored Rabi
    calibration to convert the desired Rabi frequencies into amplitudes.
    May deploy reset-tone aliases. Limits both EF amplitudes to the remaining
    port budget and merges the target entry into the YAML on success.
    Temporary frequency overrides on either reset tone raise an error.
    """
    if not isinstance(refine_ef_frequency, bool):
        raise TypeError("refine_ef_frequency must be boolean.")
    _configured_backend(exp, target)
    _validate_diagnostic_carriers(
        exp, [target], extra_channels=(f"{target}-f0g1", f"{target}-ef-reset")
    )
    system_id = exp.config_loader.system_id
    destination = _reset_path(system_id, path).resolve()
    _load_or_create_reset_file(destination, system_id)
    drive_factor = _positive("drive_duration_factor", drive_duration_factor)
    rabi_scale = _positive("ef_reset_rabi_scale", ef_reset_rabi_scale)
    coarse_rate = _positive("ef_coarse_rabi_frequency", ef_coarse_rabi_frequency)
    coarse_factor = _positive("ef_coarse_duration_factor", ef_coarse_duration_factor)
    fine_factor = _positive("ef_fine_duration_factor", ef_fine_duration_factor)
    coarse_offsets = _grid("ef_coarse_offsets", ef_coarse_offsets)
    fine_offsets = (
        None
        if ef_fine_offsets is None
        else _grid("ef_fine_offsets", ef_fine_offsets, 5)
    )
    ef_label = exp.ctx.resolve_ef_label(target)
    ef_carrier = _positive("ef frequency", exp.targets[ef_label].frequency)
    amplitude_per_ghz = _positive(
        "ef Rabi amplitude conversion", exp.calc_control_amplitude(ef_label, 1.0)
    )

    drive = f0g1_drive_calibration
    if drive is None:
        drive = calibrate_f0g1_drive(
            exp,
            target,
            f0g1_amplitude=f0g1_amplitude,
            target_ge_equivalent_rabi_frequency=target_ge_equivalent_rabi_frequency,
            f0g1_coarse_center_frequency=f0g1_coarse_center_frequency,
            ramp_duration=ramp_duration,
            wait_duration=wait_duration,
            f0g1_coarse_offsets=f0g1_coarse_offsets,
            f0g1_coarse_duration=f0g1_coarse_duration,
            f0g1_fine_offsets=f0g1_fine_offsets,
            f0g1_fine_target_population=f0g1_fine_target_population,
            f0g1_decay_duration_factors=f0g1_decay_duration_factors,
            gef_calibration=gef_calibration,
            n_shots=n_shots,
            gef_calibration_n_shots=gef_calibration_n_shots,
            shot_interval=shot_interval,
            enable_tqdm=enable_tqdm,
            plot=plot,
        )
        gef_calibration = drive.calibration
    elif (drive.system_id, drive.target) != (system_id, target) or not drive.success:
        raise ValueError(
            "f0g1_drive_calibration must be successful and match the system and target."
        )
    elif gef_calibration is None:
        gef_calibration = drive.calibration

    data: dict[str, object] = {"target": target, "f0g1_calibration": drive}
    figures = dict(drive.figures)
    failed_stage, message = drive.failed_stage, drive.message
    if drive.frequency_ghz is not None and drive.tau_fg_ns is not None:
        run = _CalibrationRun(
            exp,
            target,
            ramp_duration_ns=drive.ramp_duration_ns,
            wait_duration_ns=drive.wait_duration_ns,
            calibration=gef_calibration,
            n_shots=n_shots,
            calibration_n_shots=gef_calibration_n_shots,
            shot_interval=shot_interval,
            enable_tqdm=enable_tqdm,
            plot=plot,
        )
        budget = 1 - _positive("calibrated f0g1 amplitude", drive.amplitude)
        if budget <= 0:
            raise ValueError(
                "Calibrated f0g1 amplitude must leave room for the ef reset tone."
            )
        _positive("calibrated f0g1 frequency", drive.frequency_ghz)
        tau = _positive("tau_fg_ns", drive.tau_fg_ns)
        decay_width_ghz = 1 / (4 * math.pi * tau)
        coarse_requested = coarse_rate * amplitude_per_ghz
        reset_requested = rabi_scale * decay_width_ghz * amplitude_per_ghz
        amplitudes = {
            "coarse_requested": coarse_requested,
            "coarse_applied": min(coarse_requested, budget),
            "reset_requested": reset_requested,
            "reset_applied": min(reset_requested, budget),
        }
        data["ef_amplitudes"] = amplitudes

        fine_duration = run.duration(fine_factor * tau)
        if fine_offsets is None:
            applied_rabi_ghz = amplitudes["reset_applied"] / amplitude_per_ghz
            width_ghz = max(applied_rabi_ghz, 0.5 / fine_duration, decay_width_ghz)
            half_width_ghz = max(0.004, 0.002 + 2 * width_ghz)
            fine_offsets = np.linspace(-half_width_ghz, half_width_ghz, 13)

        try:
            ef_frequency = _calibrate_ef_tone(
                run,
                _ResetTone(f"{target}-f0g1", drive.frequency_ghz, drive.amplitude),
                _ResetTone(
                    f"{target}-ef-reset", ef_carrier, amplitudes["reset_applied"]
                ),
                amplitudes,
                coarse_offsets,
                fine_offsets,
                refine_ef_frequency,
                run.duration(coarse_factor * tau),
                fine_duration,
            )
        except _UnresolvedCalibration as exc:
            failed_stage = "ef_fine" if run.stage == "ef_refinement" else run.stage
            message = str(exc)
        else:
            parameters = _ResetParameters(
                f0g1_amplitude=drive.amplitude,
                f0g1_frequency_ghz=drive.frequency_ghz,
                ef_reset_amplitude=amplitudes["reset_applied"],
                ef_reset_frequency_ghz=ef_frequency,
                drive_duration_ns=run.duration_for_effective_time(drive_factor * tau),
                ramp_duration_ns=run.ramp,
                wait_duration_ns=run.wait,
                calibrated_at=datetime.now(timezone.utc).isoformat(),
            )
            saved_parameters = _save_reset_calibration(
                destination, system_id, target, parameters
            )
            data.update(path=destination, reset_parameters=saved_parameters)
        data["ef_sweeps"] = run.sweeps
        figures.update(_sweep_figures(run.sweeps, _SWEEP_GROUPS))

    data.update(
        success=failed_stage is None, failed_stage=failed_stage, message=message
    )
    primary = figures.get("ef_frequency") or next(iter(figures.values()), None)
    return Result(data=data, figure=primary, figures=figures)
