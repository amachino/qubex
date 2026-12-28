"""Build and calibrate native echoed cross-resonance gates."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from qxpulse.waveform import is_sampling_period_multiple
from scipy.optimize import least_squares

from qubex.analysis.util import calc_2q_gate_coherence_limit
from qubex.core.async_bridge import get_shared_async_bridge
from qubex.experiment.experiment_constants import (
    CALIBRATION_SHOTS,
    DEFAULT_INTERVAL,
)
from qubex.experiment.models import Result
from qubex.pulse import (
    Arbitrary,
    Blank,
    Drag,
    FlatTop,
    PulseSchedule,
    VirtualZ,
    Waveform,
    get_sampling_period,
)
from qubex.visualization import COLORS, make_figure

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from plotly.graph_objects import Figure

    from qubex.experiment import Experiment

__all__ = [
    "calibrate_native_ecr",
    "measure_cr_stark_shift",
    "native_ecr",
]

logger = logging.getLogger(__name__)
_NOTE_KEY = "native_ecr_params"
_REPETITIONS = (1, 3, 5)
_SWEEP_FRACTION = 0.16
_SWEEP_POINTS = 17
_ROTARY_MULTIPLE = 9.0
_MIN_RAMSEY_CONTRAST = 0.1
_RAMSEY_PHASE_MARGIN = 0.25
_RAMSEY_PHASE_TITLE = "CR Ramsey phase in the drive convention"
_Array = NDArray[np.float64]
_IQ = NDArray[np.complex128]


@dataclass(frozen=True)
class _PulseParams:
    """Pulse settings stored per directed CR pair in the calibration note."""

    zx45_duration: float
    ramptime: float
    x180_overlap: float
    cr_amplitude: float
    cr_phase: float
    cr_beta: float
    cancel_amplitude: float
    cancel_phase: float
    cancel_beta: float
    rotary_amplitude: float

    def at_amplitude(self, amplitude: float) -> _PulseParams:
        """Scale the CR and both target-drive components together."""
        if not 0 < amplitude <= 1:
            raise ValueError("cr_amplitude must be in (0, 1].")
        scale = amplitude / self.cr_amplitude
        return replace(
            self,
            cr_amplitude=amplitude,
            cancel_amplitude=self.cancel_amplitude * scale,
            rotary_amplitude=self.rotary_amplitude * scale,
        )


@dataclass(frozen=True)
class _StarkShift:
    """Signed shift in GHz at the Ramsey reference CR amplitude."""

    shift_ghz: float
    reference_amplitude: float

    def frequency_shift(self, samples: _IQ) -> _Array:
        """Evaluate the shift in GHz from the complex CR envelope."""
        return self.shift_ghz * (np.abs(samples) / self.reference_amplitude) ** 2

    def __post_init__(self) -> None:
        """Require physically usable reference data."""
        if not math.isfinite(self.shift_ghz) or not math.isfinite(
            self.reference_amplitude
        ):
            raise ValueError("The Stark shift calibration must contain finite values.")
        if self.reference_amplitude <= 0:
            raise ValueError("The Stark reference amplitude must be positive.")

    @classmethod
    def from_values(cls, shift: object, reference_amplitude: object) -> _StarkShift:
        """Read the numeric compensation inputs from a result or calibration note."""
        if not isinstance(shift, (int, float)) or not isinstance(
            reference_amplitude, (int, float)
        ):
            raise TypeError(
                "The Stark shift and reference amplitude must both be numeric."
            )
        return cls(float(shift), float(reference_amplitude))


def native_ecr(
    exp: Experiment,
    cr_label: str,
    *,
    stark_compensation: bool | None = None,
    cr_amplitude: float | None = None,
) -> PulseSchedule:
    """
    Build the saved native ECR pulse schedule for a directed CR pair.

    Rebuild the control X180 from the DRAG parameters saved with the gate.
    By default, apply the Stark correction if it was saved with the gate.
    Pass `stark_compensation=False` for the uncompensated waveform or
    `True` to require a saved Stark reference.
    An optional `cr_amplitude` scales both drives while keeping the original
    Stark reference amplitude.
    """
    pair = exp.ctx.cr_pair(cr_label)
    saved = _load_params(exp, cr_label)
    if saved is None:
        raise ValueError(f"No valid native ECR calibration for {cr_label!r}.")
    params, entry = saved
    pi = _load_control_pi(cr_label, entry)
    _validate_control_pi(exp, pi)
    if cr_amplitude is not None:
        params = params.at_amplitude(cr_amplitude)
    stark = None
    if stark_compensation is not False:
        shift = entry.get("stark_shift")
        reference_amplitude = entry.get("stark_shift_reference_amplitude")
        if shift is not None or reference_amplitude is not None:
            stark = _StarkShift.from_values(shift, reference_amplitude)
        elif stark_compensation is True:
            raise ValueError(f"No native ECR Stark reference for {cr_label!r}.")
    schedule = _build_native_ecr(cr_label, pair, pi, params, stark)
    if _drive_peak(schedule, cr_label, pair[1]) > 1.0 + 1e-12:
        raise ValueError(
            f"Native ECR waveform for {cr_label!r} exceeds the pulse amplitude limit."
        )
    limit = _shared_output_limit(exp, schedule, pair[0], params.cr_amplitude)
    if params.cr_amplitude > limit + 1e-12:
        raise ValueError(
            f"Native ECR on {cr_label!r} exceeds the shared output amplitude bound."
        )
    return schedule


def measure_cr_stark_shift(
    exp: Experiment,
    cr_label: str,
    *,
    cr_amplitude: float | None = None,
    flattop_lengths: ArrayLike | None = None,
    n_shots: int = CALIBRATION_SHOTS,
    shot_interval: float = DEFAULT_INTERVAL,
    plot: bool = True,
) -> Result:
    """
    Measure the control ge Stark shift with CR set up for native ECR.

    Use the saved native ECR settings when available, or the gate amplitude
    estimated from the CR characterization produced by `obtain_cr_params`.
    The default amplitude is reduced if the Ramsey drives exceed the output
    limit.
    The optional `cr_amplitude` changes the CR and target drives proportionally.
    `flattop_lengths` defaults to 0–96 ns in 8 ns steps. The result contains
    the signed shift and its standard error in GHz, the reference amplitude,
    and the phase figure. The measured quadratures and contrast are also
    available in the result. The two ramps together must span a whole number
    of samples.

    Use smaller flat-top steps if the phase can advance by half a turn per
    step. A single uniformly spaced sweep cannot detect every frequency alias.

    The `success` flag indicates whether the fit was accepted. A rejected
    fit includes a `message`. `plot` controls the measurement status display
    and the phase figure when available; the result retains the figure.
    """
    pair = exp.ctx.cr_pair(cr_label)
    saved = _load_params(exp, cr_label)
    if saved is None:
        params, rate = _initial_params(
            exp,
            cr_label,
            pair[1],
            zx45_duration=None,
            x180_overlap=0.0,
            rotary_multiple=_ROTARY_MULTIPLE,
        )
        default_amplitude = min(_predicted_amplitude(params, rate), 1.0)
    else:
        params, _ = saved
        default_amplitude = params.cr_amplitude
    amplitude = default_amplitude if cr_amplitude is None else cr_amplitude
    result = _measure_stark(
        exp,
        cr_label,
        pair,
        params.at_amplitude(amplitude),
        limit_amplitude=cr_amplitude is None,
        flattop_lengths=flattop_lengths,
        n_shots=n_shots,
        shot_interval=shot_interval,
        show_progress=plot,
    )
    return _finish_result(result, plot=plot)


def calibrate_native_ecr(
    exp: Experiment,
    cr_label: str,
    *,
    zx45_duration: float | None = None,
    cr_ramptime: float = 16.0,
    x180_overlap: float = 8.0,
    amplitude_range: ArrayLike | None = None,
    rotary_multiple: float = _ROTARY_MULTIPLE,
    use_cr_drag: bool = True,
    adiabatic_safe_factor: float = 0.75,
    max_amplitude: float = 1.0,
    duration_buffer: float = 1.0,
    max_duration_adjustments: int = 1,
    n_shots: int = CALIBRATION_SHOTS,
    shot_interval: float = DEFAULT_INTERVAL,
    stark_compensation: bool = True,
    stark_flattop_lengths: ArrayLike | None = None,
    store_params: bool = True,
    plot: bool = True,
) -> Result:
    """
    Calibrate a native ECR amplitude by alternating its target frame.

    Parameters
    ----------
    exp
        Experiment with CR characterization from `obtain_cr_params` and
        a calibrated standard DRAG X180 on the control qubit. Stark Ramsey
        also requires control-qubit Rabi parameters for IQ normalization.
    cr_label
        Registered directed CR target.
    zx45_duration
        Duration of one CR lobe in ns. A supplied duration disables adjustments.
    cr_ramptime
        Duration of each ramp in ns for the CR and target tones. Defaults to 16.
        For Stark Ramsey, the two ramps together must span a whole number of samples.
    x180_overlap
        Overlap in ns between the control X180 and each adjacent CR lobe.
        Defaults to 8.0. The overlap must be on the sampling grid and fit
        within half of X180. The automatically chosen lobe includes room for it.
    amplitude_range
        Optional fixed amplitude grid for each attempt. Defaults to 17 points
        around the amplitude estimate for that attempt.
    rotary_multiple
        Rotary drive rate relative to the characterized ZX rate.
    use_cr_drag
        Compute the CR DRAG coefficient from the control–target detuning
        before measurement. Defaults to True. When False, use zero CR beta.
        The cancel tone uses zero beta in either case.
    adiabatic_safe_factor
        Fraction of the qubit detuning used to set the initial duration target.
    max_amplitude
        Additional upper bound on CR drive amplitude, at most one. The sweep
        also limits the sum of simultaneous drive magnitudes on each shared output.
    duration_buffer
        Factor on the effective CR duration in the initial estimate. Defaults
        to 1.0, with a minimum of 1.05 when max_amplitude binds the target.
    max_duration_adjustments
        Maximum number of duration changes when a fitted amplitude is outside
        the sweep. Defaults to one.
    n_shots
        Shots per sequence for both the amplitude sweep and the optional
        Stark Ramsey measurement.
    shot_interval
        Time between shots in ns.
    stark_compensation
        Measure the Stark shift at the estimated CR amplitude or the output
        limit, whichever is lower. The amplitude sweep can extend above the
        Ramsey reference up to the output limit. Enabled by default.
    stark_flattop_lengths
        Optional CR flat-top sweep in ns for the Stark Ramsey measurement.
    store_params
        Register the parameters in the experiment's in-memory calibration note
        on success. Call `exp.calib_note.save()` to persist them to disk.
    plot
        Display measurement status and the Stark Ramsey phase before the
        amplitude sweep, when available. Then display the amplitude fit and,
        on success, the calibrated parameters, coherence estimate, and waveform.

    Returns
    -------
    Result
        Measurement data and diagnostic figures. An accepted fit has
        `success=True` and includes the fitted amplitude and pulse schedule.
        Its `coherence_limit` contains the estimate based on the final gate
        time, T1, and echo T2, or an empty dict if those times are unavailable.
        A rejected fit has `success=False` and includes a `message`.

    Notes
    -----
    Run this calibration with the CR characterization entry produced by
    `obtain_cr_params`. The ZX90 gate calibration also writes to that entry.
    The native ECR entry stores the duration of one CR lobe as `zx45_duration`
    in ns. It stores `stark_shift` in GHz and `stark_shift_reference_amplitude`
    as a normalized CR amplitude. The Ramsey result retains the standard error.
    The entry also stores the control X180's duration, amplitude, and beta
    before Stark compensation so the gate can be rebuilt after X180 recalibration.
    """
    if not math.isfinite(adiabatic_safe_factor) or adiabatic_safe_factor <= 0:
        raise ValueError("adiabatic_safe_factor must be finite and positive.")
    if not 0 < max_amplitude <= 1:
        raise ValueError("max_amplitude must be in (0, 1].")
    if not math.isfinite(duration_buffer) or duration_buffer <= 0:
        raise ValueError("duration_buffer must be finite and positive.")
    if (
        isinstance(max_duration_adjustments, bool)
        or not isinstance(max_duration_adjustments, int)
        or max_duration_adjustments < 0
    ):
        raise ValueError("max_duration_adjustments must be a nonnegative integer.")

    pair = exp.ctx.cr_pair(cr_label)
    control, target = pair
    detuning = exp.ctx.qubits[control].frequency - exp.ctx.qubits[target].frequency
    cr_beta = 0.0
    if use_cr_drag:
        angular_detuning = math.tau * detuning
        if not math.isfinite(angular_detuning) or angular_detuning == 0.0:
            raise ValueError(
                "CR DRAG requires a finite, nonzero detuning between the qubits."
            )
        cr_beta = -1.0 / angular_detuning
    pi = exp.pulse.get_drag_pi_pulse(control)
    if not isinstance(pi, Drag):
        raise TypeError("The control X180 must be a standard DRAG pulse.")
    _validate_control_pi(exp, pi)
    target_amplitude = None
    if zx45_duration is None:
        adiabatic_amplitude = exp.pulse.calc_control_amplitude(
            control, adiabatic_safe_factor * abs(detuning)
        )
        if not math.isfinite(adiabatic_amplitude) or adiabatic_amplitude <= 0:
            raise ValueError("The adiabatic CR amplitude must be finite and positive.")
        target_amplitude = min(max_amplitude, adiabatic_amplitude)
        if max_amplitude <= adiabatic_amplitude:
            duration_buffer = max(duration_buffer, 1.05)
    params, rate = _initial_params(
        exp,
        cr_label,
        target,
        zx45_duration=zx45_duration,
        cr_ramptime=cr_ramptime,
        x180_overlap=x180_overlap,
        rotary_multiple=rotary_multiple,
        cr_beta=cr_beta,
        cancel_beta=0.0,
        target_amplitude=target_amplitude,
        duration_buffer=duration_buffer,
    )
    predicted = _predicted_amplitude(params, rate)

    def amplitude_limit(pulse_params: _PulseParams) -> float:
        return _sweep_amplitude_limit(
            exp, cr_label, pair, pi, pulse_params, max_amplitude
        )

    limit = amplitude_limit(params)
    amplitudes = _initial_sweep(amplitude_range, predicted, limit)

    stark = None
    ramsey = None
    if stark_compensation:
        ramsey = _measure_stark(
            exp,
            cr_label,
            pair,
            params.at_amplitude(min(predicted, limit)),
            limit_amplitude=True,
            flattop_lengths=stark_flattop_lengths,
            n_shots=n_shots,
            shot_interval=shot_interval,
            show_progress=plot,
        )
        _finish_result(ramsey, plot=plot)
        if not ramsey["success"]:
            return ramsey
        stark = _StarkShift.from_values(
            ramsey["shift_ghz"], ramsey["reference_amplitude"]
        )

    def measure(pulse_params: _PulseParams, points: _Array, adjustment: int) -> _Array:
        status = None
        if plot:
            stage = (
                f"duration adjustment {adjustment} ({pulse_params.zx45_duration:g} ns)"
                if adjustment
                else "initial sweep"
            )
            status = f"CR amplitude calibration ({cr_label}), {stage}"
        return _measure_signals(
            exp,
            cr_label,
            pair,
            pi,
            pulse_params,
            points,
            n_shots=n_shots,
            shot_interval=shot_interval,
            stark=stark,
            status=status,
        )

    sweep = _fit_with_duration_adjustments(
        measure,
        amplitude_limit,
        params,
        amplitudes,
        predicted,
        amplitude_range=amplitude_range,
        max_adjustments=max_duration_adjustments if zx45_duration is None else None,
    )
    params, fit = sweep.params, sweep.fit
    figure = _calibration_figure(cr_label, sweep.amplitudes, sweep.signals, fit)
    figures = {"stark_phase": ramsey.get_figure()} if ramsey is not None else None
    data: dict[str, object] = {
        "predicted_cr_amplitude": _predicted_amplitude(params, rate),
        "zx45_duration": params.zx45_duration,
        "amplitude_range": sweep.amplitudes,
        "signals": dict(zip(_REPETITIONS, sweep.signals, strict=True)),
        "duration_adjustment_count": sweep.adjustments,
        "stark_ramsey": ramsey,
    }
    if sweep.error is not None or fit is None:
        message = sweep.error or "No amplitude fit was produced."
        rejected = _rejected_result(data, message, figure, figures)
        return _finish_result(rejected, plot=plot)

    calibrated = params.at_amplitude(fit.amplitude)
    figure.add_annotation(
        x=fit.amplitude,
        y=0,
        text=f"CR amplitude = {fit.amplitude:.6f}",
        showarrow=True,
        arrowhead=2,
        ax=45 if fit.amplitude <= np.mean(sweep.amplitudes) else -45,
        ay=-55,
    )
    schedule = _build_native_ecr(cr_label, pair, pi, calibrated, stark)
    entry = {
        "target": cr_label,
        **asdict(calibrated),
        "x180_duration": pi.duration,
        "x180_amplitude": pi.amplitude,
        "x180_beta": pi.beta,
        "stark_shift": None if stark is None else stark.shift_ghz,
        "stark_shift_reference_amplitude": (
            None if stark is None else stark.reference_amplitude
        ),
    }
    if store_params:
        exp.calib_note.put_property(_NOTE_KEY, cr_label, entry)
    coherence_limit = _estimate_coherence_limit(exp, pair, schedule.duration)
    data.update(
        success=True,
        native_ecr_calibration=entry,
        pulse_schedule=schedule,
        coherence_limit=coherence_limit,
        root=fit.amplitude,
        fitted_signals=dict(zip(_REPETITIONS, fit.curves, strict=True)),
        angle_slope=fit.slope,
        contrasts=dict(zip(_REPETITIONS, fit.contrasts, strict=True)),
    )
    result = Result(data=data, figure=figure, figures=figures)
    if plot:
        _print_calibrated_parameters(calibrated, coherence_limit)
        _show_figure(figure)
        try:
            schedule.plot(
                title=f"Native ECR sequence ({cr_label})", show_physical_pulse=True
            )
        except Exception:
            logger.warning("Could not display the native ECR waveform.", exc_info=True)
    return result


def _print_calibrated_parameters(
    params: _PulseParams, coherence_limit: Mapping[str, float]
) -> None:
    """Report the calibrated waveform and its coherence-limited fidelity."""
    print("Calibrated CR parameters:")
    for label, value in (
        ("CR duration", params.zx45_duration),
        ("CR ramptime", params.ramptime),
        ("X180 overlap", params.x180_overlap),
    ):
        print(f"  {label:<17}: {value:.1f} ns")
    for label, value in (
        ("CR amplitude", params.cr_amplitude),
        ("CR phase", params.cr_phase),
        ("CR beta", params.cr_beta),
        ("Cancel amplitude", params.cancel_amplitude),
        ("Cancel phase", params.cancel_phase),
        ("Cancel beta", params.cancel_beta),
        ("Rotary amplitude", params.rotary_amplitude),
    ):
        print(f"  {label:<17}: {value:.6f}")

    if coherence_limit:
        print("\nNative ECR coherence limit:")
        print(f"  Gate time       : {coherence_limit['gate_time']:g} ns")
        for label, key in (
            ("T1 (control)", "t1_control"),
            ("T1 (target)", "t1_target"),
            ("T2 (control)", "t2_control"),
            ("T2 (target)", "t2_target"),
        ):
            print(f"  {label:<16}: {coherence_limit[key] / 1000:.1f} μs")
        print(f"  Coherence limit : {100 * coherence_limit['fidelity']:.2f} %")


def _estimate_coherence_limit(
    exp: Experiment, pair: tuple[str, str], gate_time: float
) -> dict[str, float]:
    """Evaluate the coherence limit for the final native ECR when possible."""
    control, target = pair
    try:
        loader = exp.ctx.system_manager.config_loader
        t1_data = loader.load_param_data("t1")
        t2_data = loader.load_param_data("t2_echo")
        t1 = (float(t1_data[control]), float(t1_data[target]))
        t2 = (float(t2_data[control]), float(t2_data[target]))
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return {}
    if not all(math.isfinite(time) and time > 0 for time in (*t1, *t2)):
        return {}
    return {
        "gate_time": gate_time,
        "t1_control": t1[0],
        "t1_target": t1[1],
        "t2_control": t2[0],
        "t2_target": t2[1],
        **calc_2q_gate_coherence_limit(gate_time=gate_time, t1=t1, t2=t2),
    }


def _compensate_pi(pi: Waveform, cr_window: _IQ, reference: _StarkShift) -> Waveform:
    """Phase-modulate the complete calibrated X180, including its DRAG quadrature."""
    if reference.shift_ghz == 0 or not np.any(cr_window):
        return pi
    dt = pi.sampling_period
    cycles = dt * np.r_[0.0, np.cumsum(reference.frequency_shift(cr_window))]
    edges = np.arange(cycles.size)
    midpoint = np.interp(edges[-1] / 2, edges, cycles)
    sample_centers = (cycles[:-1] + cycles[1:]) / 2
    # Qubex's drive convention uses decreasing IQ phase for a positive offset.
    phase = -math.tau * (sample_centers - midpoint)
    return Arbitrary(pi.values * np.exp(1j * phase), sampling_period=dt)


def _load_control_pi(cr_label: str, entry: Mapping[str, object]) -> Drag:
    """Rebuild the standard DRAG pulse recorded with the native ECR."""
    values = {}
    for name in ("duration", "amplitude", "beta"):
        key = f"x180_{name}"
        value = entry.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(
                f"Native ECR calibration for {cr_label!r} has missing or invalid {key}. "
                "Recalibrate native ECR."
            )
        values[name] = float(value)
    return Drag(
        duration=values["duration"], amplitude=values["amplitude"], beta=values["beta"]
    )


def _validate_control_pi(exp: Experiment, pulse: Drag) -> None:
    """Check that the X180 is reproducible and fits the pulse grid and limits."""
    if pulse.type not in (None, "Gaussian") or (
        pulse.scale,
        pulse.phase,
        pulse.detuning,
    ) != (1.0, 0.0, 0.0):
        raise ValueError(
            "The control X180 must use the standard Gaussian DRAG shape and modifiers."
        )
    dt = get_sampling_period()
    if not all(
        math.isclose(period, dt, rel_tol=0.0, abs_tol=1e-9)
        for period in (exp.ctx.measurement.sampling_period, pulse.sampling_period)
    ):
        raise ValueError(
            "The experiment, pulse library, and control X180 must use the same sampling period."
        )
    samples = pulse.values
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("The control X180 must contain finite pulse samples.")
    peak = np.max(np.abs(samples))
    if peak == 0.0:
        raise ValueError("The control X180 has zero amplitude.")
    if peak > 1.0 + 1e-12:
        raise ValueError("The control X180 exceeds the pulse amplitude limit of one.")


def _build_native_ecr(
    cr_label: str,
    pair: tuple[str, str],
    pi: Waveform,
    params: _PulseParams,
    stark: _StarkShift | None = None,
) -> PulseSchedule:
    """Place the control X180 symmetrically across the two CR lobes."""
    control, target = pair
    dt = pi.sampling_period
    duration, ramp, overlap = params.zx45_duration, params.ramptime, params.x180_overlap
    if (
        not math.isfinite(duration)
        or duration <= 0
        or not math.isfinite(ramp)
        or not 0 <= ramp <= duration / 2
        or not is_sampling_period_multiple(duration, dt)
    ):
        raise ValueError(
            "The CR lobe duration must be on the pulse grid and contain both ramps."
        )
    if (
        not math.isfinite(overlap)
        or overlap < 0
        or not is_sampling_period_multiple(overlap, dt)
        or round(overlap / dt) > min(round(duration / dt), pi.length // 2)
    ):
        raise ValueError(
            "x180_overlap must be on the pulse grid and fit within each lobe and half of X180."
        )

    cr_waveform, target_waveform = _cr_lobes(params, duration)
    overlap_samples = round(overlap / dt)
    pi_start = cr_waveform.length - overlap_samples
    lobe_gap = (pi.length - 2 * overlap_samples) * dt
    with PulseSchedule([control, cr_label, target]) as schedule:
        for label, waveform in ((cr_label, cr_waveform), (target, target_waveform)):
            schedule.add(label, waveform)
            if lobe_gap:
                schedule.add(label, Blank(lobe_gap))
            schedule.add(label, waveform.scaled(-1))
        if stark is not None and stark.shift_ghz != 0:
            cr_samples = schedule.get_sampled_sequence(cr_label)
            pi = _compensate_pi(pi, cr_samples[pi_start : pi_start + pi.length], stark)
        if pi_start:
            schedule.add(control, Blank(pi_start * dt))
        schedule.add(control, pi)
    return schedule


def _cr_lobes(params: _PulseParams, duration: float) -> tuple[Waveform, Waveform]:
    """Build one CR and target lobe for either gate assembly or Ramsey."""
    cancel = (
        params.cancel_amplitude * np.exp(1j * params.cancel_phase)
        + params.rotary_amplitude
    )
    # A single sample is at the center of the lobe, where the derivative is zero.
    use_derivative = (
        params.ramptime > 0.0 and round(duration / get_sampling_period()) > 1
    )
    cr_waveform = FlatTop(
        duration=duration,
        tau=params.ramptime,
        amplitude=params.cr_amplitude,
        phase=params.cr_phase,
        beta=(params.cr_beta or None) if use_derivative else None,
        type="RaisedCosine",
    )
    target_waveform = FlatTop(
        duration=duration,
        tau=params.ramptime,
        amplitude=float(abs(cancel)),
        phase=float(np.angle(cancel)),
        beta=(params.cancel_beta or None) if use_derivative else None,
        type="RaisedCosine",
    )
    return cr_waveform, target_waveform


def _drive_peak(schedule: PulseSchedule, cr_label: str, target: str) -> float:
    """Return the peak IQ magnitude on the two channels scaled in the sweep."""
    peaks = [
        np.max(np.abs(schedule.get_sequence(label, copy=False).values))
        for label in (cr_label, target)
    ]
    peak = float(np.max(peaks))
    if not math.isfinite(peak):
        raise ValueError("The CR and target waveforms must contain finite samples.")
    return peak


def _load_params(
    exp: Experiment, cr_label: str
) -> tuple[_PulseParams, dict[str, object]] | None:
    """Read the saved pulse parameters and optional Stark reference."""
    entry = exp.ctx.calib_note.get_property(
        _NOTE_KEY, cr_label, valid_days=exp.ctx.calibration_valid_days
    )
    if entry is None:
        return None
    values = {}
    for field in fields(_PulseParams):
        value = entry.get(field.name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(
                f"Native ECR calibration for {cr_label!r} has invalid {field.name!r}."
            )
        values[field.name] = float(value)
    params = _PulseParams(**values)
    if params.cr_amplitude <= 0:
        raise ValueError(
            f"Native ECR calibration for {cr_label!r} requires a positive CR amplitude."
        )
    return params, entry


def _shared_output_limit(
    exp: Experiment, schedule: PulseSchedule, control: str, amplitude: float
) -> float:
    """Bound the swept amplitude for any relative phase on a shared RF output."""
    outputs: dict[str, list[str]] = {}
    for label in schedule.labels:
        port = exp.ctx.targets[label].channel.port.id
        outputs.setdefault(port, []).append(label)

    limit = math.inf
    for labels in outputs.values():
        if len(labels) < 2:
            continue
        fixed = (
            np.abs(schedule.get_sampled_sequence(control)) if control in labels else 0.0
        )
        swept = np.sum(
            [
                np.abs(schedule.get_sampled_sequence(label))
                for label in labels
                if label != control
            ],
            axis=0,
        )
        headroom = np.broadcast_to(1.0 - fixed, swept.shape)
        active = swept > 0
        if np.any(active):
            limit = min(
                limit, float(amplitude * np.min(headroom[active] / swept[active]))
            )
    return limit


def _fit_ramsey(lengths: _Array, xy: _Array, amplitude: float) -> Result:
    """Average the two complex Bloch signals and fit the signed physical shift."""
    signal = np.mean(xy[:, 0] + 1j * xy[:, 1], axis=0)
    contrast = np.abs(signal)
    data: dict[str, object] = {
        "reference_amplitude": amplitude,
        "flattop_lengths": lengths,
        "xy": xy,
        "average_signal": signal,
        "contrast": contrast,
    }

    message = None
    if not np.all(np.isfinite(signal)) or np.min(contrast) < _MIN_RAMSEY_CONTRAST:
        message = "The averaged CR Ramsey signal has insufficient contrast."
    elif np.any(
        np.abs(np.angle(signal[1:] * signal[:-1].conj()))
        >= np.pi - _RAMSEY_PHASE_MARGIN
    ):
        message = "CR Ramsey phase steps approach the unwrap limit. Use shorter steps."
    if message is not None:
        figure = _ramsey_phase_figure(lengths, -np.angle(signal))
        return _rejected_result(data, message, figure, {"phase": figure})

    bloch_phase = np.unwrap(np.angle(signal))
    phase = -bloch_phase
    centered_lengths = lengths - np.mean(lengths)
    phase_mean = np.mean(phase)
    length_sum_squares = float(centered_lengths @ centered_lengths)
    slope = float(centered_lengths @ (phase - phase_mean)) / length_sum_squares
    fitted = slope * centered_lengths + phase_mean
    residuals = phase - fitted
    phase_figure = _ramsey_phase_figure(lengths, phase, fitted=fitted)
    figures = {"phase": phase_figure}
    data.update(bloch_phase=bloch_phase, phase=phase, fitted_phase=fitted)
    if np.max(np.abs(residuals)) > _RAMSEY_PHASE_MARGIN:
        return _rejected_result(
            data,
            "The unwrapped CR Ramsey phase does not support a linear fit.",
            phase_figure,
            figures,
        )
    slope_variance = float(residuals @ residuals) / (
        (lengths.size - 2) * length_sum_squares
    )
    reference = _StarkShift(slope / math.tau, amplitude)
    stderr = math.sqrt(slope_variance) / math.tau
    if not math.isfinite(stderr):
        return _rejected_result(
            data,
            "The CR Ramsey fit has a nonfinite standard error.",
            phase_figure,
            figures,
        )
    phase_figure.update_layout(
        title=(
            f"{_RAMSEY_PHASE_TITLE}<br><sup>Reference CR amplitude = {amplitude:.6f}"
            f" · Stark shift = {1e3 * reference.shift_ghz:+.2f} ± {1e3 * stderr:.2f} MHz</sup>"
        ),
        margin={"t": 100},
    )

    return Result(
        data={**data, **asdict(reference), "stderr_ghz": stderr, "success": True},
        figure=phase_figure,
        figures=figures,
    )


def _ramsey_phase_figure(
    lengths: _Array, phase: _Array, *, fitted: _Array | None = None
) -> Figure:
    """Plot measured phase points above the fitted line when one is available."""
    figure = make_figure()
    if fitted is not None:
        figure.add_scatter(x=lengths, y=fitted, mode="lines", name="Linear fit")
    figure.add_scatter(
        x=lengths,
        y=phase,
        mode="markers",
        name="Wrapped" if fitted is None else "Unwrapped",
        marker={"size": 8, "line": {"color": "white", "width": 1}},
    )
    figure.update_layout(
        title=_RAMSEY_PHASE_TITLE,
        xaxis_title="CR flat-top length (ns)",
        yaxis_title="Phase (rad)",
    )
    return figure


def _measure_stark(
    exp: Experiment,
    cr_label: str,
    pair: tuple[str, str],
    params: _PulseParams,
    *,
    limit_amplitude: bool,
    flattop_lengths: ArrayLike | None,
    n_shots: int,
    shot_interval: float,
    show_progress: bool,
) -> Result:
    """Acquire both XY quadratures with a fixed Ramsey window and control-only readout."""
    dt = get_sampling_period()
    if n_shots <= 0:
        raise ValueError("Stark Ramsey n_shots must be positive.")
    profile = exp.ctx.measurement.constraint_profile
    if not math.isclose(dt, profile.sampling_period_ns, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "The Stark Ramsey pulse grid must match the measurement sampling period."
        )
    lengths = np.asarray(
        np.arange(0.0, 97.0, 8.0) if flattop_lengths is None else flattop_lengths,
        dtype=float,
    )
    if (
        lengths.ndim != 1
        or lengths.size < 3
        or not np.all(np.isfinite(lengths))
        or lengths[0] < 0
        or np.any(np.diff(lengths) <= 0)
        or not all(is_sampling_period_multiple(length, dt) for length in lengths)
    ):
        raise ValueError(
            "Specify at least three increasing, nonnegative flat-top lengths on the pulse grid."
        )
    ramp_duration = 2 * params.ramptime
    if not is_sampling_period_multiple(ramp_duration, dt):
        raise ValueError("The total CR ramp duration must be on the Stark Ramsey grid.")
    control, target = pair
    rabi = exp.pulse.rabi_params.get(control)
    if rabi is None:
        raise ValueError(f"Rabi parameters for {control} are not stored.")
    window = float(lengths[-1] + ramp_duration)
    tones = [_cr_lobes(params, float(length + ramp_duration)) for length in lengths]
    shared_output = (
        exp.ctx.targets[cr_label].channel.port.id
        == exp.ctx.targets[target].channel.port.id
    )
    peaks = []
    for cr, cancel in tones:
        magnitudes = np.abs([cr.values, cancel.values])
        output = magnitudes.sum(axis=0) if shared_output else magnitudes
        peaks.append(np.max(output, initial=0.0))
    peak = float(np.max(peaks))
    if not math.isfinite(peak):
        raise ValueError("Stark Ramsey waveforms must contain finite samples.")
    reference_amplitude = params.cr_amplitude
    if peak > 1.0 + 1e-12:
        if not limit_amplitude:
            raise ValueError("A Stark Ramsey drive exceeds the pulse amplitude limit.")
        scale = 1.0 / peak
        tones = [(cr.scaled(scale), cancel.scaled(scale)) for cr, cancel in tones]
        reference_amplitude *= scale
    read_label = exp.ctx.resolve_read_label(control)
    readout = exp.pulse.readout(read_label)
    target_pi = exp.pulse.x180(target)
    x90 = exp.pulse.x90(control)
    preparation = x90.shifted(np.pi / 2)
    analysis = (x90.shifted(-np.pi / 2), x90)
    target_states = (Blank(target_pi.duration), target_pi)
    word = profile.word_duration_ns if profile.enforce_word_alignment else None

    def sequence(index: int) -> PulseSchedule:
        length_index, branch = divmod(int(index), 4)
        state, axis = divmod(branch, 2)
        cr, cancel = tones[length_index]
        with PulseSchedule([control, cr_label, target, read_label]) as schedule:
            schedule.add(target, target_states[state])
            schedule.barrier()
            schedule.add(control, preparation)
            schedule.barrier()
            schedule.add(control, Blank(window))
            schedule.add(cr_label, cr)
            schedule.add(target, cancel)
            schedule.barrier()
            schedule.add(control, analysis[axis])
            schedule.barrier()
            end = schedule.duration
            start = math.ceil(end / word) * word if word is not None else end
            delay = start - end + profile.final_readout_guard_duration_ns
            if delay > 0:
                schedule.add(read_label, Blank(delay))
            schedule.add(read_label, readout)
        return schedule

    exp.ctx.reset_awg_and_capunits(qubits={control, target})
    sweep_values = np.arange(4 * len(lengths))
    if show_progress:
        print(
            f"Stark Ramsey ({cr_label}): measuring {sweep_values.size} sequences",
            flush=True,
        )
    sweep = get_shared_async_bridge(key="experiment").run_without_timeout(
        lambda: exp.measurement_service.run_sweep_measurement(
            sequence,
            sweep_values=sweep_values,
            n_shots=n_shots,
            shot_interval=shot_interval,
            shot_averaging=True,
            time_integration=True,
            state_classification=False,
            final_measurement=False,
        )
    )
    if show_progress:
        print(f"Stark Ramsey ({cr_label}): measurement complete", flush=True)
    iq = []
    for point in sweep.results:
        captures = point.data.get(control) or point.data.get(read_label)
        if not captures:
            raise ValueError(
                f"The CR Ramsey sweep did not return a capture for {control!r}."
            )
        iq.append(np.mean(captures[-1].kerneled))
    if len(iq) != 4 * len(lengths):
        raise ValueError("The CR Ramsey sweep returned an incorrect number of points.")
    xy = np.asarray(rabi.normalize(np.asarray(iq)), dtype=float).reshape(-1, 2, 2)
    return _fit_ramsey(lengths, xy.transpose(1, 2, 0), reference_amplitude)


def _initial_params(
    exp: Experiment,
    cr_label: str,
    target: str,
    *,
    zx45_duration: float | None,
    x180_overlap: float,
    rotary_multiple: float,
    cr_ramptime: float | None = None,
    cr_beta: float | None = None,
    cancel_beta: float | None = None,
    target_amplitude: float | None = None,
    duration_buffer: float = 1.0,
) -> tuple[_PulseParams, float]:
    """Return the initial pulse parameters and the characterized ZX rotation rate."""
    cr = exp.ctx.calib_note.get_cr_param(
        cr_label, valid_days=exp.ctx.calibration_valid_days
    )
    if cr is None:
        raise ValueError(
            f"No valid CR parameters for {cr_label!r}. Run obtain_cr_params first."
        )
    amplitude, rate = cr["cr_amplitude"], cr["zx_rotation_rate"]
    ramp = cr["ramptime"] if cr_ramptime is None else cr_ramptime
    if not all(math.isfinite(value) and value > 0 for value in (amplitude, rate)):
        raise ValueError(
            "CR amplitude and ZX rotation rate must be finite and positive."
        )
    if not math.isfinite(ramp) or ramp < 0:
        raise ValueError("The CR ramp time must be finite and nonnegative.")
    if zx45_duration is None:
        if not math.isfinite(x180_overlap):
            raise ValueError("x180_overlap must be finite.")
        dt = get_sampling_period()
        estimate_amplitude = amplitude if target_amplitude is None else target_amplitude
        estimate = max(
            2 * ramp,
            x180_overlap,
            ramp + duration_buffer / (8 * estimate_amplitude * rate),
        )
        zx45_duration = math.ceil(estimate / dt - 1e-9) * dt
    if not math.isfinite(zx45_duration) or zx45_duration <= ramp:
        raise ValueError("The CR lobe duration must exceed the ramp time.")
    if not math.isfinite(rotary_multiple) or rotary_multiple < 0:
        raise ValueError("rotary_multiple must be finite and nonnegative.")
    params = _PulseParams(
        zx45_duration=zx45_duration,
        ramptime=ramp,
        x180_overlap=x180_overlap,
        cr_amplitude=amplitude,
        cr_phase=cr["cr_phase"],
        cr_beta=cr["cr_beta"] if cr_beta is None else cr_beta,
        cancel_amplitude=cr["cancel_amplitude"],
        cancel_phase=cr["cancel_phase"],
        cancel_beta=cr["cancel_beta"] if cancel_beta is None else cancel_beta,
        rotary_amplitude=exp.pulse.calc_control_amplitude(
            target, amplitude * rate * rotary_multiple
        ),
    )
    return params, rate


def _predicted_amplitude(params: _PulseParams, rate: float) -> float:
    """Estimate the amplitude for a 45-degree rotation per CR lobe."""
    return 1 / (8 * rate * (params.zx45_duration - params.ramptime))


def _sweep_amplitude_limit(
    exp: Experiment,
    cr_label: str,
    pair: tuple[str, str],
    pi: Waveform,
    params: _PulseParams,
    max_amplitude: float,
) -> float:
    """Bound a sweep by the individual and shared outputs of its actual pulses."""
    control, target = pair
    seed = _build_native_ecr(cr_label, pair, pi, params)
    peak = _drive_peak(seed, cr_label, target)
    if peak <= 0:
        raise ValueError("The CR and target waveforms have zero amplitude.")
    limit = min(
        max_amplitude,
        params.cr_amplitude / peak,
        _shared_output_limit(exp, seed, control, params.cr_amplitude),
    )
    if limit <= 0:
        raise ValueError("The CR drive has no available output headroom.")
    return limit


def _adjust_duration(
    params: _PulseParams, fitted_amplitude: float, edge: float, *, above: bool
) -> _PulseParams:
    """Move the fitted crossing 5% inside the measured edge in duration space."""
    ramp = params.ramptime
    duration = params.zx45_duration
    dt = get_sampling_period()
    at_edge = (duration - ramp) * fitted_amplitude / edge
    estimate = ramp + at_edge * (1.05 if above else 0.95)
    if above:
        adjusted = math.ceil(estimate / dt - 1e-9) * dt
    else:
        minimum = math.ceil(max(2 * ramp, params.x180_overlap) / dt - 1e-9) * dt
        adjusted = max(dt, minimum, math.floor(estimate / dt + 1e-9) * dt)
        if adjusted >= duration:
            raise ValueError(
                "The CR lobe cannot be shortened with these ramps and overlap."
            )
    return replace(params, zx45_duration=adjusted)


def _initial_sweep(
    amplitude_range: ArrayLike | None, center: float, limit: float
) -> _Array:
    """Validate an explicit sweep or place the default grid around the estimate."""
    if amplitude_range is None:
        center = min(center, limit)
        span = center * _SWEEP_FRACTION
        upper = min(center + span, limit)
        points = np.linspace(upper - 2 * span, upper, _SWEEP_POINTS)
    else:
        points = np.asarray(amplitude_range, dtype=float)
    if (
        points.ndim != 1
        or points.size < 2
        or not np.all(np.isfinite(points))
        or points[0] <= 0
        or np.any(np.diff(points) <= 0)
    ):
        raise ValueError(
            "The sweep requires at least two increasing positive amplitudes."
        )
    if points[-1] > limit:
        raise ValueError(f"The sweep exceeds the CR amplitude limit ({limit:.6g}).")
    return points


def _measure_signals(
    exp: Experiment,
    cr_label: str,
    pair: tuple[str, str],
    pi: Waveform,
    params: _PulseParams,
    amplitudes: _Array,
    *,
    n_shots: int,
    shot_interval: float,
    stark: _StarkShift | None,
    status: str | None,
) -> _Array:
    """Measure the half-difference of the target Z for each repetition count."""
    control, target = pair

    def sequence(amplitude: float) -> PulseSchedule:
        gate = _build_native_ecr(
            cr_label, pair, pi, params.at_amplitude(amplitude), stark
        )
        with PulseSchedule([control, cr_label, target]) as unit:
            unit.call(gate)
            unit.barrier()
            unit.add(target, VirtualZ(np.pi))
            unit.add(cr_label, VirtualZ(np.pi))
        return unit

    signals = []
    completed = 0
    total = 2 * len(_REPETITIONS)
    status_width = 0
    try:
        for repetition in _REPETITIONS:
            responses = []
            for state, state_label in (("0", "g"), ("1", "e")):
                if status is not None:
                    line = (
                        f"{status}: {completed}/{total} sweeps complete"
                        f" · measuring N={repetition}, target={state_label}"
                    )
                    status_width = max(status_width, len(line))
                    print(f"\r{line:<{status_width}}", end="", flush=True)
                measured = exp.measurement_service.sweep_parameter(
                    sequence,
                    sweep_range=amplitudes,
                    repetitions=repetition,
                    initial_states={control: "0", target: state},
                    n_shots=n_shots,
                    shot_interval=shot_interval,
                    plot=False,
                )
                response = np.asarray(measured.data[target].normalized, dtype=float)
                if response.shape != amplitudes.shape or not np.all(
                    np.isfinite(response)
                ):
                    raise ValueError(
                        "The Z sweep must produce one finite measurement per amplitude."
                    )
                responses.append(response)
                completed += 1
            signals.append((responses[0] - responses[1]) / 2)
    finally:
        if status is not None:
            summary = f"{status}: {completed}/{total} sweeps complete"
            print(f"\r{summary:<{status_width}}", flush=True)
    return np.asarray(signals)


@dataclass(frozen=True)
class _Fit:
    """Shared rotation fit for the repeated-gate signals."""

    amplitude: float
    slope: float
    contrasts: _Array
    curves: _Array


@dataclass(frozen=True)
class _AmplitudeSweep:
    """Last complete set of measurements and the outcome of the duration search."""

    params: _PulseParams
    amplitudes: _Array
    signals: _Array
    adjustments: int
    fit: _Fit | None
    error: str | None = None


def _fit_signals(amplitudes: _Array, signals: _Array, predicted: float) -> _Fit:
    """Fit a shared 90-degree amplitude and slope with one contrast per curve."""
    if np.max(np.ptp(signals, axis=1)) <= 10 * np.finfo(float).eps:
        raise ValueError("The repeated-gate signals are flat.")

    repetitions = np.asarray(_REPETITIONS)[:, None]

    def model(values: _Array) -> _Array:
        root, slope = values[:2]
        angles = np.pi / 2 + slope * (amplitudes - root)
        return values[2:, None] * np.cos(repetitions * angles)

    def residual(values: _Array) -> _Array:
        return (model(values) - signals).ravel()

    slope = np.pi / (2 * predicted)
    fit = least_squares(
        residual,
        [np.clip(predicted, amplitudes[0], amplitudes[-1]), slope, 0.8, 0.8, 0.8],
        bounds=([-np.inf, 0, 0, 0, 0], [np.inf, 4 * slope, 1.2, 1.2, 1.2]),
    )
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise ValueError(f"Repeated-gate fit failed: {fit.message}")
    if fit.active_mask[1] or np.linalg.matrix_rank(fit.jac) < fit.x.size:
        raise ValueError(
            "The repeated-gate fit could not resolve the rotation slope and contrasts."
        )

    root, slope = fit.x[:2]
    if root <= 0:
        raise ValueError(
            "The repeated-gate fit did not resolve a positive CR amplitude."
        )
    return _Fit(float(root), float(slope), fit.x[2:], model(fit.x))


def _fit_with_duration_adjustments(
    measure: Callable[[_PulseParams, _Array, int], _Array],
    amplitude_limit: Callable[[_PulseParams], float],
    params: _PulseParams,
    amplitudes: _Array,
    fit_guess: float,
    *,
    amplitude_range: ArrayLike | None,
    max_adjustments: int | None,
) -> _AmplitudeSweep:
    """Repeat the sweep at a new duration only after an out-of-range fit."""
    adjustments = 0
    signals = measure(params, amplitudes, adjustments)
    while True:
        try:
            fit = _fit_signals(amplitudes, signals, fit_guess)
        except ValueError as exc:
            return _AmplitudeSweep(
                params, amplitudes, signals, adjustments, None, str(exc)
            )

        sweep = _AmplitudeSweep(params, amplitudes, signals, adjustments, fit)
        if amplitudes[0] <= fit.amplitude <= amplitudes[-1]:
            return sweep

        error = f"Fitted CR amplitude {fit.amplitude:.6g} is outside the measured sweep range."
        if max_adjustments is None:
            return replace(sweep, error=f"{error} zx45_duration was fixed.")
        if adjustments >= max_adjustments:
            return replace(
                sweep, error=f"{error} The duration adjustment limit was reached."
            )

        above = fit.amplitude > amplitudes[-1]
        edge = float(amplitudes[-1] if above else amplitudes[0])
        try:
            updated = _adjust_duration(params, fit.amplitude, edge, above=above)
            effective = params.zx45_duration - params.ramptime
            updated_effective = updated.zx45_duration - updated.ramptime
            fit_guess = fit.amplitude * effective / updated_effective
            next_amplitudes = _initial_sweep(
                amplitude_range, fit_guess, amplitude_limit(updated)
            )
        except ValueError as exc:
            return replace(sweep, error=f"{error} Cannot adjust the duration: {exc}")

        adjustments += 1
        try:
            signals = measure(updated, next_amplitudes, adjustments)
        except ValueError as exc:
            return replace(
                sweep,
                adjustments=adjustments,
                error=f"Duration-adjusted sweep failed: {exc}",
            )
        params, amplitudes = updated, next_amplitudes


def _calibration_figure(
    cr_label: str, amplitudes: _Array, signals: _Array, fit: _Fit | None
) -> Figure:
    """Plot measured Z differences and any available fits."""
    figure = make_figure()
    figure.update_layout(
        title=f"Native ECR amplitude calibration ({cr_label})",
        xaxis_title="CR amplitude (arb. units)",
        yaxis_title="Target Z half-difference",
    )
    for index, repetition in enumerate(_REPETITIONS):
        color = COLORS[index]
        figure.add_scatter(
            x=amplitudes,
            y=signals[index],
            mode="markers",
            name=f"N={repetition} measured",
            marker={"color": color},
        )
        if fit is not None:
            figure.add_scatter(
                x=amplitudes,
                y=fit.curves[index],
                mode="lines",
                name=f"N={repetition} fit",
                line={"color": color},
            )
    if fit is not None:
        figure.add_vline(x=fit.amplitude, line_dash="dash")
    return figure


def _rejected_result(
    data: Mapping[str, object],
    message: str,
    figure: Figure,
    figures: Mapping[str, Figure] | None = None,
) -> Result:
    """Keep measurements and mark the primary diagnostic with the failure reason."""
    figure.add_annotation(
        text=message, xref="paper", yref="paper", x=0, y=1.05, showarrow=False
    )
    return Result(
        data={**data, "success": False, "message": message},
        figure=figure,
        figures=figures,
    )


def _finish_result(result: Result, *, plot: bool) -> Result:
    """Display the current stage's primary figure when requested."""
    if plot:
        _show_figure(result.get_figure())
    return result


def _show_figure(figure: Figure) -> None:
    """Keep the result usable if Plotly cannot display a figure."""
    try:
        figure.show()
    except Exception:
        logger.warning("Could not display the native ECR figure.", exc_info=True)
