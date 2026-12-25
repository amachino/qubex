"""Build and calibrate native echoed cross-resonance gates."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from plotly.subplots import make_subplots
from qxpulse.waveform import is_sampling_period_multiple
from scipy.optimize import least_squares

from qubex.analysis.util import calc_2q_gate_coherence_limit
from qubex.core.async_bridge import get_shared_async_bridge
from qubex.experiment.experiment_constants import (
    CALIBRATION_SHOTS,
    DEFAULT_INTERVAL,
)
from qubex.experiment.models import CalibrationNote, Result
from qubex.pulse import (
    Arbitrary,
    Blank,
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
_DURATION_UNIT = 16.0
_ROTARY_MULTIPLE = 9.0
_MIN_RAMSEY_CONTRAST = 0.1
_RAMSEY_PHASE_MARGIN = 0.25
_Array = NDArray[np.float64]
_IQ = NDArray[np.complex128]
_Side = Literal["lower", "upper"]


@dataclass(frozen=True)
class _PulseParams:
    """Pulse settings stored per directed CR pair in the calibration note."""

    duration: float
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
    stderr_ghz: float

    def frequency_shift(self, samples: _IQ) -> _Array:
        """Evaluate the shift in GHz from the complex CR envelope."""
        return self.shift_ghz * (np.abs(samples) / self.reference_amplitude) ** 2

    def __post_init__(self) -> None:
        """Require physically usable reference data."""
        if not all(
            math.isfinite(value)
            for value in (self.shift_ghz, self.reference_amplitude, self.stderr_ghz)
        ):
            raise ValueError("The Stark shift calibration must contain finite values.")
        if self.reference_amplitude <= 0 or self.stderr_ghz < 0:
            raise ValueError(
                "The Stark reference amplitude must be positive and its error nonnegative."
            )

    @classmethod
    def from_entry(cls, entry: Mapping[str, object]) -> _StarkShift:
        """Read the three fields used to store a Ramsey reference."""

        def number(key: str) -> float:
            value = entry.get(key)
            if not isinstance(value, (int, float)):
                raise TypeError(
                    f"Invalid {key!r} in the native ECR Stark shift calibration."
                )
            return float(value)

        return cls(
            number("shift_ghz"), number("reference_amplitude"), number("stderr_ghz")
        )


def native_ecr(
    exp: Experiment,
    cr_label: str,
    *,
    stark_compensation: bool | None = None,
    cr_amplitude: float | None = None,
) -> PulseSchedule:
    """
    Build the saved native ECR pulse schedule for a directed CR pair.

    The current calibrated control X180 is used to reconstruct the gate.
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
    if cr_amplitude is not None:
        params = params.at_amplitude(cr_amplitude)
    reference = entry.get("stark_shift")
    if stark_compensation is True and reference is None:
        raise ValueError(f"No native ECR Stark reference for {cr_label!r}.")
    stark = None
    if reference is not None and stark_compensation is not False:
        if not isinstance(reference, dict):
            raise ValueError(f"Invalid native ECR Stark reference for {cr_label!r}.")
        stark = _StarkShift.from_entry(reference)
    schedule = _build_native_ecr(
        cr_label, pair, _control_pi(exp, pair[0]), params, stark
    )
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
    and figures for the quadratures, contrast, and phase.

    Use smaller flat-top steps if the phase can advance by half a turn per
    step. A single uniformly spaced sweep cannot detect every frequency alias.

    The `success` flag indicates whether the fit was accepted. A rejected
    fit includes a `message` and the available measurement figures. `plot`
    controls interactive display; the figures are always in the result.
    """
    pair = exp.ctx.cr_pair(cr_label)
    saved = _load_params(exp, cr_label)
    if saved is None:
        params, predicted = _initial_params(
            exp,
            cr_label,
            pair[1],
            duration=None,
            x180_overlap=0.0,
            rotary_multiple=_ROTARY_MULTIPLE,
        )
        default_amplitude = min(predicted, 1.0)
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
    )
    return _finish_result(result, plot=plot)


def calibrate_native_ecr(
    exp: Experiment,
    cr_label: str,
    *,
    duration: float | None = None,
    x180_overlap: float = 0.0,
    amplitude_range: ArrayLike | None = None,
    rotary_multiple: float = _ROTARY_MULTIPLE,
    adiabatic_safe_factor: float = 0.75,
    max_amplitude: float = 1.0,
    max_expansions: int = 2,
    n_shots: int = CALIBRATION_SHOTS,
    shot_interval: float = DEFAULT_INTERVAL,
    stark_compensation: bool = False,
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
        calibrated single-qubit pulses.
    cr_label
        Registered directed CR target.
    duration
        Duration of one CR lobe in ns. Defaults to an estimate based on the CR
        characterization.
    x180_overlap
        Overlap in ns between the control X180 and each adjacent CR lobe.
    amplitude_range
        Optional initial amplitude grid. Defaults to 17 points around the
        predicted amplitude.
    rotary_multiple
        Rotary drive rate relative to the characterized ZX rate.
    adiabatic_safe_factor
        Fraction of the qubit detuning used to limit the CR drive rate.
    max_amplitude
        Additional upper bound on CR drive amplitude, at most one. The sweep
        also limits the sum of simultaneous drive magnitudes on each shared output.
    max_expansions
        Maximum number of times to extend a boundary-limited sweep. Each
        extension adds at most 17 amplitudes.
    n_shots
        Shots per sequence for both the amplitude sweep and the optional
        Stark Ramsey measurement.
    shot_interval
        Time between shots in ns.
    stark_compensation
        Measure the Stark shift at the estimated CR amplitude or the output
        limit, whichever is lower. The amplitude sweep can extend above the
        Ramsey reference up to the output limit. Disabled by default.
    stark_flattop_lengths
        Optional CR flat-top sweep in ns for the Stark Ramsey measurement.
    store_params
        Update the experiment's calibration note and save it to disk on success.
    plot
        Display fit diagnostics and, on success, the calibrated parameters,
        available coherence estimate, and final pulse waveform.

    Returns
    -------
    Result
        Measurement data and diagnostic figures. An accepted fit has
        `success=True` and includes the fitted amplitude and pulse schedule.
        A rejected fit has `success=False` and includes a `message`.

    Raises
    ------
    OSError
        If the calibration cannot be verified on disk after saving.

    Notes
    -----
    Run this calibration with the CR characterization entry produced by
    `obtain_cr_params`. The ZX90 gate calibration also writes to that entry.
    """
    if not math.isfinite(adiabatic_safe_factor) or adiabatic_safe_factor <= 0:
        raise ValueError("adiabatic_safe_factor must be finite and positive.")
    if not 0 < max_amplitude <= 1:
        raise ValueError("max_amplitude must be in (0, 1].")
    if (
        isinstance(max_expansions, bool)
        or not isinstance(max_expansions, int)
        or max_expansions < 0
    ):
        raise ValueError("max_expansions must be a nonnegative integer.")

    pair = exp.ctx.cr_pair(cr_label)
    control, target = pair
    pi = _control_pi(exp, control)
    params, predicted = _initial_params(
        exp,
        cr_label,
        target,
        duration=duration,
        x180_overlap=x180_overlap,
        rotary_multiple=rotary_multiple,
    )
    detuning = abs(exp.ctx.qubits[control].frequency - exp.ctx.qubits[target].frequency)
    adiabatic_limit = exp.pulse.calc_control_amplitude(
        control, adiabatic_safe_factor * detuning
    )
    if not math.isfinite(adiabatic_limit) or adiabatic_limit <= 0:
        raise ValueError("The CR amplitude limit must be finite and positive.")
    # Both swept drives scale linearly, including the DRAG quadratures.
    seed = _build_native_ecr(cr_label, pair, pi, params)
    peak = _drive_peak(seed, cr_label, target)
    if peak <= 0:
        raise ValueError("The CR and target waveforms have zero amplitude.")
    limit = min(
        max_amplitude,
        adiabatic_limit,
        params.cr_amplitude / peak,
        _shared_output_limit(exp, seed, control, params.cr_amplitude),
    )
    if limit <= 0:
        raise ValueError("The CR drive has no available output headroom.")
    sweep_center = min(predicted, limit) if stark_compensation else predicted
    pending = _initial_sweep(amplitude_range, sweep_center, limit)

    stark = None
    ramsey = None
    if stark_compensation:
        ramsey = _measure_stark(
            exp,
            cr_label,
            pair,
            params.at_amplitude(sweep_center),
            limit_amplitude=True,
            flattop_lengths=stark_flattop_lengths,
            n_shots=n_shots,
            shot_interval=shot_interval,
        )
        if not ramsey["success"]:
            return _finish_result(ramsey, plot=plot)
        stark = _StarkShift.from_entry(ramsey.data)

    def measure(amplitudes: _Array) -> _Array:
        return _measure_signals(
            exp,
            cr_label,
            pair,
            pi,
            params,
            amplitudes,
            n_shots=n_shots,
            shot_interval=shot_interval,
            stark=stark,
        )

    sweep = _sweep_amplitudes(
        measure,
        pending,
        predicted=predicted,
        limit=limit,
        max_expansions=max_expansions,
    )
    fit = sweep.fit
    figure = _calibration_figure(cr_label, sweep.amplitudes, sweep.signals, fit)
    ramsey_figures = ramsey.figures if ramsey is not None else None
    figures = {
        f"stark_{key}": diagnostic for key, diagnostic in (ramsey_figures or {}).items()
    }
    data: dict[str, object] = {
        "predicted_cr_amplitude": predicted,
        "amplitude_range": sweep.amplitudes,
        "signals": dict(zip(_REPETITIONS, sweep.signals, strict=True)),
        "expansion_count": sweep.expansions,
        "stark_ramsey": ramsey,
    }
    if sweep.error is not None or fit is None:
        message = sweep.error or "No amplitude fit was produced."
        rejected = _rejected_result(data, message, figure, figures or None)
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
        "stark_shift": None if stark is None else asdict(stark),
    }
    if store_params:
        _save_calibration(exp.ctx.calib_note, cr_label, entry)
    if stark is not None:
        plain = _build_native_ecr(cr_label, pair, pi, calibrated)
        dt = pi.sampling_period
        figures["stark_compensation"] = _compensation_figure(
            plain,
            schedule,
            cr_label,
            control,
            stark,
            round((params.duration - params.x180_overlap) / dt),
            pi.length,
            dt,
        )
    data.update(
        success=True,
        native_ecr_calibration=entry,
        pulse_schedule=schedule,
        root=fit.amplitude,
        fitted_signals=dict(zip(_REPETITIONS, fit.curves, strict=True)),
        angle_slope=fit.slope,
        contrasts=dict(zip(_REPETITIONS, fit.contrasts, strict=True)),
    )
    result = Result(data=data, figure=figure, figures=figures or None)
    if plot:
        _print_calibrated_parameters(exp, pair, calibrated, schedule.duration)
    _finish_result(result, plot=plot)
    if plot:
        try:
            schedule.plot(
                title=f"Native ECR sequence ({cr_label})", show_physical_pulse=True
            )
        except Exception:
            logger.warning("Could not display the native ECR waveform.", exc_info=True)
    return result


def _print_calibrated_parameters(
    exp: Experiment, pair: tuple[str, str], params: _PulseParams, gate_time: float
) -> None:
    """Report the calibrated waveform and its coherence-limited fidelity."""
    print("Calibrated CR parameters:")
    for label, value in (
        ("CR duration", params.duration),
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

    control, target = pair
    try:
        loader = exp.ctx.system_manager.config_loader
        t1_data = loader.load_param_data("t1")
        t2_data = loader.load_param_data("t2_echo")
        t1 = (float(t1_data[control]), float(t1_data[target]))
        t2 = (float(t2_data[control]), float(t2_data[target]))
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return
    if not all(math.isfinite(time) and time > 0 for time in (*t1, *t2)):
        return
    fidelity = calc_2q_gate_coherence_limit(gate_time=gate_time, t1=t1, t2=t2)[
        "fidelity"
    ]
    print("\nNative ECR coherence limit:")
    print(f"  Gate time       : {gate_time:g} ns")
    print(f"  T1 (control)    : {t1[0] / 1000:.1f} μs")
    print(f"  T1 (target)     : {t1[1] / 1000:.1f} μs")
    print(f"  T2 (control)    : {t2[0] / 1000:.1f} μs")
    print(f"  T2 (target)     : {t2[1] / 1000:.1f} μs")
    print(f"  Coherence limit : {100 * fidelity:.2f} %")


def _compensate_pi(pi: Waveform, cr_window: _IQ, reference: _StarkShift) -> Waveform:
    """Phase-modulate the complete calibrated X180, including its DRAG quadrature."""
    if reference.shift_ghz == 0 or not np.any(cr_window):
        return pi
    dt = pi.sampling_period
    cycles = dt * np.r_[0.0, np.cumsum(reference.frequency_shift(cr_window))]
    edges = np.arange(cycles.size)
    midpoint = np.interp(edges[-1] / 2, edges, cycles)
    sample_centers = (cycles[:-1] + cycles[1:]) / 2
    # A positive RF phase slope is a negative Qubex envelope phase slope.
    phase = -math.tau * (sample_centers - midpoint)
    return Arbitrary(pi.values * np.exp(1j * phase), sampling_period=dt)


def _control_pi(exp: Experiment, control: str) -> Waveform:
    """Resolve the calibrated control X180 on the experiment's pulse grid."""
    pulse = exp.pulse.x180(control)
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
    if np.max(np.abs(samples)) > 1.0 + 1e-12:
        raise ValueError("The control X180 exceeds the pulse amplitude limit of one.")
    return pulse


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
    duration, ramp, overlap = params.duration, params.ramptime, params.x180_overlap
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
    cr_waveform = FlatTop(
        duration=duration,
        tau=params.ramptime,
        amplitude=params.cr_amplitude,
        phase=params.cr_phase,
        beta=params.cr_beta or None,
        type="RaisedCosine",
    )
    target_waveform = FlatTop(
        duration=duration,
        tau=params.ramptime,
        amplitude=float(abs(cancel)),
        phase=float(np.angle(cancel)),
        beta=params.cancel_beta or None,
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
        # This envelope upper bound also covers the alternate CR phase in IRB.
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
    xy_figure = make_figure()
    for index, state in enumerate(("g", "e")):
        for axis_index, axis in enumerate(("X", "Y")):
            xy_figure.add_scatter(
                x=lengths, y=xy[index, axis_index], name=f"{axis} ({state})"
            )
    xy_figure.update_layout(
        title="Control XY Ramsey",
        xaxis_title="CR flat-top length (ns)",
        yaxis_title="Bloch component",
    )
    contrast_figure = make_figure()
    contrast_figure.add_scatter(x=lengths, y=contrast, name="Averaged contrast")
    contrast_figure.update_layout(
        title="CR Ramsey contrast",
        xaxis_title="CR flat-top length (ns)",
        yaxis_title="|Mean complex signal|",
    )
    figures = {"xy": xy_figure, "contrast": contrast_figure}
    data: dict[str, object] = {
        "reference_amplitude": amplitude,
        "flattop_lengths": lengths,
        "xy": xy,
        "average_signal": signal,
        "contrast": contrast,
    }

    if not np.all(np.isfinite(signal)) or np.min(contrast) < _MIN_RAMSEY_CONTRAST:
        return _rejected_result(
            data,
            "The averaged CR Ramsey signal has insufficient contrast.",
            contrast_figure,
            figures,
        )
    steps = np.angle(signal[1:] * signal[:-1].conj())
    if np.any(np.abs(steps) >= np.pi - _RAMSEY_PHASE_MARGIN):
        return _rejected_result(
            data,
            "CR Ramsey phase steps approach the unwrap limit. Use shorter steps.",
            contrast_figure,
            figures,
        )

    bloch_phase = np.unwrap(np.angle(signal))
    phase = -bloch_phase
    centered_lengths = lengths - np.mean(lengths)
    phase_mean = np.mean(phase)
    length_sum_squares = float(centered_lengths @ centered_lengths)
    slope = float(centered_lengths @ (phase - phase_mean)) / length_sum_squares
    fitted = slope * centered_lengths + phase_mean
    residuals = phase - fitted
    phase_figure = make_figure()
    phase_figure.add_scatter(x=lengths, y=phase, mode="markers", name="Unwrapped")
    phase_figure.add_scatter(x=lengths, y=fitted, name="Linear fit")
    phase_figure.update_layout(
        title="CR Ramsey phase in the drive convention",
        xaxis_title="CR flat-top length (ns)",
        yaxis_title="Phase (rad)",
    )
    figures["phase"] = phase_figure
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
    reference = _StarkShift(
        slope / math.tau, amplitude, math.sqrt(slope_variance) / math.tau
    )

    return Result(
        data={**data, **asdict(reference), "success": True},
        figure=phase_figure,
        figures=figures,
    )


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
    window = float(lengths[-1] + ramp_duration)
    tones = [_cr_lobes(params, float(length + ramp_duration)) for length in lengths]
    control, target = pair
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
    rabi = exp.pulse.rabi_params[control]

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
            # Match the normal final-readout alignment and guard on QuEL-1.
            start = math.ceil(end / word) * word if word is not None else end
            delay = start - end + profile.final_readout_guard_duration_ns
            if delay > 0:
                schedule.add(read_label, Blank(delay))
            schedule.add(read_label, readout)
        return schedule

    exp.ctx.reset_awg_and_capunits(qubits={control, target})
    sweep = get_shared_async_bridge(key="experiment").run_without_timeout(
        lambda: exp.measurement_service.run_sweep_measurement(
            sequence,
            sweep_values=np.arange(4 * len(lengths)),
            n_shots=n_shots,
            shot_interval=shot_interval,
            shot_averaging=True,
            time_integration=True,
            state_classification=False,
            final_measurement=False,
        )
    )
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
    duration: float | None,
    x180_overlap: float,
    rotary_multiple: float,
) -> tuple[_PulseParams, float]:
    """Use the CR characterization to seed the native gate and amplitude sweep."""
    cr = exp.ctx.calib_note.get_cr_param(
        cr_label, valid_days=exp.ctx.calibration_valid_days
    )
    if cr is None:
        raise ValueError(
            f"No valid CR parameters for {cr_label!r}. Run obtain_cr_params first."
        )
    amplitude, rate, ramp = cr["cr_amplitude"], cr["zx_rotation_rate"], cr["ramptime"]
    if not all(math.isfinite(value) and value > 0 for value in (amplitude, rate)):
        raise ValueError(
            "CR amplitude and ZX rotation rate must be finite and positive."
        )
    if not math.isfinite(ramp) or ramp < 0:
        raise ValueError("The CR ramp time must be finite and nonnegative.")
    if duration is None:
        dt = get_sampling_period()
        unit = _DURATION_UNIT if is_sampling_period_multiple(_DURATION_UNIT, dt) else dt
        estimate = max(2 * ramp, ramp + 1 / (8 * amplitude * rate))
        duration = math.ceil(estimate / unit) * unit
    if not math.isfinite(duration) or duration <= ramp:
        raise ValueError("The CR lobe duration must exceed the ramp time.")
    if not math.isfinite(rotary_multiple) or rotary_multiple < 0:
        raise ValueError("rotary_multiple must be finite and nonnegative.")
    params = _PulseParams(
        duration=duration,
        ramptime=ramp,
        x180_overlap=x180_overlap,
        cr_amplitude=amplitude,
        cr_phase=cr["cr_phase"],
        cr_beta=cr["cr_beta"],
        cancel_amplitude=cr["cancel_amplitude"],
        cancel_phase=cr["cancel_phase"],
        cancel_beta=cr["cancel_beta"],
        rotary_amplitude=exp.pulse.calc_control_amplitude(
            target, amplitude * rate * rotary_multiple
        ),
    )
    return params, 1 / (8 * rate * (duration - ramp))


def _initial_sweep(
    amplitude_range: ArrayLike | None, center: float, limit: float
) -> _Array:
    """Validate an explicit sweep or place the default grid around the estimate."""
    if amplitude_range is None:
        if center > limit:
            raise ValueError(
                "The predicted CR amplitude exceeds the sweep limit. Increase duration."
            )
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
    for repetition in _REPETITIONS:
        responses = []
        for state in ("0", "1"):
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
            if response.shape != amplitudes.shape or not np.all(np.isfinite(response)):
                raise ValueError(
                    "The Z sweep must produce one finite measurement per amplitude."
                )
            responses.append(response)
        signals.append((responses[0] - responses[1]) / 2)
    return np.asarray(signals)


@dataclass(frozen=True)
class _Fit:
    """Shared rotation fit for the repeated-gate signals."""

    amplitude: float
    slope: float
    contrasts: _Array
    curves: _Array
    boundary: _Side | None


@dataclass(frozen=True)
class _AmplitudeSweep:
    """Measurements and the last fit available after the search."""

    amplitudes: _Array
    signals: _Array
    expansions: int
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

    low, high = amplitudes[0], amplitudes[-1]
    slope = np.pi / (2 * predicted)
    fit = least_squares(
        residual,
        [np.clip(predicted, low, high), slope, 0.8, 0.8, 0.8],
        bounds=([low, 0, 0, 0, 0], [high, 4 * slope, 1.2, 1.2, 1.2]),
    )
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise ValueError(f"Repeated-gate fit failed: {fit.message}")
    if fit.active_mask[1] or np.linalg.matrix_rank(fit.jac) < fit.x.size:
        raise ValueError(
            "The repeated-gate fit could not resolve the rotation slope and contrasts."
        )

    root = float(fit.x[0])
    boundary: _Side | None = None
    if fit.active_mask[0] < 0 or root <= (low + amplitudes[1]) / 2:
        boundary = "lower"
    elif fit.active_mask[0] > 0 or root >= (high + amplitudes[-2]) / 2:
        boundary = "upper"
    return _Fit(root, float(fit.x[1]), fit.x[2:], model(fit.x), boundary)


def _extra_points(amplitudes: _Array, side: _Side, limit: float) -> _Array:
    """Extend by half the span, coarsening unusually dense boundary grids."""
    if side == "upper" and amplitudes[-1] >= limit:
        return amplitudes[:0]
    local_step = (
        amplitudes[-1] - amplitudes[-2]
        if side == "upper"
        else amplitudes[1] - amplitudes[0]
    )
    half_span = (amplitudes[-1] - amplitudes[0]) / 2
    step = max(local_step, half_span / _SWEEP_POINTS)
    count = max(1, math.ceil(half_span / step - 1e-12))
    offsets = step * np.arange(1, count + 1)
    if side == "upper":
        candidates = amplitudes[-1] + offsets
        if candidates[-1] > limit:
            return np.r_[candidates[candidates < limit], limit]
        return candidates
    candidates = amplitudes[0] - offsets
    return candidates[candidates > 0][::-1]


def _sweep_amplitudes(
    measure: Callable[[_Array], _Array],
    amplitudes: _Array,
    *,
    predicted: float,
    limit: float,
    max_expansions: int,
) -> _AmplitudeSweep:
    """Refine the fit at a boundary using only new amplitudes."""
    signals = measure(amplitudes)
    expansions = 0
    while True:
        try:
            fit = _fit_signals(amplitudes, signals, predicted)
        except ValueError as exc:
            return _AmplitudeSweep(amplitudes, signals, expansions, None, str(exc))
        if fit.boundary is None:
            return _AmplitudeSweep(amplitudes, signals, expansions, fit)

        can_expand = expansions < max_expansions
        extra = (
            _extra_points(amplitudes, fit.boundary, limit)
            if can_expand
            else amplitudes[:0]
        )
        if not extra.size:
            reason = (
                "the CR amplitude bounds leave no additional points"
                if can_expand
                else "the expansion limit was reached"
            )
            message = f"The fitted amplitude remains on the {fit.boundary} sweep boundary ({reason})."
            return _AmplitudeSweep(amplitudes, signals, expansions, fit, message)
        try:
            measured = measure(extra)
        except ValueError as exc:
            return _AmplitudeSweep(amplitudes, signals, expansions, fit, str(exc))
        amplitudes = np.concatenate((amplitudes, extra))
        order = np.argsort(amplitudes)
        amplitudes = amplitudes[order]
        signals = np.concatenate((signals, measured), axis=1)[:, order]
        expansions += 1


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


def _compensation_figure(
    plain: PulseSchedule,
    corrected: PulseSchedule,
    cr_label: str,
    control: str,
    reference: _StarkShift,
    pi_start: int,
    pi_length: int,
    dt: float,
) -> Figure:
    """Compare CR and ge IQ and their frequency offsets from the carrier."""
    cr = plain.get_sampled_sequence(cr_label)
    ge = plain.get_sampled_sequence(control)
    compensated = corrected.get_sampled_sequence(control)
    times = (np.arange(cr.size) + 0.5) * dt
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "CR I/Q, both settings",
            "Control ge I/Q",
            "Instantaneous frequency offset",
        ),
    )
    for name, iq, row in (
        ("CR", cr, 1),
        ("ge", ge, 2),
        ("ge compensated", compensated, 2),
    ):
        for component, values in (("I", iq.real), ("Q", iq.imag)):
            figure.add_scatter(
                x=times, y=values, name=f"{name} {component}", row=row, col=1
            )
        product = iq[1:] * iq[:-1].conj()
        frequency = -1e3 * np.angle(product) / (2 * np.pi * dt)
        frequency[np.abs(product) <= 1e-16] = np.nan
        figure.add_scatter(
            x=(times[1:] + times[:-1]) / 2,
            y=frequency,
            name=f"{name} frequency",
            row=3,
            col=1,
        )
    window = slice(pi_start, pi_start + pi_length)
    figure.add_scatter(
        x=times[window],
        y=1e3 * reference.frequency_shift(cr[window]),
        name="Predicted Stark shift",
        row=3,
        col=1,
    )
    figure.update_yaxes(title_text="MHz", row=3, col=1)
    figure.update_xaxes(title_text="Time (ns)", row=3, col=1)
    figure.update_layout(height=780)
    return figure


def _rejected_result(
    data: Mapping[str, object],
    message: str,
    figure: Figure,
    figures: Mapping[str, Figure] | None,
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
    """Display each requested diagnostic once and retain all figures."""
    if plot:
        if result.figure is not None:
            _show_figure(result.figure)
        for diagnostic in (result.figures or {}).values():
            if diagnostic is not result.figure:
                _show_figure(diagnostic)
    return result


def _show_figure(figure: Figure) -> None:
    """Keep the result usable if Plotly cannot display a figure."""
    try:
        figure.show()
    except Exception:
        logger.warning("Could not display the native ECR figure.", exc_info=True)


def _save_calibration(
    note: CalibrationNote, cr_label: str, entry: dict[str, object]
) -> None:
    """Update the note and confirm its save produced the calibration on disk."""
    note.put_property(_NOTE_KEY, cr_label, entry)
    note.save()
    saved = CalibrationNote(note.chip_id, file_path=note.file_path).get_property(
        _NOTE_KEY, cr_label
    )
    if saved is None or any(saved.get(key) != value for key, value in entry.items()):
        raise OSError(
            f"Native ECR calibration for {cr_label!r} could not be saved to {note.file_path}."
        )
