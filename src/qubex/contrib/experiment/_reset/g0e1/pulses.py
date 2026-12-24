"""Prepare a saved g0e1 reset in a configured QuEL-1 or QuEL-3 session."""

from __future__ import annotations

import math
from pathlib import Path

from qxpulse import PulseSchedule, Waveform

from qubex.backend.quel1 import Quel1BackendController
from qubex.backend.quel1.quel1_backend_constants import AWG_SAFE_MAX_HZ
from qubex.backend.quel3 import Quel3BackendController
from qubex.backend.quel3.models import InstrumentSpec
from qubex.contrib.experiment._reset.quel3 import (
    _prepare_reset_targets,
    _validate_instrument,
)
from qubex.contrib.experiment._reset.waveforms import (
    _build_drive_block,
    _grid_duration,
    _ResetTone,
)
from qubex.experiment import Experiment
from qubex.experiment.experiment_exceptions import CalibrationMissingError
from qubex.system import Target, TargetType

from .configuration import (
    _MAX_IF_OFFSET_HZ,
    _validate_port_readback,
)
from .parameters import _frequency_hz, _load_reset_parameters, _ResetParameters


def prepare_g0e1_reset(
    exp: Experiment, target: str, *, path: Path | str | None = None
) -> PulseSchedule:
    """
    Prepare a g0e1 drive, resonator wait, and GE inversion from saved settings.

    Parameters
    ----------
    exp : Experiment
        Connected experiment after `configure_g0e1_reset()` on QuEL-1 or
        `configure()` on QuEL-3.
    target : str
        Active qubit with saved g0e1 settings and a calibrated GE pi pulse.
    path : Path or str or None, optional
        Version 1 calibration file. Defaults to
        `.calibration/<system_id>/g0e1_reset.yaml`.

    Returns
    -------
    PulseSchedule
        Aligned reset block at the calibrated g0e1 and GE frequencies. Pass it to
        `exp.register_reset_schedule(target, schedule)` for automatic shot insertion.

    Notes
    -----
    QuEL-1 keeps the configured g0e1 carrier and applies the calibrated offset
    in the waveform after verifying the channel assignment and oscillator settings.
    QuEL-3 registers the reset alias on the qubit's control port when needed.
    """
    backend, ge, reset_label = _configured_reset_target(exp, target)
    parameters = _load_reset_parameters(exp.config_loader.system_id, target, path)
    pi = _ge_pi_pulse(exp, ge.label)
    measurement = exp.measurement
    tone = _calibrated_reset_tone(
        exp,
        backend,
        reset_label,
        parameters.g0e1_frequency_ghz,
        parameters.g0e1_amplitude,
        measurement.sampling_period,
    )
    schedule = _build_reset_schedule(
        ge.label,
        tone,
        parameters,
        pi,
        measurement.sampling_period,
        word_length=measurement.constraint_profile.word_length_samples,
    )
    schedule.set_frequency(ge.label, ge.frequency)
    _prepare_reset_target(exp, backend, ge, reset_label, parameters.g0e1_frequency_ghz)
    return schedule


def _configured_reset_target(
    exp: Experiment, target: str
) -> tuple[Quel1BackendController | Quel3BackendController, Target, str]:
    """Resolve an active GE target and its reset label at their configured carriers."""
    backend = exp.backend_controller
    if not isinstance(backend, (Quel1BackendController, Quel3BackendController)):
        raise TypeError("g0e1 reset requires a QuEL-1 family or QuEL-3 backend.")
    if not exp.is_connected():
        raise RuntimeError(
            "Connect and configure the experiment before preparing g0e1 reset."
        )
    if target not in exp.qubit_labels:
        raise ValueError(f"Inactive g0e1 target {target!r}.")
    ge = exp.experiment_system.get_ge_target(target)
    reset_label = f"{target}-g0e1"
    conflicts = {ge.label, reset_label}.intersection(exp.ctx.frequency_overrides)
    if conflicts:
        raise ValueError(
            f"Remove temporary frequency overrides for {', '.join(sorted(conflicts))} "
            "before preparing g0e1 reset."
        )
    _frequency_hz(ge.frequency, f"GE frequency for {target}")
    return backend, ge, reset_label


def _ge_pi_pulse(exp: Experiment, label: str) -> Waveform:
    """Use a calibrated DRAG or flat-top GE pi pulse."""
    try:
        return exp.get_drag_pi_pulse(label)
    except CalibrationMissingError:
        return exp.get_pi_pulse(label)


def _validate_gef_carriers(exp: Experiment, target: str) -> str:
    """Protect the EF and readout carriers and return the EF analyzer label."""
    ef_label = exp.ctx.resolve_ef_label(target)
    labels = {ef_label, exp.ctx.resolve_read_label(target)}
    conflicts = labels.intersection(exp.ctx.frequency_overrides)
    if conflicts:
        raise ValueError(
            f"Remove temporary frequency overrides for {', '.join(sorted(conflicts))} "
            "before acquiring g0e1 reset populations."
        )
    return ef_label


def _calibrated_reset_tone(
    exp: Experiment,
    backend: Quel1BackendController | Quel3BackendController,
    reset_label: str,
    frequency_ghz: float,
    amplitude: float,
    period: float,
) -> _ResetTone:
    """Use the configured QuEL-1 carrier and place the RF offset in the waveform."""
    if not isinstance(backend, Quel1BackendController):
        return _ResetTone(reset_label, frequency_ghz, amplitude)

    reset = exp.experiment_system.gen_targets.get(reset_label)
    if reset is None:
        raise ValueError(
            f"No configured g0e1 channel for {reset_label!r}. Run configure_g0e1_reset first."
        )
    _validate_quel1_carrier(reset, frequency_ghz)
    offset = frequency_ghz - reset.frequency
    if abs(offset) >= 0.5 / period:
        raise ValueError(
            f"{reset_label!r} offset exceeds the sampled baseband. "
            "Run configure_g0e1_reset with a center closer to the calibrated frequency."
        )
    return _ResetTone(reset_label, reset.frequency, amplitude, detuning_ghz=offset)


def _prepare_reset_target(
    exp: Experiment,
    backend: Quel1BackendController | Quel3BackendController,
    ge: Target,
    reset_label: str,
    frequency: float,
) -> Target | InstrumentSpec:
    """Return the verified QuEL-1 target or the deployed QuEL-3 instrument."""
    if isinstance(backend, Quel1BackendController):
        return _verify_quel1_targets(exp, backend, ge, reset_label)

    port = ge.channel.port
    if not isinstance(port.number, int):
        raise TypeError(f"QuEL-3 GE target {ge.label!r} requires an integer port.")
    instrument = next(
        (
            spec
            for spec in backend.get_instrument_configuration().instruments
            if spec.alias == ge.label
        ),
        None,
    )
    if instrument is None:
        raise ValueError(f"No deployed GE alias {ge.label!r}. Run configure() first.")
    _validate_instrument(
        instrument, f"{port.box_id}:tx_p{port.number:02d}", ge.frequency
    )
    instruments = _prepare_reset_targets(
        exp, backend, ge.qubit, {reset_label: frequency}, control_port=port
    )
    return instruments[reset_label]


def _build_reset_schedule(
    ge_label: str,
    tone: _ResetTone,
    parameters: _ResetParameters,
    pi: Waveform,
    period: float,
    *,
    word_length: int | None,
    drive_duration_ns: float | None = None,
) -> PulseSchedule:
    """Place the GE pi pulse after the calibrated g0e1 drive and wait."""
    drive = _grid_duration(
        "drive_duration_ns",
        parameters.drive_duration_ns
        if drive_duration_ns is None
        else drive_duration_ns,
        period,
    )
    ramp = _grid_duration("ramp_duration_ns", parameters.ramp_duration_ns, period)
    wait = _grid_duration("wait_duration_ns", parameters.wait_duration_ns, period)
    if ramp == 0 or drive < 2 * ramp:
        raise ValueError(
            "g0e1 drive_duration_ns must cover two positive ramp intervals."
        )
    if pi.sampling_period != period or not pi.length:
        raise ValueError(
            f"The GE pi pulse must be nonempty and sampled at {period:g} ns."
        )

    with _build_drive_block(
        (tone,),
        drive=drive,
        ramp=ramp,
        wait=wait,
        sampling_period=period,
    ) as schedule:
        schedule.add(ge_label, pi)
    if word_length is not None:
        samples = schedule.length
        padding = -samples % word_length
        if padding:
            schedule.pad(total_duration=(samples + padding) * period)
    return schedule


def _verify_quel1_targets(
    exp: Experiment,
    backend: Quel1BackendController,
    ge: Target,
    reset_label: str,
) -> Target:
    """Verify the control port and return its configured reset target."""
    port = ge.channel.port
    reset = exp.experiment_system.gen_targets.get(reset_label)
    if (
        reset is None
        or reset.type is not TargetType.CTRL_RESET
        or reset.metadata.get("reset") != "g0e1"
        or reset.qubit != ge.qubit
        or reset.channel.port.id != port.id
        or port.n_channels not in (2, 3)
        or ge.channel.number != 0
        or reset.channel.number != port.n_channels - 1
    ):
        raise ValueError(
            f"No configured g0e1 channel for {ge.qubit!r}. Run configure_g0e1_reset first."
        )
    try:
        resources = backend.get_resource_map([ge.label, reset_label])
    except ValueError as exc:
        raise ValueError(
            f"Missing driver bindings on {ge.qubit!r}. Run configure_g0e1_reset again."
        ) from exc
    for target in (ge, reset):
        entries = resources[target.label]
        routes = [
            (
                resource["port"].box_name,
                resource["port"].port,
                resource["channel_number"],
            )
            for resource in entries
        ]
        if routes != [(port.box_id, port.number, target.channel.number)]:
            raise ValueError(
                f"Unexpected driver binding for {target.label!r}. "
                "Run configure_g0e1_reset again."
            )
        if not math.isclose(
            entries[0]["target"]["frequency"],
            target.frequency,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Driver carrier for {target.label!r} differs from the configured frequency. "
                "Run configure_g0e1_reset again."
            )
    _validate_port_readback(ge.qubit, port, backend.dump_port(port.box_id, port.number))
    _validate_quel1_carrier(ge, ge.frequency)
    return reset


def _validate_quel1_carrier(target: Target, frequency_ghz: float) -> None:
    """Check a carrier against the configured QuEL-1 AWG and IF bands."""
    carrier_hz = _frequency_hz(frequency_ghz, target.label)
    channel = target.channel
    # The planner uses Hz, while the sweep adds its offsets in GHz before conversion.
    roundoff_hz = 4 * math.ulp(carrier_hz)
    if (
        abs(carrier_hz - channel.fine_frequency) > AWG_SAFE_MAX_HZ + roundoff_hz
        or abs(carrier_hz - channel.coarse_frequency) > _MAX_IF_OFFSET_HZ + roundoff_hz
    ):
        raise ValueError(
            f"{target.label!r} at {frequency_ghz:g} GHz is outside the configured band. "
            "Run configure_g0e1_reset with the required center and sweep width."
        )
