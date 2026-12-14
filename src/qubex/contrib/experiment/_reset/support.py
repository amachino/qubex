"""Shared timing and QuEL-3 alias preparation for reset pulses."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from qxpulse import Blank, FlatTop, PulseArray, PulseChannel, PulseSchedule

from qubex.backend.quel3 import Quel3BackendController
from qubex.backend.quel3.models import InstrumentSpec
from qubex.experiment import Experiment
from qubex.system import TargetType
from qubex.system.control_system import GenPort


def _validate_instrument(
    instrument: InstrumentSpec, port_id: str, frequency_ghz: float
) -> None:
    """Check the port, role, and frequency range reported by QuEL-3."""
    alias = instrument.alias
    if instrument.port_id != port_id or instrument.role != "TRANSMITTER":
        raise ValueError(
            f"Target alias {alias!r} must be a transmitter on port {port_id!r}."
        )
    # Compare in GHz so a saved value at either endpoint survives unit conversion.
    lower = instrument.frequency_range_min_hz / 1e9
    upper = instrument.frequency_range_max_hz / 1e9
    if not lower <= frequency_ghz <= upper:
        raise ValueError(
            f"Target alias {alias!r} on {port_id!r} does not cover frequency {frequency_ghz} GHz "
            f"in its deployed range [{lower}, {upper}] GHz."
        )


def _prepare_reset_targets(
    exp: Experiment,
    backend: Quel3BackendController,
    target: str,
    frequencies: Mapping[str, float | None],
    *,
    control_port: GenPort | None = None,
) -> dict[str, InstrumentSpec]:
    """Deploy missing reset aliases and return their confirmed instruments."""
    targets = exp.experiment_system.gen_targets
    port = targets[target].channel.port if control_port is None else control_port
    if not isinstance(port.number, int):
        raise TypeError(
            f"QuEL-3 reset for {target!r} requires an integer generator port."
        )
    port_id = f"{port.box_id}:tx_p{port.number:02d}"
    instruments = {
        spec.alias: spec for spec in backend.get_instrument_configuration().instruments
    }
    missing: dict[str, float] = {}
    confirmed: dict[str, InstrumentSpec] = {}
    for label, frequency in frequencies.items():
        if frequency is None:
            continue
        registered = targets.get(label)
        if registered is not None and (
            registered.qubit != target
            or registered.type != TargetType.CTRL_RESET
            or registered.channel.port != port
        ):
            raise ValueError(
                f"Reset alias {label!r} conflicts with the target on port {port_id!r}."
            )
        instrument = instruments.get(label)
        if instrument is not None:
            _validate_instrument(instrument, port_id, frequency)
            confirmed[label] = instrument
        if registered is None or instrument is None:
            missing[label] = frequency

    for label, frequency in missing.items():
        exp.register_custom_target(
            label=label,
            frequency=frequency,
            box_id=port.box_id,
            port_number=port.number,
            qubit_label=target,
            target_type=TargetType.CTRL_RESET,
        )
        instrument = next(
            (
                spec
                for spec in backend.get_instrument_configuration().instruments
                if spec.alias == label
            ),
            None,
        )
        if instrument is None:
            raise RuntimeError(
                f"QuEL-3 deployment did not confirm reset alias {label!r}."
            )
        _validate_instrument(instrument, port_id, frequency)
        confirmed[label] = instrument
    return confirmed


def _grid_duration(name: str, duration: float, sampling_period: float) -> float:
    """Keep saved timings on the sample grid, allowing numerical roundoff."""
    if not math.isfinite(sampling_period) or sampling_period <= 0:
        raise ValueError("The backend sampling period must be finite and positive.")
    samples = duration / sampling_period
    if math.isfinite(samples):
        rounded = round(samples)
        if math.isclose(samples, rounded, rel_tol=0.0, abs_tol=1e-8):
            return rounded * sampling_period
    raise ValueError(
        f"{name} must be a multiple of the sampling period ({sampling_period:g} ns)."
    )


def _append_reset(preparation: PulseSchedule, reset: PulseSchedule) -> PulseSchedule:
    """Place the reset after preparation and preserve the reset-tone carriers."""
    with preparation.copy() as schedule:
        schedule.barrier()
        schedule.call(reset)
        schedule.set_frequencies(reset.get_frequencies())
    return schedule


@dataclass(frozen=True)
class _ResetTone:
    """Describe one reset tone and its baseband offset from a fixed carrier."""

    label: str
    carrier_ghz: float
    amplitude: float
    detuning_ghz: float = 0.0


def _build_drive_block(
    tones: Sequence[_ResetTone],
    *,
    drive: float,
    ramp: float,
    wait: float,
    sampling_period: float,
) -> PulseSchedule:
    """Build simultaneous tones on prevalidated timings and add a common wait."""
    channels = [
        PulseChannel(tone.label, sequence=PulseArray(sampling_period=sampling_period))
        for tone in tones
    ]
    with PulseSchedule(channels) as schedule:
        for tone in tones:
            if drive:
                schedule.add(
                    tone.label,
                    FlatTop(
                        duration=drive,
                        tau=ramp,
                        amplitude=tone.amplitude,
                        type="RaisedCosine",
                        sampling_period=sampling_period,
                    ).detuned(tone.detuning_ghz),
                )
            if wait:
                schedule.add(tone.label, Blank(wait, sampling_period=sampling_period))
            schedule.set_frequency(tone.label, tone.carrier_ghz)
    return schedule
