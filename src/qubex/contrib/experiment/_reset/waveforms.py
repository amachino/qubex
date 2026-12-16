"""Shared timing and waveform assembly for reset pulses."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from qxpulse import Blank, FlatTop, PulseArray, PulseChannel, PulseSchedule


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


def _drive_pulse(
    duration: float, ramp: float, sampling_period: float, *, amplitude: float = 1.0
) -> FlatTop:
    """Build the envelope used by the reset drive."""
    return FlatTop(
        duration=duration,
        tau=ramp,
        amplitude=amplitude,
        type="RaisedCosine",
        sampling_period=sampling_period,
    )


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
                    _drive_pulse(
                        drive,
                        ramp,
                        sampling_period,
                        amplitude=tone.amplitude,
                    ).detuned(tone.detuning_ghz),
                )
            if wait:
                schedule.add(tone.label, Blank(wait, sampling_period=sampling_period))
            schedule.set_frequency(tone.label, tone.carrier_ghz)
    return schedule
