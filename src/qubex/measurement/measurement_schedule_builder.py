"""Builder for measurement pulse schedules."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

from qxpulse import PulseArray, PulseChannel, PulseSchedule, RampType, prepend_reset

from qubex.system import ControlParameters, Mux, Target, TargetRegistry

from .measurement_constraint_profile import MeasurementConstraintProfile
from .measurement_pulse_factory import MeasurementPulseFactory
from .models.capture_schedule import Capture, CaptureSchedule
from .models.measurement_schedule import MeasurementSchedule

CapturePlacement = Literal["pulse_aligned", "entire_schedule"]


class MeasurementScheduleBuilder:
    """Build hardware-ready measurement schedules for execution."""

    def __init__(
        self,
        *,
        control_params: ControlParameters,
        pulse_factory: MeasurementPulseFactory,
        targets: Mapping[str, Target],
        mux_dict: Mapping[str, Mux],
        target_registry: TargetRegistry | None = None,
        sampling_period: float | None = None,
        constraint_profile: MeasurementConstraintProfile | None = None,
    ) -> None:
        self._control_params = control_params
        self._pulse_factory = pulse_factory
        self._targets = targets
        self._mux_dict = mux_dict
        self._target_registry = target_registry or TargetRegistry()
        if constraint_profile is None:
            if sampling_period is None:
                constraint_profile = MeasurementConstraintProfile.quel1()
            else:
                constraint_profile = MeasurementConstraintProfile.quel1(
                    sampling_period_ns=sampling_period
                )
        self._constraint_profile = constraint_profile

    def _resolve_qubit_label(self, target_label: str) -> str:
        """Resolve qubit label using target registry (legacy fallback enabled)."""
        resolver = self._target_registry.resolve_qubit_label
        try:
            return str(resolver(target_label, allow_legacy=True))
        except TypeError:
            return str(resolver(target_label))

    def _resolve_read_label(self, target_label: str) -> str:
        """Resolve readout label using target registry (legacy fallback enabled)."""
        resolver = self._target_registry.resolve_read_label
        try:
            return str(resolver(target_label, allow_legacy=True))
        except TypeError:
            return str(resolver(target_label))

    @property
    def sampling_period(self) -> float:
        """Return sampling period (ns) used for capture-time conversion."""
        return self._constraint_profile.sampling_period_ns

    @property
    def constraint_profile(self) -> MeasurementConstraintProfile:
        """Return the backend constraint profile used by this builder."""
        return self._constraint_profile

    def _empty_schedule(
        self, source: PulseSchedule, extra_labels: Sequence[str] = ()
    ) -> PulseSchedule:
        """Preserve channel metadata on the backend grid during assembly."""
        frequencies = source.get_frequencies()
        targets = source.get_targets()
        frames = source.get_frames()
        return PulseSchedule(
            [
                PulseChannel(
                    label,
                    sequence=PulseArray(sampling_period=self.sampling_period),
                    frequency=frequencies.get(label),
                    target=targets.get(label),
                    frame=frames.get(label),
                )
                for label in dict.fromkeys([*source.labels, *extra_labels])
            ]
        )

    def _apply_frequency_overrides(
        self,
        *,
        schedule: PulseSchedule,
        body: PulseSchedule,
        frequencies: dict[str, float] | None,
        shot_prefix: PulseSchedule | None,
    ) -> None:
        """Apply frequency overrides while preserving calibrated reset carriers."""
        if not frequencies and shot_prefix is None:
            return

        frequencies = dict(frequencies or {})
        known_labels = set(schedule.labels)
        unknown_labels = sorted(set(frequencies) - known_labels)
        if unknown_labels:
            joined = ", ".join(f"`{label}`" for label in unknown_labels)
            raise ValueError(f"Unknown frequency override target(s): {joined}.")

        reset_carriers = (
            shot_prefix.get_frequencies() if shot_prefix is not None else {}
        )
        # A shared channel has one carrier for the whole shot. Include the
        # configured default only if the body actually drives that channel.
        body_carriers = body.get_frequencies()
        for label, carrier in reset_carriers.items():
            if carrier is None or label in frequencies or label not in body_carriers:
                continue
            default = self._targets[label].frequency
            if body_carriers[label] is None and default != carrier:
                if body.get_sampled_sequence(label).any():
                    frequencies[label] = default

        resolved: dict[str, float] = {}
        for label, frequency in frequencies.items():
            value = float(frequency)
            if not math.isfinite(value):
                raise ValueError(f"Frequency override for `{label}` must be finite.")
            carrier = reset_carriers.get(label)
            if carrier is None:
                resolved[label] = value
            # GHz conversion can introduce roundoff for the same physical carrier.
            elif not math.isclose(value, carrier, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"Frequency override conflicts with the shot prefix for {label!r} "
                    f"(reset {carrier} GHz, experiment {value} GHz)."
                )

        schedule.set_frequencies(resolved)

    def build(
        self,
        *,
        schedule: PulseSchedule,
        shot_prefix: PulseSchedule | None = None,
        frequencies: dict[str, float] | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_ramp_time: float | None = None,
        readout_ramp_type: RampType | None = None,
        readout_drag_coeff: float | None = None,
        readout_amplification: bool | None = None,
        final_measurement: bool | None = None,
        capture_placement: CapturePlacement | None = None,
        capture_targets: list[str] | None = None,
        plot: bool | None = None,
    ) -> MeasurementSchedule:
        """Build an execution-ready measurement schedule from user inputs."""
        if readout_amplification is None:
            readout_amplification = False
        if final_measurement is None:
            final_measurement = False
        if capture_placement is None:
            capture_placement = "pulse_aligned"
        if plot is None:
            plot = False

        if not schedule.is_valid():
            raise ValueError("Invalid pulse schedule.")

        if readout_amplitudes is None:
            readout_amplitudes = self._control_params.readout_amplitude
        else:
            # Accept both qubit labels (e.g. Q00) and readout labels (e.g. RQ00).
            readout_amplitudes = {
                self._resolve_read_label(label): amplitude
                for label, amplitude in readout_amplitudes.items()
            }

        if final_measurement:
            readout_targets = list(
                dict.fromkeys(
                    self._resolve_read_label(label)
                    for label in schedule.labels
                    if not self._targets[label].is_pump
                )
            )
        else:
            readout_targets = [
                label for label in schedule.labels if self._targets[label].is_read
            ]

        body = schedule
        if shot_prefix is not None and shot_prefix.labels:
            # Defer the shared carrier check to _apply_frequency_overrides
            # when a temporary setting supersedes the body's own frequency.
            if frequencies:
                overridden = set(frequencies).intersection(
                    body.labels, shot_prefix.labels
                )
                if any(body.get_frequency(label) is not None for label in overridden):
                    schedule = body.copy()
                    schedule.set_frequencies(dict.fromkeys(overridden))
            schedule = self._prepend_shot_prefix(schedule, shot_prefix)
        elif not final_measurement:
            # Padding and carrier overrides must not modify a reusable shot body.
            schedule = schedule.copy()

        if final_measurement:
            sequence_duration = schedule.duration
            word_duration = self.constraint_profile.word_duration_ns
            if (
                self.constraint_profile.enforce_word_alignment
                and word_duration is not None
            ):
                sequence_duration = (
                    math.ceil(sequence_duration / word_duration) * word_duration
                )
            if self.constraint_profile.final_readout_guard_duration_ns > 0.0:
                # QuEL-1 capture start can drift by one block at runtime.
                # Keep one block blank before appended final readout so it
                # does not overlap trailing control even when that happens.
                sequence_duration += (
                    self.constraint_profile.final_readout_guard_duration_ns
                )
            with self._empty_schedule(schedule, readout_targets) as ps:
                ps.call(schedule)
                ps.pad(total_duration=sequence_duration)
                for target in readout_targets:
                    ps.add(
                        target,
                        self._pulse_factory.readout_pulse(
                            target=target,
                            duration=readout_duration,
                            amplitude=readout_amplitudes.get(target),
                            pre_margin=readout_pre_margin,
                            post_margin=readout_post_margin,
                            ramp_time=readout_ramp_time,
                            ramp_type=readout_ramp_type,
                            drag_coeff=readout_drag_coeff,
                        ),
                    )
            schedule = ps

        if capture_targets is None:
            capture_targets = list(readout_targets)

        if capture_placement == "pulse_aligned" and not readout_targets:
            raise ValueError("No readout targets in the pulse schedule.")
        if capture_placement == "entire_schedule" and not capture_targets:
            raise ValueError(
                "No capture targets specified for entire-schedule capture placement."
            )

        if self.constraint_profile.require_workaround_capture:
            schedule.pad(
                total_duration=schedule.duration
                + self.constraint_profile.extra_capture_duration_ns,
                pad_side="left",
            )

        block_duration = self.constraint_profile.block_duration_ns
        if (
            self.constraint_profile.enforce_block_alignment
            and block_duration is not None
        ):
            sequence_duration = (
                math.ceil(schedule.duration / block_duration) * block_duration
            )
            schedule.pad(total_duration=sequence_duration, pad_side="right")

        if readout_amplification:
            muxes = []
            for target in readout_targets:
                qubit_label = self._resolve_qubit_label(target)
                mux = self._mux_dict[qubit_label]
                if mux not in muxes:
                    muxes.append(mux)
            with self._empty_schedule(schedule) as ps_with_pumps:
                ps_with_pumps.call(schedule)
                for mux in muxes:
                    if shot_prefix is not None and mux.label in shot_prefix.labels:
                        raise ValueError(
                            f"Shot prefix channel {mux.label!r} conflicts with automatic readout amplification."
                        )
                    pump_amplitude = self._control_params.get_pump_amplitude(mux.index)
                    ps_with_pumps.add(
                        mux.label,
                        self._pulse_factory.pump_pulse(
                            mux_index=mux.index,
                            duration=schedule.duration,
                            amplitude=pump_amplitude,
                            ramp_time=readout_ramp_time,
                            ramp_type=readout_ramp_type,
                        ),
                    )

            if not ps_with_pumps.is_valid():
                raise ValueError("Invalid pulse schedule with pump pulses.")
            schedule = ps_with_pumps

        self._apply_frequency_overrides(
            schedule=schedule,
            body=body,
            frequencies=frequencies,
            shot_prefix=shot_prefix,
        )

        if plot:
            schedule.plot()

        capture_schedule = self._build_capture_schedule(
            schedule=schedule,
            readout_targets=readout_targets,
            capture_targets=capture_targets,
            capture_placement=capture_placement,
        )

        return MeasurementSchedule(
            pulse_schedule=schedule,
            capture_schedule=capture_schedule,
        )

    def _prepend_shot_prefix(
        self,
        schedule: PulseSchedule,
        prefix: PulseSchedule,
    ) -> PulseSchedule:
        """Prepend a drive block on the backend sampling grid."""
        for label in prefix.labels:
            if label not in self._targets:
                raise ValueError(f"Unknown shot prefix channel {label!r}.")
            if self._targets[label].is_read:
                raise ValueError(f"Shot prefix cannot drive readout channel {label!r}.")

        combined = prepend_reset(schedule, reset=prefix)
        period = combined.get_sequence(combined.labels[0], copy=False).sampling_period
        if period != self.sampling_period:
            raise ValueError(
                "The shot prefix and body sampling period must match the backend."
            )
        return combined

    def _build_capture_schedule(
        self,
        *,
        schedule: PulseSchedule,
        readout_targets: list[str],
        capture_targets: list[str],
        capture_placement: CapturePlacement,
    ) -> CaptureSchedule:
        """Build a capture schedule for pulse-aligned or entire-schedule placement."""
        captures: list[Capture] = []
        workaround_duration = self.constraint_profile.workaround_capture_duration_ns

        if capture_placement == "entire_schedule":
            full_capture_start = 0.0
            full_capture_duration = schedule.duration
            if self.constraint_profile.require_workaround_capture:
                full_capture_start = self.constraint_profile.extra_capture_duration_ns
                full_capture_duration = max(0.0, schedule.duration - full_capture_start)
            for target in capture_targets:
                if self.constraint_profile.require_workaround_capture:
                    captures.append(
                        Capture(
                            channels=[target],
                            start_time=0.0,
                            duration=workaround_duration,
                            is_workaround=True,
                        )
                    )
                if full_capture_duration > 0.0:
                    captures.append(
                        Capture(
                            channels=[target],
                            start_time=full_capture_start,
                            duration=full_capture_duration,
                        )
                    )
            return CaptureSchedule(captures=captures)

        readout_ranges = schedule.get_pulse_ranges(readout_targets)

        for target in readout_targets:
            ranges = readout_ranges.get(target, [])
            if not ranges:
                continue

            if self.constraint_profile.require_workaround_capture:
                # Keep workaround capture only for strict backends that require it.
                captures.append(
                    Capture(
                        channels=[target],
                        start_time=0.0,
                        duration=workaround_duration,
                        is_workaround=True,
                    )
                )
            captures.extend(
                [
                    Capture(
                        channels=[target],
                        start_time=rng.start * self.sampling_period,
                        duration=len(rng) * self.sampling_period,
                    )
                    for rng in ranges
                ]
            )

        return CaptureSchedule(captures=captures)
