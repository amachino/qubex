"""Measurement service for experiment execution and analysis."""

from __future__ import annotations

import logging
import math
import warnings
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from itertools import product
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import numpy as np
import plotly.graph_objects as go
import qctrlvisualizer as qcv
from numpy.typing import ArrayLike, NDArray
from qxpulse import (
    Arbitrary,
    Blank,
    FlatTop,
    PhaseShift,
    Pulse,
    PulseArray,
    PulseSchedule,
    RampType,
    Waveform,
    prepend_reset,
)
from qxpulse.pulse_schedule import parallel_reset_schedules
from rich.console import Console
from tqdm import tqdm

import qubex.visualization as viz
from qubex.analysis import FitStatus, IQPlotter, fitting
from qubex.analysis.state_tomography import (
    mle_fit_density_matrix,
    plot_ghz_state_tomography,
)
from qubex.compat.deprecated_options import (
    DeprecatedOptionSpec,
    normalize_deprecated_options,
    partition_deprecated_options,
    resolve_deprecated_option,
)
from qubex.core.async_bridge import DEFAULT_TIMEOUT_SECONDS, get_shared_async_bridge
from qubex.core.sentinel import MISSING
from qubex.core.unit_converter import (
    normalize_frequencies_to_ghz,
    normalize_time_to_ns,
)
from qubex.experiment.experiment_constants import (
    CALIBRATION_SHOTS,
    CLASSIFIER_DIR,
    DEFAULT_INTERVAL,
    DEFAULT_RABI_TIME_RANGE,
    DEFAULT_SHOTS,
    HPI_DURATION,
    HPI_RAMPTIME,
)
from qubex.experiment.experiment_context import (
    ExperimentContext,
    RegisteredResetSchedule,
)
from qubex.experiment.models.experiment_result import (
    ExperimentResult,
    RabiData,
    SweepData,
)
from qubex.experiment.models.rabi_param import RabiParam
from qubex.experiment.models.result import Result
from qubex.measurement import (
    MeasurementResult,
    MeasurementResultConverter,
    MeasurementSchedule,
    MeasureResult,
    MultipleMeasureResult,
    NDSweepMeasurementResult,
    StateClassifier,
    StateClassifierGMM,
    StateClassifierKMeans,
    SweepAxes,
    SweepMeasurementResult,
    SweepPoint,
    SweepValue,
)
from qubex.measurement.measurement_schedule_builder import CapturePlacement
from qubex.system import Target, TargetRegistry
from qubex.typing import (
    FrequencyLike,
    IQArray,
    MeasurementMode,
    ParametricPulseSchedule,
    ParametricWaveformDict,
    ResetPolicy,
    TargetMap,
    TimeLike,
)

from .pulse_service import PulseService

logger = logging.getLogger(__name__)

console = Console()
T = TypeVar("T")
_RESET_POLICIES: ContextVar[tuple[tuple[MeasurementService, ResetPolicy], ...]] = (
    ContextVar("qubex_reset_policies", default=())
)


def _validate_reset_policy(reset: ResetPolicy) -> None:
    """Validate the reset policy before starting a measurement."""
    if reset not in ("off", "auto", "required"):
        raise ValueError("reset must be 'off', 'auto', or 'required'.")


def _run_async(
    factory: Callable[[], Awaitable[T]],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> T:
    """Run one awaitable factory from synchronous experiment-service APIs."""
    bridge = get_shared_async_bridge(key="experiment")
    return bridge.run(factory, timeout=timeout)


def _get_classifier_stddevs(
    classifier: StateClassifier,
) -> dict[int, float] | None:
    """Return classifier standard deviations when the implementation exposes them."""
    try:
        return classifier.stddevs
    except (AttributeError, NotImplementedError):
        return None


class MeasurementService:
    """Service for running measurement routines."""

    def __init__(
        self,
        *,
        experiment_context: ExperimentContext,
        pulse_service: PulseService,
    ):
        self._ctx = experiment_context
        self._pulse_service = pulse_service

    @property
    def ctx(self) -> ExperimentContext:
        """Return the experiment context."""
        return self._ctx

    @property
    def pulse(self) -> PulseService:
        """Return the pulse service."""
        return self._pulse_service

    @staticmethod
    def unique_in_order(labels: Sequence[str]) -> list[str]:
        """Return labels de-duplicated while preserving first appearance order."""
        return list(dict.fromkeys(labels))

    @staticmethod
    def ordered_qubit_labels(labels: Sequence[str]) -> list[str]:
        """Return qubit labels in first appearance order from target labels."""
        fallback_registry = TargetRegistry()
        return MeasurementService.unique_in_order(
            [
                fallback_registry.resolve_qubit_label(label, allow_legacy=True)
                for label in labels
            ]
        )

    def _normalize_reset_qubits(self, targets: str | Sequence[str]) -> frozenset[str]:
        """Validate and normalize the labels of an exact reset registration."""
        labels = (targets,) if isinstance(targets, str) else targets
        qubits = frozenset(labels)
        if not qubits or len(qubits) != len(labels):
            raise ValueError("Reset targets must be a nonempty set of distinct qubits.")
        unknown = qubits.difference(self.ctx.qubit_labels)
        if unknown:
            raise ValueError(f"Unknown reset qubits: {', '.join(sorted(unknown))}.")
        return qubits

    def _reset_channel_qubits(self, label: str, target: Target) -> tuple[str, ...]:
        """Resolve every qubit associated with a reset or shot channel."""
        if target.is_pump:
            return ()
        if target.is_2q:
            return self.ctx.resolve_2q_qubits(label)
        return (self.ctx.resolve_qubit_label(label),)

    def _shot_qubits(
        self, labels: Collection[str], targets: Mapping[str, Target]
    ) -> frozenset[str]:
        """Resolve the qubits participating in a shot with active reset."""
        return frozenset(
            qubit
            for label in labels
            for qubit in self._reset_channel_qubits(label, targets[label])
        )

    def register_reset_schedule(
        self, targets: str | Sequence[str], schedule: PulseSchedule
    ) -> None:
        """Register a copy of a verified reset block for a qubit set."""
        qubits = self._normalize_reset_qubits(targets)
        if not schedule.is_valid():
            raise ValueError("A reset schedule must have aligned pulse channels.")

        system = self.ctx.experiment_system
        configured_targets = self.ctx.targets
        frequency_overrides = self.ctx.frequency_overrides
        sampling_period = self.ctx.measurement.sampling_period
        stored = schedule.copy()
        reset_targets = {}
        drive_ports = set()
        for label, sequence in stored.get_sequences(copy=False).items():
            channel_target = configured_targets.get(label)
            if channel_target is None:
                raise ValueError(f"Unknown reset channel {label!r}.")
            if channel_target.is_read:
                raise ValueError(f"Reset cannot drive readout channel {label!r}.")
            if not qubits.issuperset(self._reset_channel_qubits(label, channel_target)):
                raise ValueError(
                    f"Reset channel {label!r} is outside the registered qubits "
                    f"{', '.join(sorted(qubits))}."
                )
            reset_targets[label] = channel_target

            has_drive = False
            for waveform in sequence.get_flattened_waveforms():
                if not waveform.length:
                    continue
                if waveform.sampling_period != sampling_period:
                    raise ValueError(
                        f"Reset channel {label!r} must use the backend sampling period "
                        f"({sampling_period} ns)."
                    )
                samples = waveform.values
                if not np.all(np.isfinite(samples)):
                    raise ValueError(
                        f"Reset channel {label!r} must have finite I/Q samples."
                    )
                has_drive |= bool(np.any(samples))
            frequency = stored.get_frequency(label)
            if has_drive and frequency is None:
                if label in frequency_overrides:
                    raise ValueError(
                        f"Reset channel {label!r} cannot inherit a temporary frequency. "
                        "Set its carrier on the schedule or register outside the frequency override."
                    )
                frequency = channel_target.frequency
            if frequency is not None and not math.isfinite(frequency):
                raise ValueError(f"Reset carrier for {label!r} must be finite.")
            if has_drive:
                stored.set_frequency(label, frequency)
                port = channel_target.channel.port
                drive_ports.add((port.box_id, port.number))

        if not drive_ports:
            raise ValueError("A reset schedule must contain a drive pulse.")
        self.ctx.reset_schedules[qubits] = RegisteredResetSchedule(
            system=system,
            targets=reset_targets,
            drive_ports=frozenset(drive_ports),
            schedule=stored,
        )

    def unregister_reset_schedule(self, targets: str | Sequence[str]) -> None:
        """Remove the reset for this exact qubit set, if registered."""
        self.ctx.reset_schedules.pop(self._normalize_reset_qubits(targets), None)

    @contextmanager
    def use_reset(self, policy: ResetPolicy) -> Iterator[None]:
        """Apply a reset policy in the current context for this Experiment."""
        _validate_reset_policy(policy)
        token = _RESET_POLICIES.set((*_RESET_POLICIES.get(), (self, policy)))
        try:
            yield
        finally:
            _RESET_POLICIES.reset(token)

    def _resolve_reset_policy(self, reset: ResetPolicy | None = None) -> ResetPolicy:
        """Resolve an explicit override or inherit the innermost Experiment scope."""
        if reset is not None:
            _validate_reset_policy(reset)
            return reset
        for service, policy in reversed(_RESET_POLICIES.get()):
            if service is self:
                return policy
        return "off"

    def reject_required_reset(
        self,
        operation: str,
        *,
        hint: str = 'Use exp.use_reset("off") or exp.use_reset("auto") to run without reset.',
    ) -> None:
        """Reject a required reset for an operation that cannot apply one."""
        if self._resolve_reset_policy() == "required":
            raise ValueError(f"{operation} does not support shot reset. {hint}")

    def _resolve_shot_prefix(
        self,
        body: PulseSchedule | Mapping[str, object],
        reset: ResetPolicy,
    ) -> PulseSchedule | None:
        """Select an exact reset or compose the applicable singleton resets."""
        if reset == "off":
            return None
        labels = body.labels if isinstance(body, PulseSchedule) else body
        targets = self.ctx.targets
        qubits = self._shot_qubits(labels, targets)
        if not qubits:
            if reset == "required":
                raise ValueError("Required shot reset needs at least one shot qubit.")
            return None

        exact = self._find_reset_registration(qubits, targets)
        if exact is not None:
            return exact.schedule

        single_resets = {}
        missing = []
        for qubit in sorted(qubits):
            registration = self._find_reset_registration(frozenset({qubit}), targets)
            if registration is None:
                missing.append(qubit)
            else:
                single_resets[qubit] = registration
        if missing and reset == "required":
            raise ValueError(
                f"No reset schedule is registered for {', '.join(missing)}."
            )
        if not single_resets:
            return None
        return self._parallel_shot_prefix(single_resets)

    def _find_reset_registration(
        self, qubits: frozenset[str], targets: Mapping[str, Target]
    ) -> RegisteredResetSchedule | None:
        """Return the exact registration if its system and channels still match."""
        registration = self.ctx.reset_schedules.get(qubits)
        if registration is not None:
            if registration.system is self.ctx.experiment_system and all(
                targets.get(label) is channel_target
                for label, channel_target in registration.targets.items()
            ):
                return registration
            self.ctx.reset_schedules.pop(qubits, None)
        return None

    @staticmethod
    def _parallel_shot_prefix(
        resets: Mapping[str, RegisteredResetSchedule],
    ) -> PulseSchedule:
        """Combine the resets after checking that their physical outputs are disjoint."""
        port_owners = {}
        for qubit, registration in resets.items():
            for port in registration.drive_ports:
                previous = port_owners.setdefault(port, qubit)
                if previous != qubit:
                    raise ValueError(
                        f"Parallel resets share output port {port!r} "
                        f"between {previous!r} and {qubit!r}."
                    )
        return parallel_reset_schedules(
            [registration.schedule for registration in resets.values()]
        )

    def _shot_frequency_overrides(
        self, body: PulseSchedule, prefix: PulseSchedule | None
    ) -> dict[str, float]:
        """Return active temporary carriers for channels in the shot."""
        labels = set(body.labels)
        if prefix is not None:
            labels.update(prefix.labels)
        return {
            label: frequency
            for label, frequency in self.ctx.frequency_overrides.items()
            if label in labels
        }

    def _resolve_readout_timing_defaults(
        self,
        *,
        readout_duration: float | None,
        readout_pre_margin: float | None,
        readout_post_margin: float | None,
    ) -> tuple[float, float, float]:
        """Return Experiment readout timing defaults for omitted measurement options."""
        if readout_duration is None:
            readout_duration = self.pulse.readout_duration
        if readout_pre_margin is None:
            readout_pre_margin = self.pulse.readout_pre_margin
        if readout_post_margin is None:
            readout_post_margin = self.pulse.readout_post_margin
        return readout_duration, readout_pre_margin, readout_post_margin

    def _prepare_shot_body(
        self,
        sequence: PulseSchedule | TargetMap[Waveform | IQArray],
        initial_states: Mapping[str, str] | None = None,
    ) -> PulseSchedule:
        """Build a shot body with optional state preparation and carrier metadata."""
        if isinstance(sequence, PulseSchedule):
            body = sequence
        else:
            sampling_period = self.ctx.measurement.sampling_period
            with PulseSchedule() as body:
                for target, waveform in sequence.items():
                    body.add(
                        target,
                        waveform
                        if isinstance(waveform, Waveform)
                        else Arbitrary(waveform, sampling_period=sampling_period),
                    )
        if not initial_states:
            return body

        with PulseSchedule() as preparation:
            for target, state in initial_states.items():
                if target not in self.ctx.qubit_labels:
                    raise ValueError(f"Invalid init target: {target}")
                preparation.add(target, self.pulse.get_pulse_for_state(target, state))
        return prepend_reset(body, reset=preparation)

    @classmethod
    def resolve_deprecated_option(
        cls,
        *,
        value: Any,
        deprecated_options: dict[str, Any],
        deprecated_name: str,
        replacement_name: str,
        default: Any = MISSING,
    ) -> Any:
        """Resolve a deprecated option alias and return the normalized value."""
        return resolve_deprecated_option(
            value=value,
            deprecated_options=deprecated_options,
            deprecated_name=deprecated_name,
            replacement_name=replacement_name,
            default=default,
            stacklevel=3,
        )

    @classmethod
    def resolve_shot_options(
        cls,
        *,
        n_shots: int | None,
        shot_interval: float | None,
        deprecated_options: dict[str, Any],
        n_shots_default: Any = MISSING,
        shot_interval_default: Any = MISSING,
    ) -> tuple[int | None, float | None, dict[str, Any]]:
        """Resolve deprecated shot aliases and preserve unresolved kwargs."""
        normalized, remaining = partition_deprecated_options(
            values={
                "n_shots": n_shots,
                "shot_interval": shot_interval,
            },
            deprecated_options=deprecated_options,
            specs=(
                DeprecatedOptionSpec(
                    "shots",
                    "n_shots",
                    default=n_shots_default,
                ),
                DeprecatedOptionSpec(
                    "interval",
                    "shot_interval",
                    default=shot_interval_default,
                ),
            ),
            stacklevel=4,
        )
        return normalized["n_shots"], normalized["shot_interval"], remaining

    def build_measurement_schedule(
        self,
        pulse_schedule: PulseSchedule | MeasurementSchedule,
        *,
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
        reset: ResetPolicy | None = "off",
    ) -> MeasurementSchedule:
        """Build a measurement schedule or use a prebuilt one with reset off."""
        policy = self._resolve_reset_policy(reset)
        if isinstance(pulse_schedule, MeasurementSchedule):
            if policy != "off":
                raise ValueError(
                    "Shot reset requires a PulseSchedule, received a MeasurementSchedule."
                )
            return pulse_schedule
        shot_prefix = self._resolve_shot_prefix(pulse_schedule, policy)
        if shot_prefix is not None:
            frequencies = {
                **self._shot_frequency_overrides(pulse_schedule, shot_prefix),
                **(frequencies or {}),
            }
        readout_duration, readout_pre_margin, readout_post_margin = (
            self._resolve_readout_timing_defaults(
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
            )
        )
        return self.ctx.measurement.build_measurement_schedule(
            pulse_schedule=pulse_schedule,
            shot_prefix=shot_prefix,
            frequencies=frequencies,
            readout_amplitudes=readout_amplitudes,
            readout_duration=readout_duration,
            readout_pre_margin=readout_pre_margin,
            readout_post_margin=readout_post_margin,
            readout_ramp_time=readout_ramp_time,
            readout_ramp_type=readout_ramp_type,
            readout_drag_coeff=readout_drag_coeff,
            readout_amplification=readout_amplification,
            final_measurement=final_measurement,
            capture_placement=capture_placement,
            capture_targets=capture_targets,
            plot=plot,
        )

    async def run_measurement(
        self,
        schedule: PulseSchedule | MeasurementSchedule,
        *,
        n_shots: int | None = None,
        shot_interval: TimeLike | None = None,
        shot_averaging: bool | None = None,
        time_integration: bool | None = None,
        state_classification: bool | None = None,
        frequencies: dict[str, FrequencyLike] | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: TimeLike | None = None,
        readout_pre_margin: TimeLike | None = None,
        readout_post_margin: TimeLike | None = None,
        readout_ramp_time: TimeLike | None = None,
        readout_ramp_type: RampType | None = None,
        readout_drag_coeff: float | None = None,
        readout_amplification: bool | None = None,
        final_measurement: bool | None = None,
        reset: ResetPolicy | None = None,
    ) -> MeasurementResult:
        """Run one async measurement by delegating to the measurement layer."""
        reset = self._resolve_reset_policy(reset)
        normalized_shot_interval = normalize_time_to_ns(shot_interval)
        normalized_frequencies = normalize_frequencies_to_ghz(frequencies)
        normalized_readout_duration = normalize_time_to_ns(readout_duration)
        normalized_readout_pre_margin = normalize_time_to_ns(readout_pre_margin)
        normalized_readout_post_margin = normalize_time_to_ns(readout_post_margin)
        normalized_readout_ramp_time = normalize_time_to_ns(readout_ramp_time)

        if final_measurement is None:
            final_measurement = True

        with self.ctx.modified_frequencies(normalized_frequencies):
            measurement_schedule = self.build_measurement_schedule(
                schedule,
                frequencies=normalized_frequencies,
                readout_amplitudes=readout_amplitudes,
                readout_duration=normalized_readout_duration,
                readout_pre_margin=normalized_readout_pre_margin,
                readout_post_margin=normalized_readout_post_margin,
                readout_ramp_time=normalized_readout_ramp_time,
                readout_ramp_type=readout_ramp_type,
                readout_drag_coeff=readout_drag_coeff,
                readout_amplification=readout_amplification,
                final_measurement=final_measurement,
                reset=reset,
            )
            config = self.ctx.measurement.create_measurement_config(
                n_shots=n_shots,
                shot_interval=normalized_shot_interval,
                shot_averaging=shot_averaging,
                time_integration=time_integration,
                state_classification=state_classification,
            )
            return await self.ctx.measurement.run_measurement(
                schedule=measurement_schedule,
                config=config,
            )

    async def run_sweep_measurement(
        self,
        schedule: Callable[[Any], PulseSchedule | MeasurementSchedule],
        *,
        sweep_values: ArrayLike | Sequence[SweepValue],
        n_shots: int | None = None,
        shot_interval: TimeLike | None = None,
        shot_averaging: bool | None = None,
        time_integration: bool | None = None,
        state_classification: bool | None = None,
        frequencies: dict[str, FrequencyLike] | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: TimeLike | None = None,
        readout_pre_margin: TimeLike | None = None,
        readout_post_margin: TimeLike | None = None,
        readout_ramp_time: TimeLike | None = None,
        readout_ramp_type: RampType | None = None,
        readout_drag_coeff: float | None = None,
        readout_amplification: bool | None = None,
        final_measurement: bool | None = None,
        reset: ResetPolicy | None = None,
        plot: bool | None = None,
        enable_tqdm: bool | None = None,
    ) -> SweepMeasurementResult:
        """Run a sweep through the measurement facade."""
        reset = self._resolve_reset_policy(reset)
        if plot is None:
            plot = False
        if enable_tqdm is None:
            enable_tqdm = False

        normalized_shot_interval = normalize_time_to_ns(shot_interval)
        normalized_frequencies = normalize_frequencies_to_ghz(frequencies)
        normalized_readout_duration = normalize_time_to_ns(readout_duration)
        normalized_readout_pre_margin = normalize_time_to_ns(readout_pre_margin)
        normalized_readout_post_margin = normalize_time_to_ns(readout_post_margin)
        normalized_readout_ramp_time = normalize_time_to_ns(readout_ramp_time)

        if final_measurement is None:
            final_measurement = True

        config = self.ctx.measurement.create_measurement_config(
            n_shots=n_shots,
            shot_interval=normalized_shot_interval,
            shot_averaging=shot_averaging,
            time_integration=time_integration,
            state_classification=state_classification,
        )
        sweep_count = int(np.asarray(sweep_values).size)
        progress = tqdm(
            total=sweep_count,
            desc="Sweeping parameters",
            disable=not enable_tqdm,
        )
        signals: dict[str, list[complex]] = {}
        plotter = IQPlotter(self.ctx.state_centers) if plot else None

        def on_point(_: SweepValue, point_result: MeasurementResult) -> None:
            progress.update(1)
            for target, captures in point_result.data.items():
                if len(captures) == 0:
                    continue
                capture = captures[-1]
                kerneled = np.atleast_1d(np.asarray(capture.data))
                if kerneled.size == 0:
                    continue
                signals.setdefault(target, []).append(complex(np.mean(kerneled)))
            if plotter is None:
                return
            plotter.update(
                {
                    target: np.asarray(values)
                    for target, values in signals.items()
                    if len(values) > 0
                }
            )

        def wrapped_schedule(value: SweepValue) -> MeasurementSchedule:
            return self.build_measurement_schedule(
                schedule(value),
                frequencies=normalized_frequencies,
                readout_amplitudes=readout_amplitudes,
                readout_duration=normalized_readout_duration,
                readout_pre_margin=normalized_readout_pre_margin,
                readout_post_margin=normalized_readout_post_margin,
                readout_ramp_time=normalized_readout_ramp_time,
                readout_ramp_type=readout_ramp_type,
                readout_drag_coeff=readout_drag_coeff,
                readout_amplification=readout_amplification,
                final_measurement=final_measurement,
                reset=reset,
            )

        try:
            with self.ctx.modified_frequencies(normalized_frequencies):
                result = await self.ctx.measurement.run_sweep_measurement(
                    wrapped_schedule,
                    sweep_values=sweep_values,
                    config=config,
                    on_point=on_point,
                )
        finally:
            progress.close()

        if plot and plotter is not None and len(signals) > 0:
            plotter.show()

        return result

    async def run_ndsweep_measurement(
        self,
        schedule: Callable[[SweepPoint], PulseSchedule | MeasurementSchedule],
        *,
        sweep_points: Mapping[str, Sequence[SweepValue]],
        sweep_axes: SweepAxes | None = None,
        n_shots: int | None = None,
        shot_interval: TimeLike | None = None,
        shot_averaging: bool | None = None,
        time_integration: bool | None = None,
        state_classification: bool | None = None,
        frequencies: dict[str, FrequencyLike] | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: TimeLike | None = None,
        readout_pre_margin: TimeLike | None = None,
        readout_post_margin: TimeLike | None = None,
        readout_ramp_time: TimeLike | None = None,
        readout_ramp_type: RampType | None = None,
        readout_drag_coeff: float | None = None,
        readout_amplification: bool | None = None,
        final_measurement: bool | None = None,
        reset: ResetPolicy | None = None,
        plot: bool | None = None,
        enable_tqdm: bool | None = None,
    ) -> NDSweepMeasurementResult:
        """Run async N-dimensional sweep measurement by delegating to the measurement layer."""
        reset = self._resolve_reset_policy(reset)
        _ = plot
        if enable_tqdm is None:
            enable_tqdm = False
        normalized_shot_interval = normalize_time_to_ns(shot_interval)
        normalized_frequencies = normalize_frequencies_to_ghz(frequencies)
        normalized_readout_duration = normalize_time_to_ns(readout_duration)
        normalized_readout_pre_margin = normalize_time_to_ns(readout_pre_margin)
        normalized_readout_post_margin = normalize_time_to_ns(readout_post_margin)
        normalized_readout_ramp_time = normalize_time_to_ns(readout_ramp_time)

        if final_measurement is None:
            final_measurement = True

        config = self.ctx.measurement.create_measurement_config(
            n_shots=n_shots,
            shot_interval=normalized_shot_interval,
            shot_averaging=shot_averaging,
            time_integration=time_integration,
            state_classification=state_classification,
        )
        sweep_count = int(np.prod([len(values) for values in sweep_points.values()]))
        progress = tqdm(
            total=sweep_count,
            desc="Sweeping parameters",
            disable=not enable_tqdm,
        )

        def wrapped_schedule(point: SweepPoint) -> MeasurementSchedule:
            measurement_schedule = self.build_measurement_schedule(
                schedule(point),
                frequencies=normalized_frequencies,
                readout_amplitudes=readout_amplitudes,
                readout_duration=normalized_readout_duration,
                readout_pre_margin=normalized_readout_pre_margin,
                readout_post_margin=normalized_readout_post_margin,
                readout_ramp_time=normalized_readout_ramp_time,
                readout_ramp_type=readout_ramp_type,
                readout_drag_coeff=readout_drag_coeff,
                readout_amplification=readout_amplification,
                final_measurement=final_measurement,
                reset=reset,
            )
            progress.update(1)
            return measurement_schedule

        try:
            with self.ctx.modified_frequencies(normalized_frequencies):
                return await self.ctx.measurement.run_ndsweep_measurement(
                    wrapped_schedule,
                    sweep_points=sweep_points,
                    sweep_axes=sweep_axes,
                    config=config,
                )
        finally:
            progress.close()

    def check_noise(
        self,
        targets: Collection[str] | str | None = None,
        *,
        duration: int | None = None,
        plot: bool | None = None,
    ) -> MeasureResult:
        """
        Measure noise for the specified targets.

        Returns
        -------
        MeasureResult
            Legacy experiment-layer result for the measured targets.
        """
        self.reject_required_reset("Noise measurement")
        if duration is None:
            duration = 10240
        if plot is None:
            plot = True

        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        result = MeasurementResultConverter.to_measure_result(
            _run_async(
                lambda: self.ctx.measurement.measure_noise(
                    targets=targets,
                    duration=duration,
                )
            )
        )
        if plot:
            result.plot()
        return result

    def execute(
        self,
        schedule: PulseSchedule,
        *,
        mode: MeasurementMode | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        time_integration: bool | None = None,
        state_classification: bool | None = None,
        frequencies: dict[str, float] | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_ramp_time: float | None = None,
        readout_drag_coeff: float | None = None,
        readout_ramp_type: RampType | None = None,
        readout_amplification: bool | None = None,
        final_measurement: bool | None = None,
        reset_awg_and_capunits: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> MultipleMeasureResult:
        """
        Execute a schedule and return multiple measurement results.

        Parameters
        ----------
        mode
            Measurement mode kept for experiment-layer compatibility.
        n_shots
            Number of shots.
        shot_interval
            Interval between shots in ns.
        time_integration
            Whether to integrate captured waveforms over time.
        state_classification
            Unsupported by this legacy result API. Use
            ``await run_measurement(..., state_classification=True)`` instead.
        frequencies
            Temporary frequency overrides keyed by target label.
        readout_amplitudes
            Readout amplitude overrides keyed by readout target.
        readout_duration
            Readout duration in ns.
        readout_pre_margin
            Pre-margin before readout in ns.
        readout_post_margin
            Post-margin after readout in ns.
        readout_ramp_time
            Readout ramp time in ns.
        readout_drag_coeff
            DRAG coefficient for readout waveform shaping.
        readout_ramp_type
            Ramp type for readout pulses.
        readout_amplification
            Whether to insert readout amplification pulses.
        final_measurement
            Whether to append final measurement windows.
        reset_awg_and_capunits
            Whether to reset AWGs/capture units before execution.
        plot
            Whether to plot the result.
        **deprecated_options
            Deprecated aliases forwarded to the measurement layer.
        """
        if reset_awg_and_capunits is None:
            reset_awg_and_capunits = False
        if plot is None:
            plot = False

        shot_prefix = self._resolve_shot_prefix(schedule, self._resolve_reset_policy())
        if reset_awg_and_capunits:
            self._reset_shot_awg_and_capunits(schedule.labels, shot_prefix)

        readout_duration, readout_pre_margin, readout_post_margin = (
            self._resolve_readout_timing_defaults(
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
            )
        )
        with self.ctx.modified_frequencies(frequencies):
            schedule_options = (
                self._sync_schedule_options(schedule, shot_prefix)
                if shot_prefix is not None
                else {}
            )
            result = self.ctx.measurement.execute(
                schedule=schedule,
                n_shots=n_shots,
                shot_interval=shot_interval,
                time_integration=time_integration,
                state_classification=state_classification,
                mode=mode,
                readout_amplitudes=readout_amplitudes,
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
                readout_ramp_time=readout_ramp_time,
                readout_drag_coeff=readout_drag_coeff,
                readout_ramp_type=readout_ramp_type,
                readout_amplification=readout_amplification,
                final_measurement=final_measurement,
                plot=plot,
                **schedule_options,
                **deprecated_options,
            )

        if plot:
            result.plot()
        return result

    def _sync_schedule_options(
        self, body: PulseSchedule, prefix: PulseSchedule | None
    ) -> dict[str, Any]:
        """Pass temporary carriers with a pulse schedule to the measurement layer."""
        return {
            "shot_prefix": prefix,
            "frequencies": self._shot_frequency_overrides(body, prefix),
        }

    def _reset_shot_awg_and_capunits(
        self, labels: Collection[str], shot_prefix: PulseSchedule | None
    ) -> None:
        """Initialize all qubits involved when the shot has a reset prefix."""
        qubits = (
            self._shot_qubits(labels, self.ctx.targets)
            if shot_prefix is not None
            else {self.ctx.resolve_qubit_label(label) for label in labels}
        )
        self.ctx.reset_awg_and_capunits(qubits=qubits)

    def capture_loopback(
        self,
        schedule: PulseSchedule,
        *,
        n_shots: int | None = None,
    ) -> MeasurementResult:
        """Capture full-span loopback data for the specified pulse schedule."""
        self.reject_required_reset("Loopback capture")
        return self.ctx.measurement.capture_loopback(
            schedule=schedule,
            n_shots=n_shots,
        )

    def measure(
        self,
        sequence: TargetMap[IQArray] | TargetMap[Waveform] | PulseSchedule,
        *,
        initial_states: dict[str, str] | None = None,
        mode: MeasurementMode | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        time_integration: bool | None = None,
        state_classification: bool | None = None,
        frequencies: dict[str, float] | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_ramp_time: float | None = None,
        readout_drag_coeff: float | None = None,
        readout_ramp_type: RampType | None = None,
        readout_amplification: bool | None = None,
        reset_awg_and_capunits: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> MeasureResult:
        """
        Measure a sequence or schedule and return results.

        Parameters
        ----------
        initial_states
            Optional initial states keyed by qubit label.
        mode
            Measurement mode kept for experiment-layer compatibility.
        n_shots
            Number of shots.
        shot_interval
            Interval between shots in ns.
        time_integration
            Whether to integrate captured waveforms over time.
        state_classification
            Unsupported by this legacy result API. Use
            ``await run_measurement(..., state_classification=True)`` instead.
        frequencies
            Temporary frequency overrides keyed by target label.
        readout_amplitudes
            Readout amplitude overrides keyed by readout target.
        readout_duration
            Readout duration in ns.
        readout_pre_margin
            Pre-margin before readout in ns.
        readout_post_margin
            Post-margin after readout in ns.
        readout_ramp_time
            Readout ramp time in ns.
        readout_drag_coeff
            DRAG coefficient for readout waveform shaping.
        readout_ramp_type
            Ramp type for readout pulses.
        readout_amplification
            Whether to insert readout amplification pulses.
        reset_awg_and_capunits
            Whether to reset AWGs/capture units before measurement.
        plot
            Whether to plot the result.
        **deprecated_options
            Deprecated aliases forwarded to the measurement layer.
        """
        if reset_awg_and_capunits is None:
            reset_awg_and_capunits = False
        if plot is None:
            plot = False

        if isinstance(sequence, PulseSchedule) and not sequence.is_valid():
            raise ValueError("Invalid pulse schedule.")
        if initial_states is not None:
            sequence = self._prepare_shot_body(sequence, initial_states)

        reset = self._resolve_reset_policy()
        shot_prefix = self._resolve_shot_prefix(sequence, reset)
        waveforms: PulseSchedule | dict[str, NDArray[np.complex128]]
        if shot_prefix is not None:
            waveforms = self._prepare_shot_body(sequence)
        elif isinstance(sequence, PulseSchedule):
            waveforms = (
                sequence.copy() if reset == "auto" else sequence.get_sampled_sequences()
            )
        else:
            waveforms = {
                target: waveform.values
                if isinstance(waveform, Waveform)
                else np.array(waveform, dtype=np.complex128)
                for target, waveform in sequence.items()
            }

        if reset_awg_and_capunits:
            measured_labels = (
                waveforms.labels if isinstance(waveforms, PulseSchedule) else waveforms
            )
            self._reset_shot_awg_and_capunits(measured_labels, shot_prefix)

        readout_duration, readout_pre_margin, readout_post_margin = (
            self._resolve_readout_timing_defaults(
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
            )
        )
        with self.ctx.modified_frequencies(frequencies):
            schedule_options = (
                self._sync_schedule_options(waveforms, shot_prefix)
                if isinstance(waveforms, PulseSchedule)
                else {}
            )
            result = self.ctx.measurement.measure(
                waveforms=waveforms,
                n_shots=n_shots,
                shot_interval=shot_interval,
                time_integration=time_integration,
                state_classification=state_classification,
                mode=mode,
                readout_amplitudes=readout_amplitudes,
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
                readout_ramp_time=readout_ramp_time,
                readout_drag_coeff=readout_drag_coeff,
                readout_ramp_type=readout_ramp_type,
                readout_amplification=readout_amplification,
                **schedule_options,
                **deprecated_options,
            )
        if plot:
            result.plot()
        return result

    def measure_state(
        self,
        states: dict[
            str, Literal["0", "1", "+", "-", "+i", "-i"] | Literal["g", "e", "f"]
        ],
        *,
        mode: MeasurementMode | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        time_integration: bool | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_amplification: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> MeasureResult:
        """Prepare given states and measure readout results."""
        if mode is None:
            mode = "single"
        if (
            time_integration is None
            and deprecated_options.get("enable_dsp_sum") is None
        ):
            time_integration = True
        if plot is None:
            plot = False

        targets = []

        for target, state in states.items():
            targets.append(target)
            if state == "f":
                targets.append(self.ctx.resolve_ef_label(target))

        with PulseSchedule(targets) as ps:
            for target, state in states.items():
                if state in ["0", "1", "+", "-", "+i", "-i"]:
                    ps.add(target, self.pulse.get_pulse_for_state(target, state))
                elif state == "g":
                    ps.add(target, Blank(0))
                elif state == "e":
                    ps.add(target, self.pulse.get_hpi_pulse(target).repeated(2))
                elif state == "f":
                    ps.add(target, self.pulse.get_hpi_pulse(target).repeated(2))
                    ps.barrier()
                    ef_label = self.ctx.resolve_ef_label(target)
                    ps.add(ef_label, self.pulse.get_hpi_pulse(ef_label).repeated(2))

        return self.measure(
            sequence=ps,
            mode=mode,
            n_shots=n_shots,
            shot_interval=shot_interval,
            time_integration=time_integration,
            readout_amplitudes=readout_amplitudes,
            readout_duration=readout_duration,
            readout_pre_margin=readout_pre_margin,
            readout_post_margin=readout_post_margin,
            readout_amplification=readout_amplification,
            plot=plot,
            **deprecated_options,
        )

    def measure_idle_states(
        self,
        targets: Collection[str] | str | None = None,
        *,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_amplification: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """Measure idle states for targets."""
        if plot is None:
            plot = True

        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        result = self.measure_state(
            states=dict.fromkeys(targets, "g"),
            mode="single",
            n_shots=n_shots,
            shot_interval=shot_interval,
            readout_amplitudes=readout_amplitudes,
            readout_duration=readout_duration,
            readout_pre_margin=readout_pre_margin,
            readout_post_margin=readout_post_margin,
            readout_amplification=readout_amplification,
            plot=False,
            **deprecated_options,
        )
        data = {target: result.data[target].kerneled for target in targets}
        counts = {
            target: self.ctx.classifiers[target].classify(
                target,
                data[target],
                plot=plot,
            )
            for target in targets
        }

        return Result(
            data={
                "data": data,
                "counts": counts,
            }
        )

    def obtain_reference_points(
        self,
        targets: Collection[str] | str | None = None,
        *,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        store_reference_points: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """Obtain and optionally store reference IQ points."""
        if store_reference_points is None:
            store_reference_points = True

        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        normalized_options, deprecated_options = partition_deprecated_options(
            values={"n_shots": n_shots},
            deprecated_options=deprecated_options,
            specs=(DeprecatedOptionSpec("shots", "n_shots", default=10000),),
            stacklevel=4,
        )
        n_shots = normalized_options["n_shots"]

        result = self.measure_state(
            dict.fromkeys(targets, "g"),
            mode="avg",
            n_shots=n_shots,
            shot_interval=shot_interval,
            **deprecated_options,
        )

        iq = {
            target: complex(measure_data.kerneled)
            for target, measure_data in result.data.items()
        }
        phase = {target: float(np.angle(v)) for target, v in iq.items()}
        amplitude = {target: float(np.abs(v)) for target, v in iq.items()}

        if store_reference_points:
            self.ctx.calib_note.reference_phases.update(phase)

        return Result(
            data={
                "iq": iq,
                "phase": phase,
                "amplitude": amplitude,
            }
        )

    def sweep_parameter(
        self,
        sequence: ParametricPulseSchedule | ParametricWaveformDict,
        *,
        sweep_range: ArrayLike,
        repetitions: int | None = None,
        frequencies: dict[str, float] | None = None,
        initial_states: dict[str, str] | None = None,
        rabi_level: Literal["ge", "ef"] | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        plot: bool | None = None,
        enable_tqdm: bool | None = None,
        sweep_execution: Literal["sequential", "batch"] | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        xaxis_type: Literal["linear", "log"] | None = None,
        yaxis_type: Literal["linear", "log"] | None = None,
        **deprecated_options: Any,
    ) -> ExperimentResult[SweepData]:
        """
        Sweep a parameter and measure results.

        Parameters
        ----------
        sequence
            Parametric schedule or waveform map to evaluate.
        sweep_range
            Values to sweep over.
        repetitions
            Number of repetitions for each sweep point.
        sweep_execution
            Sweep execution mode. `"sequential"` measures one sweep point at a
            time, and `"batch"` runs sweep points through batch-capable
            measurement APIs. Defaults to `system.yaml`
            `experiment.sweep_execution`, or `"sequential"`.
        """
        if repetitions is None:
            repetitions = 1
        if rabi_level is None:
            rabi_level = "ge"
        if plot is None:
            plot = True
        if enable_tqdm is None:
            enable_tqdm = False
        if sweep_execution is None:
            sweep_execution = self._resolve_sweep_parameter_execution()
        else:
            sweep_execution = self._validate_sweep_parameter_execution(
                sweep_execution,
                option_name="sweep_execution",
            )
        if title is None:
            title = "Sweep result"
        if xlabel is None:
            xlabel = "Sweep value"
        if ylabel is None:
            ylabel = "Measured value"
        if xaxis_type is None:
            xaxis_type = "linear"
        if yaxis_type is None:
            yaxis_type = "linear"

        sweep_range = np.array(sweep_range)

        if rabi_level not in ("ge", "ef"):
            raise ValueError("Invalid Rabi level.")

        is_batch_execution = sweep_execution == "batch"
        use_reset = self._resolve_reset_policy() != "off"
        if not callable(sequence):
            raise TypeError("Invalid sequence.")
        initial_sequence = sequence(sweep_range[0])
        if isinstance(initial_sequence, PulseSchedule):
            initial_labels = initial_sequence.labels
        elif isinstance(initial_sequence, dict):
            initial_labels = list(initial_sequence)
        else:
            raise TypeError("Invalid sequence.")
        ordered_qubits = self.ctx.ordered_qubit_labels(initial_labels)

        sequences: list[PulseSchedule | TargetMap[Waveform] | TargetMap[IQArray]] = []
        if not is_batch_execution:
            if isinstance(initial_sequence, PulseSchedule):
                for param in sweep_range:
                    repeated = cast(ParametricPulseSchedule, sequence)(param).repeated(
                        repetitions
                    )
                    sequences.append(
                        repeated if use_reset else repeated.get_sampled_sequences()
                    )
            else:
                for param in sweep_range:
                    repeated_waveforms = {
                        target: waveform.repeated(repetitions)
                        for target, waveform in cast(ParametricWaveformDict, sequence)(
                            param
                        ).items()
                    }
                    sequences.append(
                        repeated_waveforms
                        if use_reset
                        else {
                            target: waveform.values
                            for target, waveform in repeated_waveforms.items()
                        }
                    )

        signals: dict[str, list[object]] = {qubit: [] for qubit in ordered_qubits}
        plotter = IQPlotter(
            {
                qubit: self.ctx.state_centers[qubit]
                for qubit in ordered_qubits
                if qubit in self.ctx.state_centers
            }
        )

        hardware_qubits = set(ordered_qubits)
        if use_reset:
            hardware_qubits.update(
                self._shot_qubits(
                    [*initial_labels, *(initial_states or {})], self.ctx.targets
                )
            )
        self.ctx.reset_awg_and_capunits(qubits=hardware_qubits)

        if is_batch_execution:
            self._run_sweep_parameter_batch(
                sequence=sequence,
                sweep_range=sweep_range,
                repetitions=repetitions,
                frequencies=frequencies,
                initial_states=initial_states,
                n_shots=n_shots,
                shot_interval=shot_interval,
                readout_amplitudes=readout_amplitudes,
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
                enable_tqdm=enable_tqdm,
                deprecated_options=deprecated_options,
                ordered_qubits=ordered_qubits,
                signals=signals,
            )
            if plot:
                plotter.update(
                    {
                        target: np.asarray(values)
                        for target, values in signals.items()
                        if values
                    }
                )
        else:
            with self.ctx.modified_frequencies(frequencies):
                for seq in tqdm(
                    sequences,
                    desc="Sweeping parameters",
                    disable=not enable_tqdm,
                ):
                    result = self.measure(
                        seq,
                        initial_states=initial_states,
                        mode="avg",
                        n_shots=n_shots,
                        shot_interval=shot_interval,
                        readout_amplitudes=readout_amplitudes,
                        readout_duration=readout_duration,
                        readout_pre_margin=readout_pre_margin,
                        readout_post_margin=readout_post_margin,
                        reset_awg_and_capunits=False,
                        **deprecated_options,
                    )
                    for target in ordered_qubits:
                        if target in result.data:
                            signals[target].append(result.data[target].kerneled)
                    for target, data in result.data.items():
                        if target in signals:
                            continue
                        signals[target] = [data.kerneled]
                    if plot:
                        plotter.update(
                            {
                                target: np.asarray(values)
                                for target, values in signals.items()
                                if values
                            }
                        )

        if plot:
            plotter.show()

        measured_targets = [target for target, values in signals.items() if values]
        rabi_params = self._get_sweep_rabi_params(
            targets=measured_targets,
            rabi_level=rabi_level,
        )

        sweep_data = {
            target: SweepData(
                target=target,
                data=np.array(signals[target]),
                sweep_range=sweep_range,
                rabi_param=rabi_params.get(target),
                state_centers=self.ctx.state_centers.get(target),
                title=title,
                xlabel=xlabel,
                ylabel=ylabel,
                xaxis_type=xaxis_type,
                yaxis_type=yaxis_type,
            )
            for target in measured_targets
        }
        result = ExperimentResult(
            data=sweep_data,
            rabi_params=rabi_params,
        )
        return result

    def _resolve_sweep_parameter_execution(
        self,
    ) -> Literal["sequential", "batch"]:
        """Return the configured sweep execution mode."""
        try:
            config_loader = self.ctx.config_loader
        except (AttributeError, ValueError):
            return "sequential"
        experiment_config = getattr(config_loader, "experiment_config", {})
        if not isinstance(experiment_config, Mapping):
            raise TypeError("`experiment` section must be a mapping.")

        sweep_execution = experiment_config.get("sweep_execution", "sequential")
        if not isinstance(sweep_execution, str):
            raise TypeError("`experiment.sweep_execution` must be a string.")
        return self._validate_sweep_parameter_execution(
            sweep_execution,
            option_name="experiment.sweep_execution",
        )

    @staticmethod
    def _validate_sweep_parameter_execution(
        sweep_execution: str,
        *,
        option_name: str,
    ) -> Literal["sequential", "batch"]:
        """Return a validated sweep execution mode."""
        if sweep_execution not in ("sequential", "batch"):
            raise ValueError(f"`{option_name}` must be 'sequential' or 'batch'.")
        return cast(Literal["sequential", "batch"], sweep_execution)

    def _run_sweep_parameter_batch(
        self,
        *,
        sequence: ParametricPulseSchedule | ParametricWaveformDict,
        sweep_range: NDArray[Any],
        repetitions: int,
        frequencies: dict[str, float] | None,
        initial_states: dict[str, str] | None,
        n_shots: int | None,
        shot_interval: float | None,
        readout_amplitudes: dict[str, float] | None,
        readout_duration: float | None,
        readout_pre_margin: float | None,
        readout_post_margin: float | None,
        enable_tqdm: bool,
        deprecated_options: dict[str, Any],
        ordered_qubits: list[str],
        signals: dict[str, list[object]],
    ) -> None:
        """Run sweep-parameter execution through the async sweep measurement path."""
        legacy_enable_dsp_demodulation = deprecated_options.pop(
            "enable_dsp_demodulation",
            None,
        )
        normalized_options = normalize_deprecated_options(
            values={
                "n_shots": n_shots,
                "shot_interval": shot_interval,
                "readout_ramp_time": None,
                "readout_amplification": None,
                "time_integration": None,
                "state_classification": None,
            },
            deprecated_options=deprecated_options,
            specs=(
                DeprecatedOptionSpec("shots", "n_shots"),
                DeprecatedOptionSpec("interval", "shot_interval"),
                DeprecatedOptionSpec("readout_ramptime", "readout_ramp_time"),
                DeprecatedOptionSpec("add_pump_pulses", "readout_amplification"),
                DeprecatedOptionSpec("enable_dsp_sum", "time_integration"),
                DeprecatedOptionSpec(
                    "enable_dsp_classification",
                    "state_classification",
                ),
            ),
            stacklevel=4,
        )
        n_shots = normalized_options["n_shots"]
        shot_interval = normalized_options["shot_interval"]
        readout_ramp_time = normalized_options["readout_ramp_time"]
        readout_amplification = normalized_options["readout_amplification"]
        time_integration = normalized_options["time_integration"]
        state_classification = normalized_options["state_classification"]
        if legacy_enable_dsp_demodulation is not None:
            warnings.warn(
                "`enable_dsp_demodulation` is deprecated and ignored because demodulation is always enabled.",
                DeprecationWarning,
                stacklevel=3,
            )
            if legacy_enable_dsp_demodulation is False:
                raise ValueError(
                    "enable_dsp_demodulation is deprecated and always enabled; "
                    "remove this argument or pass None."
                )
        if time_integration is None:
            time_integration = True

        def sweep_schedule(param: SweepValue) -> PulseSchedule:
            sweep_sequence = sequence(param)
            if isinstance(sweep_sequence, PulseSchedule):
                schedule = sweep_sequence.repeated(repetitions)
            elif isinstance(sweep_sequence, dict):
                schedule = PulseSchedule.from_waveforms(
                    {
                        target: waveform.repeated(repetitions)
                        for target, waveform in sweep_sequence.items()
                    }
                )
            else:
                raise TypeError("Invalid sequence.")

            return self._prepare_shot_body(schedule, initial_states)

        sweep_result = _run_async(
            lambda: self.run_sweep_measurement(
                sweep_schedule,
                sweep_values=sweep_range,
                frequencies=cast(dict[str, FrequencyLike] | None, frequencies),
                readout_amplitudes=readout_amplitudes,
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
                readout_ramp_time=readout_ramp_time,
                readout_amplification=readout_amplification,
                final_measurement=True,
                n_shots=n_shots,
                shot_interval=shot_interval,
                shot_averaging=True,
                time_integration=time_integration,
                state_classification=state_classification,
                plot=False,
                enable_tqdm=enable_tqdm,
            )
        )

        for point_result in sweep_result.results:
            result = MeasurementResultConverter.to_measure_result(point_result)
            for target in ordered_qubits:
                if target in result.data:
                    signals[target].append(result.data[target].kerneled)
            for target, data in result.data.items():
                if target in signals:
                    continue
                signals[target] = [data.kerneled]

    def _get_sweep_rabi_params(
        self,
        *,
        targets: Collection[str],
        rabi_level: Literal["ge", "ef"],
    ) -> dict[str, RabiParam]:
        """Return Rabi parameters only for targets measured by one sweep."""
        rabi_params: dict[str, RabiParam] = {}
        for target in targets:
            param_target = target
            if rabi_level == "ef":
                param_target = self.ctx.resolve_ef_label(target)
            param = self.ctx.get_rabi_param(param_target)
            if param is not None:
                rabi_params[target] = param
        return rabi_params

    def repeat_sequence(
        self,
        sequence: TargetMap[Waveform] | PulseSchedule,
        *,
        initial_states: dict[str, str] | None = None,
        repetitions: int | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> ExperimentResult[SweepData]:
        """
        Measure repeated sequences across repetition counts.

        Parameters
        ----------
        sequence
            Sequence to repeat.
        repetitions
            Maximum repetition count used for the sweep.
        """
        if repetitions is None:
            repetitions = 20
        if plot is None:
            plot = True

        def repeated_sequence(N: int) -> PulseSchedule:
            if isinstance(sequence, dict):
                with PulseSchedule() as ps:
                    for target, pulse in sequence.items():
                        ps.add(target, pulse.repeated(N))
            elif isinstance(sequence, PulseSchedule):
                ps = sequence.repeated(N)
            else:
                raise TypeError("Invalid sequence.")
            return ps

        result = self.sweep_parameter(
            sequence=repeated_sequence,
            sweep_range=np.arange(repetitions + 1),
            initial_states=initial_states,
            n_shots=n_shots,
            shot_interval=shot_interval,
            plot=plot,
            xlabel="Number of repetitions",
            **deprecated_options,
        )

        if plot:
            result.plot(normalize=True)

        return result

    def obtain_rabi_params(
        self,
        targets: Collection[str] | str | None = None,
        *,
        time_range: ArrayLike | None = None,
        ramptime: float | None = None,
        amplitudes: dict[str, float] | None = None,
        frequencies: dict[str, float] | None = None,
        is_damped: bool | None = None,
        fit_threshold: float | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        plot: bool | None = None,
        store_params: bool | None = None,
        simultaneous: bool | None = None,
        **deprecated_options: Any,
    ) -> ExperimentResult[RabiData]:
        """
        Estimate Rabi parameters for the specified targets.

        Parameters
        ----------
        targets
            Target qubits to characterize.
        time_range
            Time sweep range for the Rabi experiment.
        simultaneous
            Whether to perform a simultaneous experiment.
        """
        if time_range is None:
            time_range = DEFAULT_RABI_TIME_RANGE
        if is_damped is None:
            is_damped = True
        if fit_threshold is None:
            fit_threshold = 0.5
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=CALIBRATION_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if plot is None:
            plot = True
        if store_params is None:
            store_params = True
        if simultaneous is None:
            simultaneous = False

        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        time_range = np.asarray(time_range)

        if ramptime is None:
            ramptime = HPI_DURATION - HPI_RAMPTIME  # π/2

        if amplitudes is None:
            ampl = self.ctx.params.control_amplitude
            amplitudes = {target: ampl[target] for target in targets}

        if simultaneous:
            result = self.rabi_experiment(
                amplitudes=amplitudes,
                time_range=time_range,
                ramptime=ramptime,
                frequencies=frequencies,
                is_damped=is_damped,
                fit_threshold=fit_threshold,
                n_shots=n_shots,
                shot_interval=shot_interval,
                plot=plot,
                store_params=store_params,
                **deprecated_options,
            )
        else:
            rabi_data = {}
            rabi_params = {}
            for target in targets:
                target_frequencies = (
                    {target: frequencies[target]}
                    if frequencies is not None and target in frequencies
                    else None
                )
                data = self.rabi_experiment(
                    amplitudes={target: amplitudes[target]},
                    time_range=time_range,
                    ramptime=ramptime,
                    frequencies=target_frequencies,
                    is_damped=is_damped,
                    fit_threshold=fit_threshold,
                    n_shots=n_shots,
                    shot_interval=shot_interval,
                    store_params=store_params,
                    plot=plot,
                    **deprecated_options,
                ).data[target]
                rabi_data[target] = data
                rabi_params[target] = data.rabi_param
            result = ExperimentResult(
                data=rabi_data,
                rabi_params=rabi_params,
            )
        return result

    def obtain_ef_rabi_params(
        self,
        targets: Collection[str] | str | None = None,
        *,
        time_range: ArrayLike | None = None,
        ramptime: float | None = None,
        is_damped: bool | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> ExperimentResult[RabiData]:
        """
        Estimate EF Rabi parameters for the specified targets.

        Parameters
        ----------
        targets
            Target qubits to characterize.
        time_range
            Time sweep range for the EF Rabi experiment.
        """
        # TODO: Integrate with obtain_rabi_params
        if time_range is None:
            time_range = DEFAULT_RABI_TIME_RANGE
        if is_damped is None:
            is_damped = True
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=CALIBRATION_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if plot is None:
            plot = True

        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        time_range = np.asarray(time_range)

        if ramptime is None:
            ramptime = HPI_DURATION - HPI_RAMPTIME

        ef_labels = [self.ctx.resolve_ef_label(target) for target in targets]
        ef_targets = [self.ctx.targets[ef] for ef in ef_labels]

        amplitudes = {
            ef.label: self.ctx.params.get_ef_control_amplitude(ef.qubit)
            for ef in ef_targets
        }

        rabi_data = {}
        rabi_params = {}
        for label in ef_labels:
            data = self.ef_rabi_experiment(
                amplitudes={label: amplitudes[label]},
                time_range=time_range,
                ramptime=ramptime,
                is_damped=is_damped,
                n_shots=n_shots,
                shot_interval=shot_interval,
                store_params=True,
                plot=plot,
                **deprecated_options,
            ).data[label]
            rabi_data[label] = data
            rabi_params[label] = data.rabi_param

        result = ExperimentResult(
            data=rabi_data,
            rabi_params=rabi_params,
        )
        return result

    def check_waveform(
        self,
        targets: Collection[str] | str | None = None,
        *,
        method: Literal["measure", "execute"] | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        capture_delay: dict[int, int | float] | None = None,
        readout_amplitude: float | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_amplification: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> MeasureResult:
        """
        Check the readout waveforms of the given targets.

        Parameters
        ----------
        targets : Collection[str] | str, optional
            Target labels to check the waveforms.
        method : Literal["measure", "execute"] | None, optional
            Deprecated selector for waveform-check execution path.
            Passing this argument emits `DeprecationWarning`.
        n_shots : int | None, optional
            Number of shots.
        shot_interval : float | None, optional
            Interval between shots in ns.
        capture_delay : dict[int, int | float], optional
            Temporary total capture delays in ns keyed by mux index, e.g. `{0: 800.0}`.
            Values must be finite and non-negative. QuEL-1 requires multiples
            of 32 ns (4 words); QuEL-3 requires multiples of 0.8 ns. Invalid values raise
            `ValueError` rather than being rounded. QuEL-1 splits the delay
            into coarse and word offsets internally, replacing both settings.
            Unspecified muxes retain their configured delays.
            Defaults to None, preserving the configured delays. Shared mux
            channels are affected. Original settings are restored on exit,
            including when measurement fails. Configuration files are not changed.
        readout_amplitude : float, optional
            Amplitude of the readout pulse.
        readout_duration : float, optional
            Duration of the readout pulse in ns.
        readout_pre_margin : float, optional
            Pre-margin of the readout pulse in ns.
        readout_post_margin : float, optional
            Post-margin of the readout pulse in ns.
        readout_amplification : bool, optional
            Whether to add readout amplification pulses. Defaults to False.
        plot : bool, optional
            Whether to plot the measured signals. Defaults to True.

        Returns
        -------
        MeasureResult
            Legacy experiment-layer result of the waveform check.

        Examples
        --------
        >>> result = ex.check_waveform(["Q00", "Q01"])
        """
        if method is not None:
            warnings.warn(
                "`check_waveform(..., method=...)` is deprecated and will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
        normalized_options = normalize_deprecated_options(
            values={
                "n_shots": n_shots,
                "shot_interval": shot_interval,
                "readout_amplification": readout_amplification,
            },
            deprecated_options=deprecated_options,
            specs=(
                DeprecatedOptionSpec("shots", "n_shots"),
                DeprecatedOptionSpec("interval", "shot_interval"),
                DeprecatedOptionSpec(
                    "add_pump_pulses",
                    "readout_amplification",
                    default=False,
                ),
            ),
            stacklevel=4,
        )
        n_shots = normalized_options["n_shots"]
        shot_interval = normalized_options["shot_interval"]
        readout_amplification = normalized_options["readout_amplification"]

        if plot is None:
            plot = True

        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        if readout_amplitude is not None:
            readout_targets = [
                self.ctx.resolve_read_label(target) for target in targets
            ]
            readout_amplitudes = dict.fromkeys(readout_targets, readout_amplitude)
        else:
            readout_amplitudes = None

        with PulseSchedule() as ps:
            for target in targets:
                ps.add(target, Blank(0))

        delay_context = (
            self.ctx.system_manager.modified_capture_delay(capture_delay)
            if capture_delay is not None
            else nullcontext()
        )
        with delay_context:
            measurement_result = _run_async(
                lambda: self.run_measurement(
                    schedule=ps,
                    n_shots=n_shots,
                    shot_interval=shot_interval,
                    readout_amplitudes=readout_amplitudes,
                    readout_duration=readout_duration,
                    readout_pre_margin=readout_pre_margin,
                    readout_post_margin=readout_post_margin,
                    readout_amplification=readout_amplification,
                    final_measurement=True,
                    time_integration=False,
                )
            )
        # Conversion does not depend on the temporary capture delays.
        result = MeasurementResultConverter.to_measure_result(measurement_result)
        if plot:
            result.plot()
        return result

    def check_rabi(
        self,
        targets: Collection[str] | str | None = None,
        *,
        time_range: ArrayLike | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        store_params: bool | None = None,
        rabi_level: Literal["ge", "ef"] | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> ExperimentResult[RabiData]:
        """
        Check the Rabi oscillation of the given targets.

        Parameters
        ----------
        targets : Collection[str] | str, optional
            Target labels to check the Rabi oscillation.
        time_range : ArrayLike, optional
            Time range of the experiment in ns. Defaults to RABI_TIME_RANGE.
        shots : int, optional
            Number of shots. Defaults to DEFAULT_SHOTS.
        interval : float, optional
            Interval between shots. Defaults to DEFAULT_INTERVAL.
        store_params : bool, optional
            Whether to store the Rabi parameters. Defaults to False.
        plot : bool, optional
            Whether to plot the measured signals. Defaults to True.

        Returns
        -------
        ExperimentResult[RabiData]
            Result of the experiment.

        Examples
        --------
        >>> result = ex.check_rabi(["Q00", "Q01"])
        """
        if time_range is None:
            time_range = DEFAULT_RABI_TIME_RANGE
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if store_params is None:
            store_params = False
        if rabi_level is None:
            rabi_level = "ge"
        if plot is None:
            plot = True

        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)
        time_range = np.asarray(time_range)
        amplitudes = {
            target: self.ctx.params.get_control_amplitude(target) for target in targets
        }
        if rabi_level == "ge":
            result = self.rabi_experiment(
                amplitudes=amplitudes,
                time_range=time_range,
                n_shots=n_shots,
                shot_interval=shot_interval,
                store_params=store_params,
                plot=plot,
                **deprecated_options,
            )
        elif rabi_level == "ef":
            result = self.ef_rabi_experiment(
                amplitudes=amplitudes,
                time_range=time_range,
                n_shots=n_shots,
                shot_interval=shot_interval,
                store_params=store_params,
                plot=plot,
                **deprecated_options,
            )
        return result

    def rabi_experiment(
        self,
        *,
        amplitudes: dict[str, float],
        time_range: ArrayLike | None = None,
        ramptime: float | None = None,
        frequencies: dict[str, float] | None = None,
        detuning: float | None = None,
        is_damped: bool | None = None,
        fit_threshold: float | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        plot: bool | None = None,
        store_params: bool | None = None,
        **deprecated_options: Any,
    ) -> ExperimentResult[RabiData]:
        """
        Run a GE Rabi experiment and fit parameters.

        Parameters
        ----------
        amplitudes
            Drive amplitudes per target.
        time_range
            Drive durations used for the sweep.
        detuning
            Optional detuning applied to target frequencies.
        """
        if time_range is None:
            time_range = DEFAULT_RABI_TIME_RANGE
        if is_damped is None:
            is_damped = True
        if fit_threshold is None:
            fit_threshold = 0.5
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if plot is None:
            plot = True
        if store_params is None:
            store_params = False

        # target labels
        targets = list(amplitudes.keys())

        # drive time range
        time_range = np.array(time_range, dtype=np.float64)

        if ramptime is None:
            ramptime = 0.0

        effective_time_range = time_range + ramptime

        # measure ground states as reference points
        reference_options = dict(deprecated_options)
        reference_options.pop("shots", None)
        reference_options.pop("interval", None)
        reference_points = self.obtain_reference_points(
            targets,
            n_shots=DEFAULT_SHOTS,
            **reference_options,
        )["iq"]

        # target frequencies
        if frequencies is None:
            frequencies = {
                target: self.ctx.targets[target].frequency for target in amplitudes
            }
        control_sampling_period = self.ctx.measurement.sampling_period

        # rabi sequence with rect pulses of duration T
        def rabi_sequence(T: float) -> PulseSchedule:
            with PulseSchedule(targets) as ps:
                for target in targets:
                    ps.add(
                        target,
                        FlatTop(
                            duration=T + 2 * ramptime,
                            amplitude=amplitudes[target],
                            tau=ramptime,
                            sampling_period=control_sampling_period,
                        ),
                    )
            return ps

        # detune target frequencies if necessary
        if detuning is not None:
            frequencies = {
                target: frequencies[target] + detuning for target in amplitudes
            }

        # run the Rabi experiment by sweeping the drive time
        sweep_result = self.sweep_parameter(
            sequence=rabi_sequence,
            sweep_range=time_range,
            frequencies=frequencies,
            n_shots=n_shots,
            shot_interval=shot_interval,
            plot=plot,
            **deprecated_options,
        )

        # sweep data with the target labels
        sweep_data = sweep_result.data

        # fit the Rabi oscillation
        rabi_params = {}
        for target, data in sweep_data.items():
            fit_result = fitting.fit_rabi(
                target=data.target,
                times=effective_time_range,
                data=data.data,
                reference_point=reference_points.get(target),
                plot=plot,
                is_damped=is_damped,
            )
            if fit_result.status is FitStatus.ERROR or fit_result["r2"] < fit_threshold:
                rabi_params[target] = RabiParam.nan(target=target)
            else:
                rabi_params[target] = RabiParam(
                    target=target,
                    amplitude=fit_result["amplitude"],
                    frequency=fit_result["frequency"],
                    phase=fit_result["phase"],
                    offset=fit_result["offset"],
                    noise=fit_result["noise"],
                    angle=fit_result["angle"],
                    distance=fit_result["distance"],
                    r2=fit_result["r2"],
                    reference_phase=fit_result["reference_phase"],
                )

        # store the Rabi parameters if necessary
        if store_params:
            self.ctx.store_rabi_params(rabi_params)

        # create the Rabi data for each target
        rabi_data = {
            target: RabiData(
                target=target,
                data=data.data,
                time_range=effective_time_range,
                rabi_param=rabi_params[target],
                state_centers=self.ctx.state_centers.get(target),
            )
            for target, data in sweep_data.items()
        }

        # create the experiment result
        result = ExperimentResult(
            data=rabi_data,
            rabi_params=rabi_params,
        )

        # return the result
        return result

    def ef_rabi_experiment(
        self,
        *,
        amplitudes: dict[str, float],
        time_range: ArrayLike,
        ramptime: float | None = None,
        frequencies: dict[str, float] | None = None,
        detuning: float | None = None,
        is_damped: bool | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        plot: bool | None = None,
        store_params: bool | None = None,
        **deprecated_options: Any,
    ) -> ExperimentResult[RabiData]:
        """
        Run an EF Rabi experiment and fit parameters.

        Parameters
        ----------
        amplitudes
            EF drive amplitudes per target.
        time_range
            Drive durations used for the sweep.
        detuning
            Optional detuning applied to target frequencies.
        """
        # TODO: Integrate with rabi_experiment
        if is_damped is None:
            is_damped = True
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if plot is None:
            plot = True
        if store_params is None:
            store_params = False

        amplitudes = {
            self.ctx.resolve_ef_label(label): amplitude
            for label, amplitude in amplitudes.items()
        }
        ge_labels = [self.ctx.resolve_ge_label(label) for label in amplitudes]
        ef_labels = [self.ctx.resolve_ef_label(label) for label in amplitudes]

        # drive time range
        time_range = np.array(time_range, dtype=np.float64)

        if ramptime is None:
            ramptime = 0.0

        effective_time_range = time_range + ramptime

        # target frequencies
        if frequencies is None:
            frequencies = {
                target: self.ctx.targets[target].frequency for target in amplitudes
            }
        control_sampling_period = self.ctx.measurement.sampling_period

        # ef rabi sequence with rect pulses of duration T
        def ef_rabi_sequence(T: int) -> PulseSchedule:
            with PulseSchedule() as ps:
                # prepare qubits to the excited state
                for ge in ge_labels:
                    ps.add(ge, self.pulse.x180(ge))
                ps.barrier()
                # apply the ef drive to induce the ef Rabi oscillation
                for ef in ef_labels:
                    ps.add(
                        ef,
                        FlatTop(
                            duration=T + 2 * ramptime,
                            amplitude=amplitudes[ef],
                            tau=ramptime,
                            sampling_period=control_sampling_period,
                        ),
                    )
            return ps

        # detune target frequencies if necessary
        if detuning is not None:
            frequencies = {
                target: frequencies[target] + detuning for target in amplitudes
            }

        # run the Rabi experiment by sweeping the drive time
        sweep_result = self.sweep_parameter(
            sequence=ef_rabi_sequence,
            sweep_range=time_range,
            frequencies=frequencies,
            n_shots=n_shots,
            shot_interval=shot_interval,
            plot=plot,
            **deprecated_options,
        )

        # fit the Rabi oscillation
        ef_rabi_params = {}
        ef_rabi_data = {}
        for qubit, data in sweep_result.data.items():
            ef_label = self.ctx.resolve_ef_label(qubit)
            ge_rabi_param = self.pulse.ge_rabi_params[qubit]
            iq_e = ge_rabi_param.endpoints[1]
            fit_result = fitting.fit_rabi(
                target=qubit,
                times=effective_time_range,
                data=data.data,
                reference_point=iq_e,
                plot=plot,
                is_damped=is_damped,
            )
            if fit_result.status is not FitStatus.SUCCESS:
                ef_rabi_params[ef_label] = RabiParam.nan(target=ef_label)
            else:
                ef_rabi_params[ef_label] = RabiParam(
                    target=ef_label,
                    amplitude=fit_result["amplitude"],
                    frequency=fit_result["frequency"],
                    phase=fit_result["phase"],
                    offset=fit_result["offset"],
                    noise=fit_result["noise"],
                    angle=fit_result["angle"],
                    distance=fit_result["distance"],
                    r2=fit_result["r2"],
                    reference_phase=fit_result["reference_phase"],
                )
            ef_rabi_data[ef_label] = RabiData(
                target=ef_label,
                data=data.data,
                time_range=effective_time_range,
                rabi_param=ef_rabi_params[ef_label],
            )

        # store the Rabi parameters if necessary
        if store_params:
            self.ctx.store_rabi_params(ef_rabi_params)

        # create the experiment result
        result = ExperimentResult(
            data=ef_rabi_data,
            rabi_params=ef_rabi_params,
        )

        # return the result
        return result

    def measure_state_distribution(
        self,
        targets: Collection[str] | str | None = None,
        *,
        n_states: Literal[2, 3] | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_amplification: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> list[MeasureResult]:
        """
        Measure distributions for prepared basis states.

        Parameters
        ----------
        targets
            Target qubits to measure.
        n_states
            Number of states to prepare (2 or 3).
        plot
            Whether to plot IQ distributions.
        """
        if n_states is None:
            n_states = 2
        if plot is None:
            plot = True
        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        states = ["g", "e", "f"][:n_states]
        result = {
            state: self.measure_state(
                dict.fromkeys(targets, state),  # type: ignore
                n_shots=n_shots,
                shot_interval=shot_interval,
                readout_amplitudes=readout_amplitudes,
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
                readout_amplification=readout_amplification,
                **deprecated_options,
            )
            for state in states
        }
        for target in targets:
            data = {
                f"|{state}⟩": result[state].data[target].kerneled for state in states
            }
            if plot:
                viz.scatter_iq_data(
                    data=data,
                    title=f"State distribution : {target}",
                )
        return list(result.values())

    def build_classifier(
        self,
        targets: Collection[str] | str | None = None,
        *,
        n_states: Literal[2, 3] | None = None,
        save_classifier: bool | None = None,
        save_dir: Path | str | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_amplification: bool | None = None,
        simultaneous: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """
        Build state classifiers from measured distributions.

        Parameters
        ----------
        targets
            Target qubits used for classifier training.
        n_states
            Number of basis states to use.
        save_classifier
            Whether to save trained classifiers.
        """
        if save_classifier is None:
            save_classifier = True
        if simultaneous is None:
            simultaneous = False
        if plot is None:
            plot = True
        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)

        if simultaneous:
            return self._build_classifier(
                targets=targets,
                n_states=n_states,
                save_classifier=save_classifier,
                save_dir=save_dir,
                n_shots=n_shots,
                shot_interval=shot_interval,
                readout_amplitudes=readout_amplitudes,
                readout_duration=readout_duration,
                readout_pre_margin=readout_pre_margin,
                readout_post_margin=readout_post_margin,
                readout_amplification=readout_amplification,
                plot=plot,
                **deprecated_options,
            )
        else:
            fidelities = {}
            average_fidelities = {}
            data = {}
            classifiers = {}
            figures: dict[str, go.Figure] = {}
            figure: go.Figure | None = None
            for target in targets:
                result = self._build_classifier(
                    targets=target,
                    n_states=n_states,
                    save_classifier=save_classifier,
                    save_dir=save_dir,
                    n_shots=n_shots,
                    shot_interval=shot_interval,
                    readout_amplitudes=readout_amplitudes,
                    readout_duration=readout_duration,
                    readout_pre_margin=readout_pre_margin,
                    readout_post_margin=readout_post_margin,
                    readout_amplification=readout_amplification,
                    plot=plot,
                    **deprecated_options,
                )
                fidelities[target] = result["readout_fidelities"][target]
                average_fidelities[target] = result["average_readout_fidelity"][target]
                data[target] = result["data"]
                classifiers[target] = result["classifiers"][target]
                if figure is None:
                    figure = result.figure
                if result.figures is not None:
                    figures.update(result.figures)

            return Result(
                data={
                    "readout_fidelities": fidelities,
                    "average_readout_fidelity": average_fidelities,
                    "data": data,
                    "classifiers": classifiers,
                },
                figure=figure,
                figures=figures or None,
            )

    def _build_classifier(
        self,
        targets: Collection[str] | str | None = None,
        *,
        n_states: Literal[2, 3] | None = None,
        save_classifier: bool | None = None,
        save_dir: Path | str | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        readout_amplitudes: dict[str, float] | None = None,
        readout_duration: float | None = None,
        readout_pre_margin: float | None = None,
        readout_post_margin: float | None = None,
        readout_amplification: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        if save_classifier is None:
            save_classifier = True
        if plot is None:
            plot = True
        if targets is None:
            targets = self.ctx.qubit_labels
        elif isinstance(targets, str):
            targets = [targets]
        else:
            targets = list(targets)
        if n_states is None:
            n_states = 2
        normalized_options, deprecated_options = partition_deprecated_options(
            values={"n_shots": n_shots},
            deprecated_options=deprecated_options,
            specs=(DeprecatedOptionSpec("shots", "n_shots", default=10000),),
            stacklevel=4,
        )
        n_shots = normalized_options["n_shots"]

        acquisition_options: dict[str, Any] = {
            "shot_interval": shot_interval,
            "readout_amplitudes": readout_amplitudes,
            "readout_duration": readout_duration,
            "readout_pre_margin": readout_pre_margin,
            "readout_post_margin": readout_post_margin,
            "readout_amplification": readout_amplification,
        }
        # Refresh |g> reference phases before training so GMM phase alignment
        # and stored state_params use a drift-updated baseline.
        self.obtain_reference_points(
            targets, **acquisition_options, **deprecated_options
        )

        results = self.measure_state_distribution(
            targets=targets,
            n_states=n_states,
            n_shots=n_shots,
            plot=False,
            **acquisition_options,
            **deprecated_options,
        )

        data = {
            target: {
                state: result.data[target].kerneled
                for state, result in enumerate(results)
            }
            for target in targets
        }

        classifiers: TargetMap[StateClassifier]
        if self.ctx.classifier_type == "kmeans":
            classifiers = {
                target: StateClassifierKMeans.fit(data[target]) for target in targets
            }
        elif self.ctx.classifier_type == "gmm":
            classifiers = {
                target: StateClassifierGMM.fit(
                    data[target],
                    phase=self.ctx.reference_phases[target],
                )
                for target in targets
            }
        else:
            raise ValueError("Invalid classifier type.")
        self.ctx.measurement.update_classifiers(classifiers)

        if save_classifier:
            for label, classifier in classifiers.items():
                if save_dir is not None:
                    path = Path(save_dir) / self.ctx.chip_id / f"{label}.pkl"
                else:
                    path = Path(CLASSIFIER_DIR) / self.ctx.chip_id / f"{label}.pkl"
                if not path.parent.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                classifier.save(path)

        fidelities = {}
        average_fidelities = {}
        figures: dict[str, go.Figure] = {}
        for target in targets:
            clf = classifiers[target]
            classified = []
            for state in range(n_states):
                predicted_labels = clf.predict(data[target][state])
                figure = viz.make_classification_figure(
                    target=target,
                    data=data[target][state],
                    labels=predicted_labels,
                    centers=clf.centers,
                    stddevs=_get_classifier_stddevs(clf),
                )
                figures[f"{target}_prepared_{state}"] = figure
                if plot:
                    print(f"{target} prepared as |{state}⟩:")
                    viz.show_figure(
                        figure,
                        filename=f"state_classification_{target}_{state}",
                    )
                count = np.bincount(predicted_labels, minlength=clf.n_states)
                classified.append({label: count[label] for label in range(len(count))})
            fidelity = [
                classified[state][state] / sum(classified[state].values())
                for state in range(n_states)
            ]
            fidelities[target] = fidelity
            average_fidelities[target] = np.mean(fidelity)

            if plot:
                print(f"{target}:")
                print(f"  Total shots: {n_shots}")
                for state in range(n_states):
                    print(
                        f"  |{state}⟩ → {classified[state]}, f_{state}: {fidelity[state] * 100:.2f}%"
                    )
                print(
                    f"  Average readout fidelity : {average_fidelities[target] * 100:.2f}%\n\n"
                )

        self.ctx.calib_note.state_params = {
            target: {
                "target": target,
                "centers": {
                    str(state): [center.real, center.imag]
                    for state, center in classifiers[target].centers.items()
                },
                "reference_phase": self.ctx.calib_note.reference_phases[target],
            }
            for target in targets
        }

        return Result(
            data={
                "readout_fidelities": fidelities,
                "average_readout_fidelity": average_fidelities,
                "data": data,
                "classifiers": classifiers,
            },
            figure=next(iter(figures.values()), None),
            figures=figures or None,
        )

    def measure_1q_state_fidelity(
        self,
        target: str,
        *,
        target_state: str | None = None,
        waveform: Waveform | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        reset_awg_and_capunits: bool | None = None,
        use_zvalues: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """
        Measure fidelity of a prepared single-qubit state.

        Parameters
        ----------
        target
            Target qubit label.
        target_state
            Ideal state label for comparison.
        waveform
            Optional waveform used for state preparation.
        """
        if target_state is None:
            target_state = "+"
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=CALIBRATION_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if reset_awg_and_capunits is None:
            reset_awg_and_capunits = True
        if use_zvalues is None:
            use_zvalues = False
        if plot is None:
            plot = False
        if waveform is None:
            measure_result = self.state_tomography(
                sequence={target: []},
                initial_state={target: target_state},
                n_shots=n_shots,
                shot_interval=shot_interval,
                reset_awg_and_capunits=reset_awg_and_capunits,
                use_zvalues=use_zvalues,
                plot=plot,
                **deprecated_options,
            )
        else:
            measure_result = self.state_tomography(
                sequence={target: waveform},
                n_shots=n_shots,
                shot_interval=shot_interval,
                reset_awg_and_capunits=reset_awg_and_capunits,
                use_zvalues=use_zvalues,
                plot=plot,
                **deprecated_options,
            )

        state_vector = measure_result.get(target)
        if state_vector is None:
            raise ValueError(f"No measurement data for target {target}.")

        if target_state == "+":
            target_state_vector = np.array([1.0, 0.0, 0.0])
        elif target_state == "-":
            target_state_vector = np.array([-1.0, 0.0, 0.0])
        elif target_state == "+i":
            target_state_vector = np.array([0.0, 1.0, 0.0])
        elif target_state == "-i":
            target_state_vector = np.array([0.0, -1.0, 0.0])
        elif target_state == "0":
            target_state_vector = np.array([0.0, 0.0, 1.0])
        elif target_state == "1":
            target_state_vector = np.array([0.0, 0.0, -1.0])
        else:
            raise ValueError(f"Invalid target state: {target_state}")

        fidelity = np.abs(np.dot(state_vector, target_state_vector)) ** 2

        print(f"{target}: |{target_state}〉")
        print(f"  Fidelity: {fidelity:.4f}")
        print(f"  Absolute infidelity: {np.abs(1 - fidelity):.4f}")
        print(
            f"  State vector: ({state_vector[0]:.4f}, {state_vector[1]:.4f}, {state_vector[2]:.4f})"
        )
        print(f"  Target state vector: {target_state_vector}")

        return Result(
            data={
                "fidelity": fidelity,
                "absolute_infidelity": np.abs(1 - fidelity),
                "state_vector": state_vector,
                "target_state_vector": target_state_vector,
                "target_state": target_state,
                "target": target,
                "shots": n_shots,
                "interval": shot_interval,
            }
        )

    def state_tomography(
        self,
        sequence: TargetMap[IQArray] | TargetMap[Waveform] | PulseSchedule,
        *,
        x90: TargetMap[Waveform] | None = None,
        initial_state: TargetMap[str] | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        reset_awg_and_capunits: bool | None = None,
        method: Literal["measure", "execute"] | None = None,
        use_zvalues: bool | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """
        Perform single-qubit state tomography.

        Parameters
        ----------
        sequence
            Preparation sequence or schedule.
        initial_state
            Optional state preparation per target.
        method
            Measurement method to use.
        """
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if reset_awg_and_capunits is None:
            reset_awg_and_capunits = True
        if method is None:
            method = "measure"
        if use_zvalues is None:
            use_zvalues = False
        if plot is None:
            plot = False
        if isinstance(sequence, PulseSchedule):
            sequence = sequence.get_sequences()
        else:
            sequence = {
                target: (
                    Arbitrary(waveform)
                    if not isinstance(waveform, Waveform)
                    else waveform
                )
                for target, waveform in sequence.items()
            }

        x90 = x90 or self.pulse.hpi_pulse

        buffer: dict[str, list[float]] = defaultdict(list)

        ordered_qubits = self.ctx.ordered_qubit_labels(list(sequence))
        targets = self.unique_in_order([*sequence.keys(), *ordered_qubits])

        if reset_awg_and_capunits:
            self.ctx.reset_awg_and_capunits(qubits=set(ordered_qubits))

        for basis in ["X", "Y", "Z"]:
            with PulseSchedule(targets) as ps:
                # Initialization pulses
                if initial_state is not None:
                    for qubit in ordered_qubits:
                        if qubit in initial_state:
                            init_pulse = self.pulse.get_pulse_for_state(
                                target=qubit,
                                state=initial_state[qubit],
                            )
                            ps.add(qubit, init_pulse)
                    ps.barrier()

                # Pulse sequences
                for target, waveform in sequence.items():
                    ps.add(target, waveform)
                ps.barrier()

                # Basis transformation pulses
                for qubit in ordered_qubits:
                    x90p = x90[qubit]
                    y90m = x90p.shifted(-np.pi / 2)
                    if basis == "X":
                        ps.add(qubit, y90m)
                    elif basis == "Y":
                        ps.add(qubit, x90p)

            if method == "execute":
                measure_result = self.execute(
                    ps,
                    n_shots=n_shots,
                    shot_interval=shot_interval,
                    reset_awg_and_capunits=False,
                    final_measurement=True,
                    plot=plot,
                    **deprecated_options,
                )
                for qubit, data in measure_result.data.items():
                    rabi_param = self.pulse.rabi_params[qubit]
                    if rabi_param is None:
                        raise ValueError("Rabi parameters are not stored.")
                    values = data[-1].kerneled
                    values_rotated = values * np.exp(-1j * rabi_param.angle)
                    values_normalized = (
                        np.imag(values_rotated) - rabi_param.offset
                    ) / rabi_param.amplitude
                    buffer[qubit] += [values_normalized]
            else:
                measure_result = self.measure(
                    ps,
                    n_shots=n_shots,
                    shot_interval=shot_interval,
                    reset_awg_and_capunits=False,
                    plot=plot,
                    **deprecated_options,
                )
                for qubit, data in measure_result.data.items():
                    rabi_param = self.pulse.rabi_params[qubit]
                    if rabi_param is None:
                        raise ValueError("Rabi parameters are not stored.")

                    if use_zvalues:
                        p = data.kerneled
                        g, e = (
                            self.ctx.state_centers[qubit][0],
                            self.ctx.state_centers[qubit][1],
                        )
                        v_ge = e - g
                        v_gp = p - g
                        v_gp_proj = np.real(v_gp * np.conj(v_ge)) / np.abs(v_ge)
                        values_normalized = 1 - 2 * np.abs(v_gp_proj) / np.abs(v_ge)
                    else:
                        values_normalized = float(rabi_param.normalize(data.kerneled))

                    buffer[qubit] += [values_normalized]

        result = {
            qubit: (
                values[0],  # X
                values[1],  # Y
                values[2],  # Z
            )
            for qubit, values in buffer.items()
        }
        return Result(data=result)

    def state_evolution_tomography(
        self,
        *,
        sequences: (
            Sequence[PulseSchedule]
            | Sequence[TargetMap[Waveform]]
            | Sequence[TargetMap[IQArray]]
        ),
        x90: TargetMap[Waveform] | None = None,
        initial_state: TargetMap[str] | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        reset_awg_and_capunits: bool | None = None,
        method: Literal["measure", "execute"] | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """
        Perform tomography over a sequence of states.

        Parameters
        ----------
        sequences
            Sequences to measure in order.
        initial_state
            Optional initial state preparation per target.
        method
            Measurement method to use.
        """
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if reset_awg_and_capunits is None:
            reset_awg_and_capunits = True
        if method is None:
            method = "measure"
        if plot is None:
            plot = True
        buffer: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

        if reset_awg_and_capunits:
            initial_sequence = sequences[0]
            if isinstance(initial_sequence, PulseSchedule):
                ordered_qubits = self.ctx.ordered_qubit_labels(initial_sequence.labels)
            else:
                ordered_qubits = self.ctx.ordered_qubit_labels(list(initial_sequence))
            self.ctx.reset_awg_and_capunits(qubits=set(ordered_qubits))

        for sequence in tqdm(sequences):
            state_vectors = self.state_tomography(
                sequence=sequence,
                x90=x90,
                initial_state=initial_state,
                n_shots=n_shots,
                shot_interval=shot_interval,
                reset_awg_and_capunits=False,
                method=method,
                plot=False,
                **deprecated_options,
            )
            for target, state_vector in state_vectors.items():
                buffer[target].append(state_vector)

        result = {target: np.array(states) for target, states in buffer.items()}

        if plot:
            for target, states in result.items():
                print(f"State evolution : {target}")
                qcv.display_bloch_sphere_from_bloch_vectors(states)

        return Result(data=result)

    def partial_waveform(self, waveform: Waveform, index: int) -> Waveform:
        """Return a partial waveform up to the given index."""
        # If the index is 0, return an empty Pulse as the initial state.
        if index == 0:
            return Arbitrary([])

        elif isinstance(waveform, Pulse):
            # If the index is greater than the waveform length, return the waveform itself.
            if index >= waveform.length:
                return waveform
            # If the index is less than the waveform length, return a partial waveform.
            else:
                return Arbitrary(waveform.values[0 : index - 1])

        # If the waveform is a PulseArray, we need to extract the partial sequence.
        elif isinstance(waveform, PulseArray):
            offset = 0
            pulse_array = PulseArray([])

            # Iterate over the objects in the PulseArray.
            for obj in waveform.elements:
                # If the object is a PhaseShift gate, we can simply add it to the array.
                if isinstance(obj, PhaseShift):
                    pulse_array.add(obj)
                    continue
                elif isinstance(obj, Pulse):
                    # If the index become equal to the offset, we can stop iterating.
                    if index == offset:
                        break
                    # If the endpoint of obj is greater than the index, add the partial Pulse and break.
                    elif obj.length > index - offset:
                        pulse = Arbitrary(obj.values[0 : index - offset])
                        pulse_array.add(pulse)
                        break
                    # If the endpoint of obj is less than or equal to the index, add the whole Pulse.
                    else:
                        pulse_array.add(obj)
                        offset += obj.length
                        # NOTE: Don't break here even offset become equal to index,
                        # because we may have PhaseShift gates after the Pulse.
                else:
                    # NOTE: PulseArray should be flattened before calling this function.
                    logger.error(f"Invalid type: {type(obj)}")
            return pulse_array
        else:
            logger.error(f"Invalid type: {type(waveform)}")
            return waveform

    def pulse_tomography(
        self,
        sequence: PulseSchedule | TargetMap[Waveform] | TargetMap[IQArray],
        *,
        x90: TargetMap[Waveform] | None = None,
        initial_state: TargetMap[str] | None = None,
        n_samples: int | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        method: Literal["measure", "execute"] | None = None,
        plot: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """
        Reconstruct state evolution across a pulse waveform.

        Parameters
        ----------
        sequence
            Pulse schedule or waveform map to analyze.
        n_samples
            Number of samples taken along the waveform.
        method
            Measurement method to use.
        """
        if n_samples is None:
            n_samples = 100
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if method is None:
            method = "measure"
        if plot is None:
            plot = True
        self.pulse.validate_rabi_params()

        if isinstance(sequence, PulseSchedule):
            pulses = sequence.get_sequences()
        else:
            pulses = {}
            pulse_length_set = set()
            for target, waveform in sequence.items():
                if isinstance(waveform, Waveform):
                    pulse = waveform
                elif isinstance(waveform, Sequence):
                    pulse = Arbitrary(waveform)
                else:
                    raise TypeError("Invalid waveform.")
                pulses[target] = pulse
                pulse_length_set.add(pulse.length)
            if len(pulse_length_set) != 1:
                raise ValueError("The lengths of the waveforms must be the same.")

        pulse_length = next(iter(pulses.values())).length

        if plot:
            if isinstance(sequence, PulseSchedule):
                sequence.plot(title="Pulse sequence")
            else:
                for target in pulses:
                    pulses[target].plot(title=f"Waveform : {target}")

        if n_samples is None or pulse_length < n_samples:
            indices = np.arange(pulse_length + 1)
        else:
            indices = np.linspace(0, pulse_length, n_samples).astype(int)

        flattened_pulses = {
            target: pulse.flattened() if isinstance(pulse, PulseArray) else pulse
            for target, pulse in pulses.items()
        }

        sequences = [
            {
                target: self.partial_waveform(pulse, int(i))
                for target, pulse in flattened_pulses.items()
            }
            for i in indices
        ]

        result = self.state_evolution_tomography(
            sequences=sequences,
            x90=x90,
            initial_state=initial_state,
            n_shots=n_shots,
            shot_interval=shot_interval,
            method=method,
            plot=plot,
            **deprecated_options,
        )

        if plot:
            times = indices * self.ctx.measurement.sampling_period
            for target, states in result.items():
                viz.plot_bloch_vectors(
                    times=times,
                    bloch_vectors=states,
                    title=f"State evolution : {target}",
                )

        return result

    def measure_population(
        self,
        sequence: TargetMap[IQArray] | TargetMap[Waveform] | PulseSchedule,
        *,
        fit_gmm: bool | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        **deprecated_options: Any,
    ) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
        """
        Measure population probabilities for each target.

        Parameters
        ----------
        sequence
            Sequence to measure.
        fit_gmm
            Whether to estimate probabilities using GMM.
        """
        if fit_gmm is None:
            fit_gmm = False
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if self.ctx.classifiers is None:
            raise ValueError("Classifiers are not built. Run `build_classifier` first.")

        result = self.measure(
            sequence,
            mode="single",
            n_shots=n_shots,
            shot_interval=shot_interval,
            **deprecated_options,
        )
        if fit_gmm:
            probabilities = {
                target: self.ctx.classifiers[target].estimate_weights(
                    result.data[target].kerneled
                )
                for target in result.data
            }
            standard_deviations = {
                target: np.zeros_like(probabilities[target]) for target in probabilities
            }
        else:
            probabilities = {
                target: data.probabilities for target, data in result.data.items()
            }
            standard_deviations = {
                target: data.standard_deviations for target, data in result.data.items()
            }
        return probabilities, standard_deviations

    def measure_population_dynamics(
        self,
        *,
        sequence: ParametricPulseSchedule | ParametricWaveformDict,
        params_list: Sequence | NDArray,
        fit_gmm: bool | None = None,
        xlabel: str | None = None,
        scatter_mode: str | None = None,
        show_error: bool | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        **deprecated_options: Any,
    ) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]]]:
        """
        Measure population dynamics over a parameter sweep.

        Parameters
        ----------
        sequence
            Parametric sequence evaluated for each parameter.
        params_list
            Parameter values to sweep.
        show_error
            Whether to display error bars.
        """
        if fit_gmm is None:
            fit_gmm = False
        if xlabel is None:
            xlabel = "Index"
        if scatter_mode is None:
            scatter_mode = "lines+markers"
        if show_error is None:
            show_error = True
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if isinstance(params_list[0], int):
            x = params_list
        else:
            try:
                float(params_list[0])
                x = params_list
            except ValueError:
                x = np.arange(len(params_list))

        buffer_pops = defaultdict(list)
        buffer_errs = defaultdict(list)

        for params in tqdm(params_list):
            prob_dict, err_dict = self.measure_population(
                sequence=sequence(params),
                fit_gmm=fit_gmm,
                n_shots=n_shots,
                shot_interval=shot_interval,
                **deprecated_options,
            )
            for target, probs in prob_dict.items():
                buffer_pops[target].append(probs)
            for target, errors in err_dict.items():
                buffer_errs[target].append(errors)

        result_pops = {
            target: np.array(buffer_pops[target]).T for target in buffer_pops
        }
        result_errs = {
            target: np.array(buffer_errs[target]).T for target in buffer_errs
        }

        for target in result_pops:
            fig = viz.make_figure()
            for state, probs in enumerate(result_pops[target]):
                fig.add_scatter(
                    name=f"|{state}⟩",
                    mode=scatter_mode,
                    x=x,
                    y=probs,
                    error_y=(
                        dict(
                            type="data",
                            array=result_errs[target][state],
                            visible=True,
                            thickness=1.5,
                            width=3,
                        )
                        if show_error
                        else None
                    ),
                    marker=dict(size=5),
                )
            fig.update_layout(
                title=f"Population dynamics : {target}",
                xaxis_title=xlabel,
                yaxis_title="Probability",
                yaxis_range=[-0.1, 1.1],
            )
            fig.show(
                config={
                    "toImageButtonOptions": {
                        "format": "png",
                        "scale": 3,
                    },
                }
            )

        return result_pops, result_errs

    def measure_bell_state(
        self,
        control_qubit: str,
        target_qubit: str,
        *,
        control_basis: str | None = None,
        target_basis: str | None = None,
        zx90: PulseSchedule | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        plot: bool | None = None,
        plot_sequence: bool | None = None,
        plot_raw: bool | None = None,
        plot_mitigated: bool | None = None,
        save_image: bool | None = None,
        reset_awg_and_capunits: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """
        Measure Bell-state probabilities in a specified basis.

        Parameters
        ----------
        control_qubit
            Control qubit label.
        target_qubit
            Target qubit label.
        control_basis
            Measurement basis for the control qubit.
        target_basis
            Measurement basis for the target qubit.
        """
        if control_basis is None:
            control_basis = "Z"
        if target_basis is None:
            target_basis = "Z"
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if plot is None:
            plot = True
        if plot_sequence is None:
            plot_sequence = False
        if plot_raw is None:
            plot_raw = True
        if plot_mitigated is None:
            plot_mitigated = True
        if save_image is None:
            save_image = True
        if reset_awg_and_capunits is None:
            reset_awg_and_capunits = True
        if self.ctx.state_centers is None:
            self.build_classifier(plot=False)

        pair = [control_qubit, target_qubit]

        with PulseSchedule(pair) as ps:
            # prepare |+⟩|0⟩
            ps.add(control_qubit, self.pulse.y90(control_qubit))

            # create |0⟩|0⟩ + |1⟩|1⟩
            ps.call(
                self.pulse.cnot(
                    control_qubit,
                    target_qubit,
                    zx90=zx90,
                )
            )

            # apply the control basis transformation
            if control_basis == "X":
                ps.add(control_qubit, self.pulse.y90m(control_qubit))
            elif control_basis == "Y":
                ps.add(control_qubit, self.pulse.x90(control_qubit))

            # apply the target basis transformation
            if target_basis == "X":
                ps.add(target_qubit, self.pulse.y90m(target_qubit))
            elif target_basis == "Y":
                ps.add(target_qubit, self.pulse.x90(target_qubit))

        result = self.measure(
            ps,
            mode="single",
            n_shots=n_shots,
            shot_interval=shot_interval,
            reset_awg_and_capunits=reset_awg_and_capunits,
            **deprecated_options,
        )

        basis_labels = result.get_basis_labels(pair)
        prob_dict_raw = result.get_probabilities(pair)
        # Ensure all basis labels are present in the raw probabilities
        prob_dict_raw = {label: prob_dict_raw.get(label, 0) for label in basis_labels}
        prob_dict_mitigated = result.get_mitigated_probabilities(pair)

        labels = [f"|{i}⟩" for i in prob_dict_raw]
        prob_arr_raw = np.array(list(prob_dict_raw.values()))
        prob_arr_mitigated = np.array(list(prob_dict_mitigated.values()))

        fig = viz.make_figure()
        if plot_raw:
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=prob_arr_raw,
                    name="Raw",
                )
            )
        if plot_mitigated:
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=prob_arr_mitigated,
                    name="Mitigated",
                )
            )
        fig.update_layout(
            title=f"Bell state measurement: {control_qubit}-{target_qubit}",
            xaxis_title=f"State ({control_basis}{target_basis} basis)",
            yaxis_title="Probability",
            barmode="group",
            yaxis_range=[0, 1],
        )
        if plot:
            if plot_sequence:
                ps.plot(
                    title=f"Bell state measurement: {control_basis}{target_basis} basis"
                )
            fig.show(
                config={
                    "toImageButtonOptions": {
                        "format": "png",
                        "scale": 3,
                    },
                }
            )

            for label, p, mp in zip(
                labels,
                prob_arr_raw,
                prob_arr_mitigated,
                strict=True,
            ):
                print(f"{label} : {p:.2%} -> {mp:.2%}")

        if save_image:
            viz.save_figure(
                fig,
                f"bell_state_measurement_{control_qubit}-{target_qubit}",
            )

        return Result(
            data={
                "raw": prob_arr_raw,
                "mitigated": prob_arr_mitigated,
                "result": result,
                # TODO: Remove this legacy payload key after callers migrate to .figure.
                "figure": fig,
            },
            figure=fig,
        )

    def bell_state_tomography(
        self,
        control_qubit: str,
        target_qubit: str,
        *,
        readout_mitigation: bool | None = None,
        zx90: PulseSchedule | None = None,
        n_shots: int | None = None,
        shot_interval: float | None = None,
        plot: bool | None = None,
        save_image: bool | None = None,
        mle_fit: bool | None = None,
        **deprecated_options: Any,
    ) -> Result:
        """
        Perform two-qubit state tomography for a Bell state.

        Parameters
        ----------
        control_qubit
            Control qubit label.
        target_qubit
            Target qubit label.
        readout_mitigation
            Whether to apply readout mitigation.
        """
        if readout_mitigation is None:
            readout_mitigation = True
        n_shots, shot_interval, deprecated_options = self.resolve_shot_options(
            n_shots=n_shots,
            shot_interval=shot_interval,
            deprecated_options=deprecated_options,
            n_shots_default=DEFAULT_SHOTS,
            shot_interval_default=DEFAULT_INTERVAL,
        )
        if plot is None:
            plot = True
        if save_image is None:
            save_image = True
        if mle_fit is None:
            mle_fit = True

        """Performs full state tomography on a n-qubit GHZ state.

        This involves:
        1. Measuring the GHZ state in all 3^n Pauli bases.
        2. Calculating the expectation values for all 4^n Pauli strings.
        3. Reconstructing the 2^n x 2^n density matrix using linear inversion or MLE.
        4. Calculating the fidelity with the ideal GHZ state.
        5. Plotting the resulting density matrix.

        Parameters
        ----------
        entangle_steps : list[tuple[str, str]]
            List of tuples representing the entanglement steps, e.g., [("Q00", "Q01"), ("Q01", "Q02")].
        readout_mitigation : bool
            Whether to apply readout error mitigation.
        shots : int
            Number of shots for each measurement.
        interval : float
            Time interval between measurements.
        plot : bool
            Whether to plot the resulting density matrix.
        save_image : bool
            Whether to save the plot as an image.
        mle_fit : bool
            Whether to use Maximum Likelihood Estimation (MLE) for density matrix reconstruction.

        Returns
        -------
        dict
            A dictionary containing:
            - "probabilities": Measured probabilities in all bases.
            - "expected_values": Calculated expectation values for all Pauli strings.
            - "density_matrix": Reconstructed density matrix.
            - "fidelity": Fidelity with the ideal GHZ state.
            - "figure": Plotly figure of the density matrix.
        """
        n_qubits = 2
        dim = 2**n_qubits
        probabilities = {}
        for control_basis, target_basis in tqdm(
            product(["X", "Y", "Z"], repeat=n_qubits),
            desc="Measuring Bell state",
        ):
            result = self.measure_bell_state(
                control_qubit,
                target_qubit,
                control_basis=control_basis,
                target_basis=target_basis,
                zx90=zx90,
                n_shots=n_shots,
                shot_interval=shot_interval,
                plot=False,
                save_image=False,
                **deprecated_options,
            )
            basis = f"{control_basis}{target_basis}"
            if readout_mitigation:
                probabilities[basis] = result["mitigated"]
            else:
                probabilities[basis] = result["raw"]

        expected_values = {}
        paulis = {
            "I": np.array([[1, 0], [0, 1]]),
            "X": np.array([[0, 1], [1, 0]]),
            "Y": np.array([[0, -1j], [1j, 0]]),
            "Z": np.array([[1, 0], [0, -1]]),
        }
        rho = np.zeros((dim, dim), dtype=np.complex128)
        for control_basis, control_pauli in paulis.items():
            for target_basis, target_pauli in paulis.items():
                basis = f"{control_basis}{target_basis}"
                # calculate the expectation values
                if basis == "II":
                    # II is always 1
                    # 00: +1, 01: +1, 10: +1, 11: +1
                    p = probabilities["ZZ"]
                    e = p[0b00] + p[0b01] + p[0b10] + p[0b11]
                elif basis in ["IX", "IY", "IZ"]:
                    # ignore the first qubit
                    # 00: +1, 01: -1, 10: +1, 11: -1
                    p = probabilities[f"Z{target_basis}"]
                    e = p[0b00] - p[0b01] + p[0b10] - p[0b11]
                elif basis in ["XI", "YI", "ZI"]:
                    # ignore the second qubit
                    # 00: +1, 01: +1, 10: -1, 11: -1
                    p = probabilities[f"{control_basis}Z"]
                    e = p[0b00] + p[0b01] - p[0b10] - p[0b11]
                else:
                    # two-qubit basis
                    # 00: +1, 01: -1, 10: -1, 11: +1
                    p = probabilities[basis]
                    e = p[0b00] - p[0b01] - p[0b10] + p[0b11]
                pauli = np.kron(control_pauli, target_pauli)
                rho += e * pauli
                expected_values[basis] = e

        if mle_fit:
            rho = mle_fit_density_matrix(expected_values)
        else:
            rho = rho / dim

        bell_state = np.zeros((dim, 1), dtype=np.complex128)
        bell_state[0, 0] = 1 / np.sqrt(2)
        bell_state[-1, 0] = 1 / np.sqrt(2)
        fidelity = np.real(bell_state.T.conj() @ rho @ bell_state).item()

        fig = plot_ghz_state_tomography(
            rho=np.asarray(rho, dtype=np.complex64),
            qubits=[control_qubit, target_qubit],
            fidelity=fidelity,
            plot=plot,
            save_image=save_image,
            width=600,
            height=366,
            file_name=f"bell_state_tomography_{control_qubit}-{target_qubit}",
        )["figure"]

        return Result(
            data={
                "probabilities": probabilities,
                "expected_values": expected_values,
                "density_matrix": rho,
                "fidelity": fidelity,
                # TODO: Remove this legacy payload key after callers migrate to .figure.
                "figure": fig,
            },
            figure=fig,
        )
