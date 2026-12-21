"""Tests for QuEL-1 adapter handling of silent (all-zero) generator channels."""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from typing import Any, cast

import pytest
from qxdriver_quel1 import driver as direct
from qxdriver_quel1.runtime.sequencer_core import Sequencer
from qxpulse import Blank, Gaussian, PulseSchedule

from qubex.backend.quel1 import SAMPLING_PERIOD_NS
from qubex.measurement.adapters.backend_adapter import Quel1MeasurementBackendAdapter
from qubex.measurement.measurement_constraint_profile import (
    MeasurementConstraintProfile,
)
from qubex.measurement.models.capture_schedule import Capture, CaptureSchedule
from qubex.measurement.models.measurement_config import MeasurementConfig
from qubex.measurement.models.measurement_schedule import MeasurementSchedule

_PULSE_DURATION = 64.0

# Readout box: read_out=1, ctrl=2 (outputs); read_in=0 (input).
# Control box: ctrl=5, ctrl=6 (outputs); read_in=7 (input).
_BOX_PORTS: dict[str, tuple[set[int], set[int]]] = {
    "B0": ({0}, {1, 2}),
    "B1": ({7}, {5, 6}),
}

_Placement = dict[str, list[tuple[str, int, int]]]

_MIXED_MUX_PLACEMENT: _Placement = {
    "Q00": [("B1", 5, 0)],
    "Q01": [("B1", 6, 0)],
    "RQ00": [("B0", 1, 0), ("B0", 0, 0)],
    "RQ01": [("B0", 1, 1), ("B0", 0, 1)],
}


class _FakeBox:
    def __init__(self, inputs: set[int], outputs: set[int]) -> None:
        self._inputs = inputs
        self._outputs = outputs

    def get_input_ports(self) -> set[int]:
        return set(self._inputs)

    def get_output_ports(self) -> set[int]:
        return set(self._outputs)

    @staticmethod
    def _decode_port(port: int) -> tuple[int, None]:
        return port, None

    @staticmethod
    def _convert_any_port(port: int) -> tuple[int, None]:
        return port, None


class _BoxPoolStub:
    def get_box(self, box_name: str) -> tuple[_FakeBox, None]:
        inputs, outputs = _BOX_PORTS[box_name]
        return _FakeBox(inputs, outputs), None


class _BackendControllerStub:
    def __init__(
        self,
        *,
        placement: _Placement,
        sysdb_trigger: dict[tuple[str, int], tuple[str, int, int]] | None = None,
        system_trigger: dict[tuple[str, int], tuple[str, int, int]] | None = None,
    ) -> None:
        self.placement = placement
        self.boxpool = _BoxPoolStub()
        self.qubecalib = SimpleNamespace(
            sysdb=SimpleNamespace(trigger=sysdb_trigger or {})
        )
        self.quel1system = SimpleNamespace(trigger=system_trigger or {})

    def get_resource_map(self, targets: list[str]) -> dict[str, list[dict[str, Any]]]:
        return {
            target: [
                {
                    "box": SimpleNamespace(box_name=box_name),
                    "port": SimpleNamespace(port=port),
                    "channel_number": channel,
                }
                for box_name, port, channel in self.placement[target]
            ]
            for target in targets
        }


class _MinimalBackendControllerStub:
    def get_resource_map(self, targets: list[str]) -> dict[str, list[dict[str, Any]]]:
        return {target: [{}] for target in targets}


class _ExperimentSystemStub:
    control_params = SimpleNamespace(capture_delay_word={0: 0, 1: 0})

    def __init__(self) -> None:
        self._mux_by_qubit = {"Q00": 0, "Q01": 1}

    @staticmethod
    def resolve_qubit_label(label: str) -> str:
        if label.startswith("RQ"):
            return label[1:]
        if label.startswith("Q"):
            return label
        raise ValueError(label)

    def get_mux_by_qubit(self, qubit: str) -> SimpleNamespace:
        return SimpleNamespace(index=self._mux_by_qubit[qubit])

    @staticmethod
    def get_diff_frequency(target: str) -> float:
        _ = target
        return 0.0

    @staticmethod
    def get_target(target: str) -> SimpleNamespace:
        if target in {"Q00", "Q01", "RQ00", "RQ01"}:
            return SimpleNamespace(sideband="U")
        raise KeyError(target)

    @staticmethod
    def get_awg_frequency(target: str) -> float:
        _ = target
        return 0.0


def _make_adapter(backend: object) -> Any:
    adapter = cast(
        Any,
        Quel1MeasurementBackendAdapter(
            backend_controller=cast(Any, backend),
            experiment_system=cast(Any, _ExperimentSystemStub()),
            constraint_profile=MeasurementConstraintProfile.quel1(
                sampling_period_ns=SAMPLING_PERIOD_NS
            ),
        ),
    )

    def _gen(
        self: Quel1MeasurementBackendAdapter,
        *,
        target_name: str,
        real: Any,
        imag: Any,
        modulation_frequency: float,
    ) -> SimpleNamespace:
        _ = (self, modulation_frequency)
        return SimpleNamespace(
            target_name=target_name,
            sub_sequences=[SimpleNamespace(real=real, imag=imag)],
        )

    def _cap(
        self: Quel1MeasurementBackendAdapter,
        *,
        target_name: str,
        modulation_frequency: float,
        capture_delay: int,
        capture_slots: list[tuple[int, int]],
    ) -> SimpleNamespace:
        _ = (self, modulation_frequency, capture_delay, capture_slots)
        return SimpleNamespace(target_name=target_name)

    adapter._create_gen_sampled_sequence = MethodType(_gen, adapter)  # noqa: SLF001
    adapter._create_cap_sampled_sequence = MethodType(_cap, adapter)  # noqa: SLF001
    return adapter


def _pulse(amplitude: float) -> Blank | Gaussian:
    if amplitude == 0.0:
        return Blank(_PULSE_DURATION)
    return Gaussian(duration=_PULSE_DURATION, amplitude=amplitude, sigma=16.0)


def _make_schedule(
    *,
    amplitudes: dict[str, float],
    capture_targets: list[str],
) -> MeasurementSchedule:
    with PulseSchedule(list(amplitudes)) as pulse_schedule:
        for label, amplitude in amplitudes.items():
            pulse_schedule.add(label, _pulse(amplitude))
    return MeasurementSchedule(
        pulse_schedule=pulse_schedule,
        capture_schedule=CaptureSchedule(
            captures=[
                Capture(channels=[target], start_time=0.0, duration=_PULSE_DURATION)
                for target in capture_targets
            ]
        ),
    )


def _make_config() -> MeasurementConfig:
    return MeasurementConfig(
        n_shots=1,
        shot_interval=1024.0,
        shot_averaging=True,
        time_integration=False,
        state_classification=False,
    )


def _build_payload(backend: object, schedule: MeasurementSchedule) -> Any:
    adapter = _make_adapter(backend)
    request = adapter.build_execution_request(schedule=schedule, config=_make_config())
    return request.payload


def _select_trigger(
    payload: Any,
    *,
    trigger: dict[tuple[str, int], tuple[str, int, int]] | None = None,
) -> list[Any]:
    """Run the driver trigger selection over settings derived from the payload."""
    settings: list[Any] = []
    for target, mappings in payload.resource_map.items():
        for runit, mapping in enumerate(mappings):
            box_name = mapping["box"].box_name
            port = mapping["port"].port
            inputs, outputs = _BOX_PORTS[box_name]
            if port in inputs and target in payload.cap_sampled_sequence:
                settings.append(
                    direct.RunitSetting(
                        runit=direct.RunitId(box=box_name, port=port, runit=runit),
                        cprm=cast(Any, None),
                    )
                )
            elif port in outputs and target in payload.gen_sampled_sequence:
                settings.append(
                    direct.AwgSetting(
                        awg=direct.AwgId(
                            box=box_name,
                            port=port,
                            channel=mapping["channel_number"],
                        ),
                        wseq=cast(Any, None),
                    )
                )
    system = SimpleNamespace(
        box={
            name: _FakeBox(inputs, outputs)
            for name, (inputs, outputs) in _BOX_PORTS.items()
        },
        trigger=trigger or {},
    )
    sequencer = cast(Any, object.__new__(Sequencer))
    return sequencer.select_trigger(system, settings)


def _payload_boxes(payload: Any) -> set[str]:
    return {
        mapping["box"].box_name
        for mappings in payload.resource_map.values()
        for mapping in mappings
    }


def test_build_execution_request_omits_silent_control_box_for_mixed_mux_readout() -> (
    None
):
    """Given a silent control channel on another box, when building a request, then only the readout box remains."""
    backend = _BackendControllerStub(placement=_MIXED_MUX_PLACEMENT)
    schedule = _make_schedule(
        amplitudes={"Q00": 0.0, "RQ00": 0.1},
        capture_targets=["RQ00"],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"RQ00"}
    assert set(payload.resource_map) == {"RQ00"}
    assert set(payload.cap_sampled_sequence) == {"RQ00"}
    assert _payload_boxes(payload) == {"B0"}
    assert _select_trigger(payload)


def test_build_execution_request_keeps_active_control_channel_with_readout() -> None:
    """Given a non-zero control channel and a readout pulse, when building a request, then both channels are emitted."""
    backend = _BackendControllerStub(placement=_MIXED_MUX_PLACEMENT)
    schedule = _make_schedule(
        amplitudes={"Q00": 0.2, "RQ00": 0.1},
        capture_targets=["RQ00"],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"Q00", "RQ00"}
    assert set(payload.resource_map) == {"Q00", "RQ00"}


def test_build_execution_request_keeps_zero_amplitude_readout_channel_for_capture() -> (
    None
):
    """Given a zero-amplitude readout channel used for capture, when building a request, then it is kept while the silent control channel is omitted."""
    backend = _BackendControllerStub(placement=_MIXED_MUX_PLACEMENT)
    schedule = _make_schedule(
        amplitudes={"Q00": 0.0, "RQ00": 0.0},
        capture_targets=["RQ00"],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"RQ00"}
    assert set(payload.resource_map) == {"RQ00"}
    assert set(payload.cap_sampled_sequence) == {"RQ00"}
    assert _select_trigger(payload)


def test_build_execution_request_omits_only_silent_control_channels_in_multi_qubit_schedule() -> (
    None
):
    """Given one silent and one active control channel, when building a request, then only the silent non-capture channel is omitted."""
    backend = _BackendControllerStub(placement=_MIXED_MUX_PLACEMENT)
    schedule = _make_schedule(
        amplitudes={"Q00": 0.0, "Q01": 0.2, "RQ00": 0.1, "RQ01": 0.1},
        capture_targets=["RQ00", "RQ01"],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"Q01", "RQ00", "RQ01"}
    assert set(payload.resource_map) == {"Q01", "RQ00", "RQ01"}


@pytest.mark.parametrize("trigger_source", ["sysdb", "quel1system"])
def test_build_execution_request_keeps_silent_channel_providing_explicit_trigger(
    trigger_source: str,
) -> None:
    """Given an explicit trigger pinned to a silent AWG, when building a request, then that AWG is kept and trigger selection succeeds."""
    trigger = {("B0", 0): ("B0", 2, 0)}
    placement = {**_MIXED_MUX_PLACEMENT, "Q00": [("B0", 2, 0)]}
    backend = _BackendControllerStub(
        placement=placement,
        sysdb_trigger=trigger if trigger_source == "sysdb" else None,
        system_trigger=trigger if trigger_source == "quel1system" else None,
    )
    schedule = _make_schedule(
        amplitudes={"Q00": 0.0, "RQ00": 0.1},
        capture_targets=["RQ00"],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"Q00", "RQ00"}
    assert set(payload.resource_map) == {"Q00", "RQ00"}
    triggers = _select_trigger(payload, trigger=trigger)
    assert direct.AwgId(box="B0", port=2, channel=0) in {
        setting.trigger_awg for setting in triggers
    }


def test_build_execution_request_keeps_silent_channel_as_only_awg_on_capture_box() -> (
    None
):
    """Given read-out and read-in on different boxes, when the capture box has only a silent AWG, then that AWG is kept and trigger selection succeeds."""
    placement = {
        **_MIXED_MUX_PLACEMENT,
        "RQ00": [("B0", 1, 0), ("B1", 7, 0)],
    }
    backend = _BackendControllerStub(placement=placement)
    schedule = _make_schedule(
        amplitudes={"Q00": 0.0, "RQ00": 0.1},
        capture_targets=["RQ00"],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"Q00", "RQ00"}
    assert set(payload.resource_map) == {"Q00", "RQ00"}
    triggers = _select_trigger(payload)
    assert {setting.triggerd_port for setting in triggers} == {7}


def test_build_execution_request_keeps_silent_channels_when_placement_is_unavailable() -> (
    None
):
    """Given a controller without box placement information, when building a request, then silent channels are kept."""
    backend = _MinimalBackendControllerStub()
    schedule = _make_schedule(
        amplitudes={"Q00": 0.0, "RQ00": 0.1},
        capture_targets=["RQ00"],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"Q00", "RQ00"}
    assert set(payload.resource_map) == {"Q00", "RQ00"}


def test_build_execution_request_keeps_silent_channels_without_captures() -> None:
    """Given a schedule without captures, when building a request, then silent channels are kept."""
    backend = _BackendControllerStub(placement=_MIXED_MUX_PLACEMENT)
    schedule = _make_schedule(
        amplitudes={"Q00": 0.0},
        capture_targets=[],
    )

    payload = _build_payload(backend, schedule)

    assert set(payload.gen_sampled_sequence) == {"Q00"}
    assert set(payload.resource_map) == {"Q00"}
