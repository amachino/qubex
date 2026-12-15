"""Tests for QuEL-1 adapter interval guard behavior."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from qxpulse import Blank, PulseSchedule

from qubex.backend.quel1 import Quel1ExecutionPayload
from qubex.backend.quel1.compat.driver_loader import load_quel1_driver
from qubex.measurement.adapters.backend_adapter import Quel1MeasurementBackendAdapter
from qubex.measurement.classifiers import StateClassifierLinear
from qubex.measurement.models.capture_schedule import CaptureSchedule
from qubex.measurement.models.measurement_config import MeasurementConfig
from qubex.measurement.models.measurement_schedule import MeasurementSchedule
from qubex.measurement.models.quel1_measurement_options import Quel1MeasurementOptions


class _BackendControllerStub:
    def __init__(self) -> None:
        self.targets: list[str] = []
        self.qubecalib = SimpleNamespace(sysdb=SimpleNamespace(skew={}, port_skew={}))
        self.is_connected = False

    def get_resource_map(self, targets: list[str]) -> dict[str, list[dict[str, Any]]]:
        self.targets = targets
        return {
            target: [
                {
                    "box": SimpleNamespace(box_name="B0"),
                    "port": SimpleNamespace(port=port),
                }
                for port in ((0, 1) if target == "RQ00" else (8,))
            ]
            for target in targets
        }


class _ExperimentSystemStub:
    def __init__(self, sideband_by_target: dict[str, str]) -> None:
        self.sideband_by_target = sideband_by_target
        self.control_system = SimpleNamespace(
            get_port=lambda box, port: SimpleNamespace(is_output_port=port != 0)
        )

    def get_target(self, target: str) -> SimpleNamespace:
        return SimpleNamespace(sideband=self.sideband_by_target[target])


def _gen_sequence(length: int) -> SimpleNamespace:
    return SimpleNamespace(
        padding=0, sub_sequences=[SimpleNamespace(real=np.zeros(length))]
    )


def _cap_sequence(*, delay: int, duration: int) -> Any:
    driver = load_quel1_driver()
    return driver.CapSampledSequence(
        target_name="RQ00",
        prev_blank=0,
        post_blank=None,
        repeats=None,
        original_prev_blank=0,
        original_post_blank=None,
        modulation_frequency=0.0,
        sub_sequences=[
            driver.CapSampledSubSequence(
                prev_blank=delay,
                post_blank=None,
                original_prev_blank=0,
                original_post_blank=None,
                repeats=None,
                capture_slots=[
                    driver.CaptureSlots(
                        duration=duration,
                        post_blank=0,
                        original_duration=None,
                        original_post_blank=None,
                    )
                ],
            )
        ],
    )


def _linear_classifier() -> StateClassifierLinear:
    return StateClassifierLinear(
        lines=((1.0, 2.0, -0.25), (1.0, -3.0, -0.5)),
        state_map={(False, False): 0, (True, True): 1},
    )


def _make_config(interval: float) -> MeasurementConfig:
    return MeasurementConfig(
        n_shots=1,
        shot_interval=interval,
        shot_averaging=True,
        time_integration=False,
        state_classification=False,
    )


def _make_classification_config() -> MeasurementConfig:
    return MeasurementConfig(
        n_shots=1,
        shot_interval=0.0,
        shot_averaging=False,
        time_integration=True,
        state_classification=True,
    )


def _make_capture_request_context(
    monkeypatch: pytest.MonkeyPatch,
    *,
    classifiers: dict[str, object] | None = None,
    sideband: str = "U",
) -> tuple[_BackendControllerStub, Any, MeasurementSchedule]:
    backend = _BackendControllerStub()
    adapter = cast(
        Any,
        Quel1MeasurementBackendAdapter(
            backend_controller=cast(Any, backend),
            experiment_system=cast(
                Any,
                _ExperimentSystemStub(sideband_by_target={"RQ00": sideband}),
            ),
            classifiers=cast(Any, classifiers),
        ),
    )

    def _sampled_sequences(
        self: Quel1MeasurementBackendAdapter,
        *,
        schedule: MeasurementSchedule,
    ) -> tuple[dict[str, object], dict[str, object]]:
        _ = (self, schedule)
        return {}, {"RQ00": _cap_sequence(delay=0, duration=32)}

    monkeypatch.setattr(
        adapter,
        "_create_sampled_sequences",
        _sampled_sequences.__get__(adapter, Quel1MeasurementBackendAdapter),
        raising=False,
    )
    with PulseSchedule(["RQ00"]) as pulse_schedule:
        pulse_schedule.add("RQ00", Blank(128.0))
    schedule = MeasurementSchedule(
        pulse_schedule=pulse_schedule,
        capture_schedule=CaptureSchedule(captures=[]),
    )
    return backend, adapter, schedule


def test_build_execution_request_adds_one_block_margin_when_interval_nonpositive(
    monkeypatch,
) -> None:
    """Given non-positive interval, when building request, then one block margin is added."""
    backend = _BackendControllerStub()
    adapter = cast(
        Any,
        Quel1MeasurementBackendAdapter(
            backend_controller=cast(Any, backend),
            experiment_system=cast(Any, _ExperimentSystemStub({})),
        ),
    )

    def _sampled_sequences(
        self: Quel1MeasurementBackendAdapter,
        *,
        schedule: MeasurementSchedule,
    ) -> tuple[dict[str, object], dict[str, object]]:
        _ = schedule
        return {"Q00": _gen_sequence(64)}, {}

    monkeypatch.setattr(
        adapter,
        "_create_sampled_sequences",
        _sampled_sequences.__get__(adapter, Quel1MeasurementBackendAdapter),
        raising=False,
    )

    with PulseSchedule(["Q00"]) as pulse_schedule:
        pulse_schedule.add("Q00", Blank(128.0))

    schedule = MeasurementSchedule(
        pulse_schedule=pulse_schedule,
        capture_schedule=CaptureSchedule(captures=[]),
    )

    request = adapter.build_execution_request(
        schedule=schedule, config=_make_config(interval=0.0)
    )

    payload = request.payload
    assert hasattr(payload, "interval_ns")
    # block duration for strict QuEL-1 profile is 128 ns; one extra block is added.
    assert payload.interval_ns == 256


def test_build_execution_request_preserves_positive_interval_without_extra_margin(
    monkeypatch,
) -> None:
    """Given positive interval, when building request, then interval follows duration-plus-interval alignment."""
    backend = _BackendControllerStub()
    adapter = cast(
        Any,
        Quel1MeasurementBackendAdapter(
            backend_controller=cast(Any, backend),
            experiment_system=cast(Any, _ExperimentSystemStub({})),
        ),
    )

    def _sampled_sequences(
        self: Quel1MeasurementBackendAdapter,
        *,
        schedule: MeasurementSchedule,
    ) -> tuple[dict[str, object], dict[str, object]]:
        _ = schedule
        return {"Q00": _gen_sequence(64)}, {}

    monkeypatch.setattr(
        adapter,
        "_create_sampled_sequences",
        _sampled_sequences.__get__(adapter, Quel1MeasurementBackendAdapter),
        raising=False,
    )

    with PulseSchedule(["Q00"]) as pulse_schedule:
        pulse_schedule.add("Q00", Blank(128.0))

    schedule = MeasurementSchedule(
        pulse_schedule=pulse_schedule,
        capture_schedule=CaptureSchedule(captures=[]),
    )

    request = adapter.build_execution_request(
        schedule=schedule,
        config=_make_config(interval=256.0),
    )

    payload = request.payload
    assert hasattr(payload, "interval_ns")
    # ceil((128 + 256) / 128) * 128 = 384
    assert payload.interval_ns == 384


@pytest.mark.parametrize(
    ("port_skew", "shot_interval", "connected", "expected_interval"),
    [
        (14, 0, False, 12032),
        (15, 0, False, 12160),
        (17, 128, False, 12160),
        (17, 512, False, 12416),
        (17, 0, True, 12160),
    ],
)
def test_build_execution_request_fits_skewed_output_waveforms(
    monkeypatch: pytest.MonkeyPatch,
    port_skew: int,
    shot_interval: int,
    connected: bool,
    expected_interval: int,
) -> None:
    """Fit the active output waveforms after skew and AWG block alignment."""
    backend = _BackendControllerStub()
    backend.qubecalib.sysdb.skew = {"B0": 50}
    backend.qubecalib.sysdb.port_skew = {"B0": {0: 1000, 1: port_skew, 7: 1000}}
    backend.is_connected = connected
    experiment_system = _ExperimentSystemStub({})
    if connected:
        # A port registered directly on the backend need not be in the experiment model.
        box = SimpleNamespace(get_output_ports=lambda: {1, 8})
        monkeypatch.setattr(
            backend,
            "boxpool",
            SimpleNamespace(get_box=lambda name: (box, None)),
            raising=False,
        )
        experiment_system.control_system = SimpleNamespace()
    adapter = Quel1MeasurementBackendAdapter(
        backend_controller=cast(Any, backend),
        experiment_system=cast(Any, experiment_system),
    )
    monkeypatch.setattr(
        adapter,
        "_create_sampled_sequences",
        lambda **kwargs: (
            {"Q00": _gen_sequence(5952), "RQ00": _gen_sequence(5952)},
            {},
        ),
    )
    with PulseSchedule(["Q00"]) as pulse_schedule:
        pulse_schedule.add("Q00", Blank(11904.0))
    schedule = MeasurementSchedule(
        pulse_schedule=pulse_schedule,
        capture_schedule=CaptureSchedule(captures=[]),
    )

    payload = adapter.build_execution_request(
        schedule=schedule, config=_make_config(interval=shot_interval)
    ).payload

    assert isinstance(payload, Quel1ExecutionPayload)
    assert payload.interval_ns == expected_interval
    assert payload.gen_sampled_sequence["RQ00"].padding == 0


def test_build_execution_request_leaves_a_word_after_the_last_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the aligned capture window and leave at least one trailing ADC word."""
    _, adapter, schedule = _make_capture_request_context(monkeypatch)
    capture = _cap_sequence(delay=128 + 32, duration=32 + 64)
    monkeypatch.setattr(
        adapter, "_create_sampled_sequences", lambda **kwargs: ({}, {"RQ00": capture})
    )

    payload = adapter.build_execution_request(
        schedule=schedule, config=_make_config(interval=128)
    ).payload

    assert payload.interval_ns == 384
    params = load_quel1_driver().CaptureParamTools.create(
        sequence=capture,
        capture_delay_words=0,
        repeats=1,
        interval_samples=payload.interval_ns // 2,
    )
    assert params.sum_section_list == [(32, 16)]


def test_build_execution_request_honors_quel1_dsp_demodulation_option(
    monkeypatch,
) -> None:
    """Given explicit QuEL-1 options, when building request, then DSP demodulation flag follows the option."""
    backend = _BackendControllerStub()
    adapter = cast(
        Any,
        Quel1MeasurementBackendAdapter(
            backend_controller=cast(Any, backend),
            experiment_system=cast(Any, _ExperimentSystemStub({})),
        ),
    )

    def _sampled_sequences(
        self: Quel1MeasurementBackendAdapter,
        *,
        schedule: MeasurementSchedule,
    ) -> tuple[dict[str, object], dict[str, object]]:
        _ = (self, schedule)
        return {"Q00": _gen_sequence(64)}, {}

    monkeypatch.setattr(
        adapter,
        "_create_sampled_sequences",
        _sampled_sequences.__get__(adapter, Quel1MeasurementBackendAdapter),
        raising=False,
    )

    with PulseSchedule(["Q00"]) as pulse_schedule:
        pulse_schedule.add("Q00", Blank(128.0))

    schedule = MeasurementSchedule(
        pulse_schedule=pulse_schedule,
        capture_schedule=CaptureSchedule(captures=[]),
    )

    request = adapter.build_execution_request(
        schedule=schedule,
        config=_make_config(interval=0.0),
        quel1_options=Quel1MeasurementOptions(demodulation=False),
    )

    payload = request.payload
    assert hasattr(payload, "dsp_demodulation")
    assert payload.dsp_demodulation is False


def test_build_execution_request_keeps_classification_off_without_options(
    monkeypatch,
) -> None:
    """Given a normal measurement config, backend payload should not enable DSP classification."""
    _, adapter, schedule = _make_capture_request_context(monkeypatch)

    request = adapter.build_execution_request(
        schedule=schedule,
        config=_make_config(interval=0.0),
    )

    payload = request.payload
    assert payload.enable_classification is False
    assert payload.classification_lines is None


@pytest.mark.usefixtures("stub_classification_lines")
def test_build_execution_request_converts_linear_classifier_for_lower_sideband(
    monkeypatch,
) -> None:
    """Linear classifier lines should use backend coordinates and e7 units."""
    _, adapter, schedule = _make_capture_request_context(
        monkeypatch,
        classifiers={"Q00": _linear_classifier()},
        sideband="L",
    )

    request = adapter.build_execution_request(
        schedule=schedule,
        config=_make_classification_config(),
    )

    payload = request.payload
    assert payload.classification_lines["RQ00"].line0 == (
        1.0,
        -2.0,
        -(1 << 16),
    )
    assert payload.classification_lines["RQ00"].line1 == (
        1.0,
        3.0,
        -(1 << 17),
    )


@pytest.mark.usefixtures("stub_classification_lines")
def test_build_execution_request_scales_linear_classifier_without_demodulation(
    monkeypatch,
) -> None:
    """Without DSP demodulation, line constants should use the raw-I/Q scale."""
    _, adapter, schedule = _make_capture_request_context(
        monkeypatch,
        classifiers={"Q00": _linear_classifier()},
    )

    request = adapter.build_execution_request(
        schedule=schedule,
        config=_make_classification_config(),
        quel1_options=Quel1MeasurementOptions(
            demodulation=False,
        ),
    )

    payload = request.payload
    assert payload.classification_lines["RQ00"].line0 == (
        1.0,
        2.0,
        -(1 << 30),
    )
    assert payload.classification_lines["RQ00"].line1 == (
        1.0,
        -3.0,
        -(1 << 31),
    )


@pytest.mark.usefixtures("stub_classification_lines")
def test_build_execution_request_applies_classifier_scale_and_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backend lines should represent normalized classifier lines in input I/Q."""
    classifier = StateClassifierLinear(
        lines=((1.0, 0.0, 0.0), (1.0, 0.0, -1.0)),
        state_map={(False, False): 0, (True, True): 1},
        scale=2.0,
        phase=np.pi / 2,
    )
    _, adapter, schedule = _make_capture_request_context(
        monkeypatch,
        classifiers={"Q00": classifier},
    )

    request = adapter.build_execution_request(
        schedule=schedule,
        config=_make_classification_config(),
    )

    line_set = request.payload.classification_lines["RQ00"]
    assert line_set.line0 == pytest.approx((0.0, 1.0, 0.0), abs=1e-15)
    assert line_set.line1 == pytest.approx((0.0, 1.0, -(1 << 17)), abs=1e-15)


@pytest.mark.usefixtures("stub_classification_lines")
@pytest.mark.parametrize(
    ("classifiers", "error_type", "match"),
    [
        ({}, ValueError, "StateClassifierLinear registered"),
        ({"Q00": object()}, TypeError, "got object"),
    ],
)
def test_build_execution_request_rejects_unsupported_dsp_classifier_before_io(
    monkeypatch,
    classifiers: dict[str, object],
    error_type: type[Exception],
    match: str,
) -> None:
    """DSP execution should reject missing or unsupported classifiers before I/O."""
    backend, adapter, schedule = _make_capture_request_context(
        monkeypatch,
        classifiers=classifiers,
    )

    with pytest.raises(error_type, match=match):
        adapter.build_execution_request(
            schedule=schedule,
            config=_make_classification_config(),
        )

    assert backend.targets == []


@pytest.mark.parametrize(
    ("shot_averaging", "time_integration", "match"),
    [
        (True, True, "requires shot_averaging=False"),
        (False, False, "requires time_integration=True"),
    ],
)
def test_build_execution_request_rejects_invalid_dsp_capture_mode_before_io(
    monkeypatch: pytest.MonkeyPatch,
    shot_averaging: bool,
    time_integration: bool,
    match: str,
) -> None:
    """QuEL-1 should validate its DSP capture mode before backend lookup."""
    backend, adapter, schedule = _make_capture_request_context(
        monkeypatch,
        classifiers={"Q00": _linear_classifier()},
    )
    config = MeasurementConfig(
        n_shots=1,
        shot_interval=0.0,
        shot_averaging=shot_averaging,
        time_integration=time_integration,
        state_classification=True,
    )

    with pytest.raises(ValueError, match=match):
        adapter.build_execution_request(schedule=schedule, config=config)

    assert backend.targets == []
