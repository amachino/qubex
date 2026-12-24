"""Regression tests for scoped frequency scans and electrical-delay calibration."""

from __future__ import annotations

from contextlib import contextmanager
from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, PropertyMock

import numpy as np
import plotly.graph_objects as go
import pytest

from qubex.experiment.models.result import Result
from qubex.experiment.services.characterization_service import CharacterizationService
from qubex.experiment.services.measurement_service import MeasurementService
from qubex.system.system_manager import SystemManager


class _FakeFigure:
    """Plotly-like figure stub for resonator scan tests."""

    def set_subplots(self, **_kwargs) -> None:
        """Accept subplot configuration."""
        return

    def add_scatter(self, **_kwargs) -> None:
        """Accept scatter traces."""
        return

    def add_vline(self, **_kwargs) -> None:
        """Accept vertical markers."""
        return

    def add_annotation(self, **_kwargs) -> None:
        """Accept annotations."""
        return

    def update_xaxes(self, **_kwargs) -> None:
        """Accept x-axis updates."""
        return

    def update_yaxes(self, **_kwargs) -> None:
        """Accept y-axis updates."""
        return

    def update_layout(self, **_kwargs) -> None:
        """Accept layout updates."""
        return

    def show(self) -> None:
        """Accept show requests."""
        return


class _FakeSystemManager:
    """System-manager stub for electrical-delay tests."""

    def __init__(self) -> None:
        self.sweep_configuration_calls = 0

    def plan_frequency_sweep(
        self, target, frequencies, *, subrange_width=None, overlap=False
    ):
        """Provide windows to the characterization workflow."""
        from qubex.backend.frequency_sweep import plan_frequency_sweep

        return plan_frequency_sweep(
            frequencies,
            subrange_width=subrange_width,
            overlap=overlap,
            configure=lambda points: (
                {},
                True,
            ),
        )

    @contextmanager
    def modified_sweep_configuration(self, configuration):
        """Count one preparation per window."""
        self.sweep_configuration_calls += 1
        yield


class _FakeContext:
    """Experiment-context stub for electrical-delay tests."""

    def __init__(self) -> None:
        self.qubit_labels = ["Q00"]
        self.params = SimpleNamespace(readout_amplitude={"Q00": 0.1})
        self.targets = {
            "R00": SimpleNamespace(sideband="U", fine_frequency=1.0),
        }
        self.current_frequency = 1.0
        self.measurement = SimpleNamespace()
        self.reset_calls: list[list[str] | None] = []
        self.system_manager = _FakeSystemManager()
        read_box = SimpleNamespace(
            id="BOX0",
            traits=SimpleNamespace(
                readout_cnco_center=1_500_000_000,
                readout_ssb="U",
            ),
        )
        self.experiment_system = SimpleNamespace(
            get_mux_by_qubit=lambda _qubit: SimpleNamespace(label="MUX0"),
            get_readout_box_for_qubit=lambda _qubit: read_box,
        )

    @staticmethod
    def resolve_read_label(_target: str) -> str:
        """Resolve readout label used by characterization service."""
        return "R00"

    @staticmethod
    def resolve_qubit_label(_target: str) -> str:
        """Resolve qubit label used by characterization service."""
        return "Q00"

    def reset_awg_and_capunits(self, box_ids=None, qubits=None) -> None:
        """Record reset calls."""
        _ = qubits
        self.reset_calls.append(box_ids)

    @contextmanager
    def modified_frequencies(self, frequencies: dict[str, float]):
        """Apply a temporary frequency for measurement stubs."""
        from qubex.system.quel1.quel1_system_synchronizer import Quel1SystemSynchronizer

        target = SimpleNamespace(label="R00", frequency=self.current_frequency)
        control = SimpleNamespace(label="Q00", frequency=self.current_frequency)

        def update_targets(values):
            for item in (target, control):
                if item.label in values:
                    item.frequency = values[item.label]

        def update_backend(values):
            self.current_frequency = next(iter(values.values()))

        controller = SimpleNamespace(modify_target_frequencies=update_backend)
        synchronizer = Quel1SystemSynchronizer(backend_controller=cast(Any, controller))
        manager = SimpleNamespace(
            experiment_system=SimpleNamespace(
                targets=[control, target], modify_target_frequencies=update_targets
            ),
            _resolve_system_synchronizer=lambda: synchronizer,
        )
        with SystemManager.modified_frequencies(cast(Any, manager), frequencies):
            yield


def _make_service(ctx: _FakeContext) -> CharacterizationService:
    """Create real characterization and measurement services for the fake context."""
    context = cast(Any, ctx)
    pulse = cast(
        Any,
        SimpleNamespace(
            readout_duration=2000, readout_pre_margin=0, readout_post_margin=0
        ),
    )
    measurement = MeasurementService(experiment_context=context, pulse_service=pulse)
    return CharacterizationService(
        experiment_context=context,
        measurement_service=measurement,
        calibration_service=cast(Any, None),
        pulse_service=pulse,
    )


@pytest.mark.parametrize(
    ("method", "options", "message"),
    [
        ("measure_electrical_delay", {"confirm": False}, "does not support shot reset"),
        (
            "scan_resonator_frequencies",
            {"electrical_delay": 0},
            "does not support shot reset",
        ),
        (
            "resonator_spectroscopy",
            {"electrical_delay": 0, "frequency_range": [1.0, 1.01]},
            "does not support shot reset",
        ),
        (
            "measure_reflection_coefficient",
            {"center_frequency": 1.0},
            "electrical_delay=",
        ),
    ],
)
def test_readout_diagnostics_reject_required_reset_before_planning(
    method, options, message
):
    """Required reset rejects unsupported readout acquisitions before planning."""
    ctx = _FakeContext()
    ctx.system_manager.plan_frequency_sweep = Mock(
        side_effect=AssertionError("Unexpected sweep plan")
    )
    service = _make_service(ctx)

    with (
        service.measurement_service.use_reset("required"),
        pytest.raises(ValueError, match=message),
    ):
        getattr(service, method)("Q00", plot=False, **options)

    ctx.system_manager.plan_frequency_sweep.assert_not_called()


def test_reflection_with_supplied_delay_allows_required_reset(monkeypatch):
    """An explicit electrical delay lets the reflection sweep use shot reset."""
    service = _make_service(_FakeContext())
    monkeypatch.setattr(
        service.pulse, "get_pulse_for_state", lambda **_: object(), raising=False
    )
    acquire = Mock(
        return_value=SimpleNamespace(data={"Q00": SimpleNamespace(kerneled=1j)})
    )
    monkeypatch.setattr(service.measurement_service, "measure", acquire)
    monkeypatch.setattr(
        "qubex.experiment.services.characterization_service.fitting.fit_reflection_coefficient",
        lambda **_: Result(data={}, figure=go.Figure()),
    )

    with service.measurement_service.use_reset("required"):
        result = service.measure_reflection_coefficient(
            "Q00",
            center_frequency=1.0,
            df=0.01,
            electrical_delay=0.0,
            plot=False,
            save_image=False,
        )

    assert acquire.call_count == len(result["frequency_range"])
    assert acquire.call_count > 1


@pytest.mark.parametrize(
    ("fine_error", "f_start", "expected_start"),
    [
        (None, None, 1.0),
        (ValueError("CNCO frequency is not set."), None, 2.0),
        (ValueError("CNCO frequency is not set."), 1.5, 1.5),
        (TypeError("Invalid channel."), None, None),
        (RuntimeError("Unexpected frequency failure."), None, None),
    ],
)
def test_measure_electrical_delay_resolves_start_frequency(
    fine_error: Exception | None,
    f_start: float | None,
    expected_start: float | None,
) -> None:
    """Default starts prefer the fine frequency and fall back only on ValueError."""
    ctx = _FakeContext()
    readout = Mock(frequency=2.0)
    fine_frequency = PropertyMock(return_value=1.0, side_effect=fine_error)
    type(readout).fine_frequency = fine_frequency
    ctx.targets["R00"] = readout
    carriers = []

    def measure(*_args, **_kwargs):
        carriers.append(ctx.current_frequency)
        signal = np.exp(-1j * 2 * np.pi * ctx.current_frequency)
        return SimpleNamespace(data={"Q00": SimpleNamespace(kerneled=signal)})

    ctx.measurement = SimpleNamespace(measure=measure)
    service = _make_service(ctx)
    kwargs: dict[str, Any] = dict(
        f_start=f_start, df=0.0001, n_samples=4, plot=False, confirm=False
    )
    if expected_start is None:
        assert fine_error is not None
        with pytest.raises(type(fine_error), match=str(fine_error)):
            service.measure_electrical_delay("Q00", **kwargs)
        assert carriers == []
    else:
        delay = service.measure_electrical_delay("Q00", **kwargs)
        assert delay == pytest.approx(1.0, rel=0, abs=1e-9)
        np.testing.assert_allclose(
            carriers, expected_start + np.arange(4) * 0.0001, rtol=0, atol=1e-12
        )
        assert ctx.current_frequency == 1.0
    if f_start is not None:
        fine_frequency.assert_not_called()


def test_electrical_delay_prepares_one_configuration_and_restores_frequency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Electrical delay prepares one configuration without resetting units between points."""
    ctx = _FakeContext()
    service = _make_service(ctx)

    def measure(
        waveforms,
        *,
        shot_averaging,
        n_shots,
        shot_interval,
        readout_duration,
        readout_pre_margin,
        readout_post_margin,
        readout_amplitudes,
        plot,
    ):
        assert list(waveforms) == ["Q00"]
        assert shot_averaging is True
        assert (n_shots, shot_interval) == (1, 0)
        assert (readout_duration, readout_pre_margin, readout_post_margin) == (
            2000,
            0,
            0,
        )
        assert readout_amplitudes == {"Q00": 0.1}
        assert plot is False
        signal = np.exp(-1j * 2 * np.pi * ctx.current_frequency)
        return SimpleNamespace(data={"Q00": SimpleNamespace(kerneled=signal)})

    ctx.measurement = SimpleNamespace(measure=measure)
    tau = service.measure_electrical_delay(
        target="Q00",
        f_start=1.5,
        df=0.0001,
        n_samples=4,
        readout_amplitude=0.1,
        shots=1,
        interval=0,
        plot=False,
        confirm=False,
    )

    assert isinstance(tau, float)
    assert ctx.system_manager.sweep_configuration_calls == 1
    assert ctx.reset_calls == []
    assert ctx.current_frequency == 1.0


def test_resonator_scan_prepares_each_segment_without_extra_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resonator scans prepare each segment once and preserve progress and target state."""
    ctx = _FakeContext()
    service = _make_service(ctx)

    def _fake_measure(*_args, **_kwargs):
        assert "frequencies" not in _kwargs
        signal = np.exp(-1j * 2 * np.pi * ctx.current_frequency)
        return SimpleNamespace(data={"Q00": SimpleNamespace(kerneled=signal)})

    ctx.measurement = SimpleNamespace(measure=_fake_measure)
    monkeypatch.setattr(
        "qubex.experiment.services.characterization_service.viz.make_figure",
        lambda **_kwargs: _FakeFigure(),
    )
    monkeypatch.setattr(
        "scipy.signal.find_peaks",
        lambda values, **_kwargs: (np.array([], dtype=int), {}),
    )

    progress = []

    def record_progress(values, *, desc, leave=True):
        progress.append((desc, len(values), leave))
        return values

    monkeypatch.setattr(
        "qubex.experiment.services.characterization_service.tqdm",
        record_progress,
    )

    result = service.scan_resonator_frequencies(
        target="Q00",
        frequency_range=np.array([9.75, 9.875, 10.0, 10.125]),
        electrical_delay=0.0,
        readout_amplitude=0.1,
        plot=False,
        save_image=False,
        subrange_width=0.25,
        shots=1,
        interval=0,
    )

    assert "peaks" in result.data
    assert ctx.system_manager.sweep_configuration_calls == 2
    assert ctx.reset_calls == []
    assert ctx.current_frequency == 1.0

    assert progress == [
        ("resonator freq. scan subranges for Q00", 2, True),
        ("resonator frequency within subrange", 3, False),
        ("resonator frequency within subrange", 1, False),
    ]


def test_scan_resonator_frequencies_forwards_interval_to_electrical_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Given scan interval, internal electrical-delay measurement receives it."""
    ctx = _FakeContext()
    service = _make_service(ctx)

    electrical_delay_calls: list[dict[str, Any]] = []

    def _fake_measure_electrical_delay(
        self: CharacterizationService,
        target: str,
        **kwargs: Any,
    ) -> float:
        _ = self
        electrical_delay_calls.append({"target": target, **kwargs})
        return 0.0

    def _fake_measure(*_args, **_kwargs):
        assert "frequencies" not in _kwargs
        signal = np.exp(-1j * 2 * np.pi * ctx.current_frequency)
        return SimpleNamespace(data={"Q00": SimpleNamespace(kerneled=signal)})

    service.measure_electrical_delay = MethodType(
        _fake_measure_electrical_delay,
        service,
    )
    ctx.measurement = SimpleNamespace(measure=_fake_measure)
    monkeypatch.setattr(
        "qubex.experiment.services.characterization_service.viz.make_figure",
        lambda **_kwargs: _FakeFigure(),
    )
    monkeypatch.setattr(
        "scipy.signal.find_peaks",
        lambda values, **_kwargs: (np.array([], dtype=int), {}),
    )

    result = service.scan_resonator_frequencies(
        target="Q00",
        frequency_range=np.array([9.8, 9.9]),
        readout_amplitude=0.1,
        plot=False,
        save_image=False,
        subrange_width=0.2,
        shots=7,
        interval=123.0,
    )

    assert "peaks" in result.data
    assert electrical_delay_calls == [
        {
            "target": "Q00",
            "f_start": 9.8,
            "shots": 7,
            "interval": 123.0,
            "plot": False,
            "confirm": False,
        }
    ]


def test_resonator_scan_corrects_phase_jump_at_configuration_boundary(monkeypatch):
    """A reference acquired in the new configuration removes its phase jump."""
    ctx = _FakeContext()
    calls = []
    ramp_times = []

    def measure(
        waveforms,
        *,
        shot_averaging,
        n_shots,
        shot_interval,
        readout_duration,
        readout_pre_margin,
        readout_post_margin,
        readout_amplitudes,
        readout_ramp_time,
        readout_drag_coeff,
        readout_ramp_type,
    ):
        assert list(waveforms) == ["Q00"]
        assert shot_averaging is True
        assert (n_shots, shot_interval) == (7, 128)
        frequency = ctx.current_frequency
        window = ctx.system_manager.sweep_configuration_calls
        calls.append((window, frequency, readout_amplitudes["Q00"]))
        ramp_times.append(readout_ramp_time)
        return SimpleNamespace(
            data={
                "Q00": SimpleNamespace(kerneled=np.exp(1j * (frequency + 0.7 * window)))
            }
        )

    ctx.measurement = SimpleNamespace(measure=measure)
    service = _make_service(ctx)
    monkeypatch.setattr(
        "qubex.experiment.services.characterization_service.viz.make_figure",
        lambda **kwargs: _FakeFigure(),
    )
    monkeypatch.setattr(
        "scipy.signal.find_peaks",
        lambda values, **kwargs: (np.array([], dtype=int), {}),
    )
    result = service.scan_resonator_frequencies(
        "Q00",
        frequency_range=[5.0, 5.125, 5.375, 5.5],
        readout_amplitude=0.2,
        readout_ramptime=64,
        electrical_delay=0,
        subrange_width=0.25,
        shots=7,
        interval=128,
        plot=False,
        save_image=False,
    )
    np.testing.assert_allclose(
        result.data["phases_diff"], [0.125, 0.25, 0.125], atol=1e-12, rtol=1e-12
    )
    assert calls == [
        (1, 5.0, 0.2),
        (1, 5.125, 0.2),
        (2, 5.125, 0.2),
        (2, 5.375, 0.2),
        (3, 5.375, 0.2),
        (3, 5.5, 0.2),
    ]
    assert ramp_times == [64, 64, None, 64, None, 64]


@pytest.mark.parametrize("fail_acquisition", [False, True])
def test_electrical_delay_updates_quel1_converter_carrier(
    monkeypatch, fail_acquisition
):
    """Electrical-delay acquisitions update the driver carrier and restore it on exit."""
    from unittest.mock import Mock

    from quel_ic_config import QUEL1_BOXTYPE_ALIAS
    from qxdriver_quel1.pulse import GenSampledSequence, GenSampledSubSequence
    from qxdriver_quel1.runtime.converter import Converter
    from qxdriver_quel1.sysconf import BoxSetting, PortSetting

    ctx = _FakeContext()
    ctx.current_frequency = 5.0
    multiplex = Mock(wraps=Converter.multiplex)
    monkeypatch.setattr(Converter, "multiplex", multiplex)
    carriers = []

    def measure(*args, **kwargs):
        assert "frequencies" not in kwargs
        frequency = 5.01 + len(carriers) * 0.0001
        sequence = GenSampledSequence(
            target_name="R00",
            prev_blank=0,
            post_blank=0,
            repeats=1,
            padding=2,
            modulation_frequency=frequency - 5.0,
            sub_sequences=[
                GenSampledSubSequence(
                    real=np.ones(3) * 0.1, imag=np.zeros(3), repeats=1, post_blank=0
                )
            ],
        )
        Converter.convert_to_gen_device_specific_sequence(
            gen_sampled_sequence={"R00": sequence},
            cap_sampled_sequence={},
            resource_map={
                "R00": {
                    "box": BoxSetting(
                        box_name="B0",
                        ipaddr_wss="127.0.0.1",
                        boxtype=next(iter(QUEL1_BOXTYPE_ALIAS.values())),
                    ),
                    "port": PortSetting(
                        port_name="P0", box_name="B0", port=0, ndelay_or_nwait=(0,)
                    ),
                    "channel_number": 0,
                    "target": {"frequency": ctx.current_frequency},
                }
            },
            port_config=cast(
                Any,
                {
                    "R00": SimpleNamespace(
                        lo_freq=None,
                        cnco_freq=5e9,
                        fnco_freq=0.0,
                        sideband="U",
                        dump_config={"direction": "out"},
                        box_name="B0",
                        port=0,
                        channel=0,
                    )
                },
            ),
            repeats=1,
            interval=64.0,
        )
        modulation = multiplex.call_args.kwargs["modfreqs"]["R00"]
        carriers.append(modulation + 5.0)
        assert carriers[-1] == pytest.approx(frequency, abs=1e-12)
        if fail_acquisition:
            raise RuntimeError("acquisition failed")
        return SimpleNamespace(
            data={
                "Q00": SimpleNamespace(
                    kerneled=np.exp(-1j * 2 * np.pi * modulation * 220.1)
                )
            }
        )

    ctx.measurement = SimpleNamespace(measure=measure)
    service = _make_service(ctx)
    kwargs: dict[str, Any] = dict(
        f_start=5.01, df=0.0001, n_samples=4, plot=False, confirm=False
    )
    if fail_acquisition:
        with pytest.raises(RuntimeError, match="acquisition failed"):
            service.measure_electrical_delay("Q00", **kwargs)
    else:
        tau = service.measure_electrical_delay("Q00", **kwargs)
        assert tau == pytest.approx(220.1, abs=1e-7)
        assert len(carriers) >= 4
    assert ctx.current_frequency == 5.0
