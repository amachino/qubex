"""Single-shot batch acquisition contracts."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from qubex.contrib.experiment._single_shot_batch import measure_single_shot_batch
from qubex.measurement import MeasurementSchedule
from qubex.measurement.models.capture_schedule import Capture, CaptureSchedule
from qubex.pulse import Blank, PulseSchedule


@pytest.mark.parametrize("in_event_loop", [False, True])
def test_batch_preserves_shots_and_copies_input(in_event_loop):
    """A synchronous batch should preserve shot order inside and outside notebooks."""
    calls = []
    iq = np.array([1 + 2j, 3 + 4j])

    async def sweep(schedule, **options):
        calls.append(options)
        point = schedule(0)
        point.add("Q0", Blank(10))
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    data={
                        "Q0": [SimpleNamespace(data=iq)],
                    }
                )
            ]
        )

    exp = SimpleNamespace(
        pulse=SimpleNamespace(
            readout_duration=10, readout_pre_margin=2, readout_post_margin=2
        ),
        measurement_service=SimpleNamespace(run_sweep_measurement=sweep),
    )
    schedule = PulseSchedule(["Q0"])
    schedule.add("Q0", Blank(4))

    def run():
        return measure_single_shot_batch(
            cast(Any, exp), [schedule], n_shots=2, shot_interval=100
        )

    async def notebook():
        return run()

    result = asyncio.run(notebook()) if in_event_loop else run()
    np.testing.assert_array_equal(result[0]["Q0"], iq)
    assert schedule.duration == 4
    assert len(calls) == 1
    assert calls[0]["shot_averaging"] is False
    assert calls[0]["time_integration"] is True
    assert calls[0]["state_classification"] is False
    assert calls[0]["enable_tqdm"] is False
    assert calls[0]["plot"] is False


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "number of points"),
        ([SimpleNamespace(data={"Q0": []})], "one capture"),
        (
            [
                SimpleNamespace(
                    data={
                        "Q0": [
                            SimpleNamespace(data=np.ones(2)),
                            SimpleNamespace(data=np.ones(2)),
                        ]
                    }
                )
            ],
            "one capture",
        ),
        (
            [SimpleNamespace(data={"Q0": [SimpleNamespace(data=np.array([1]))]})],
            "finite IQ shots",
        ),
        (
            [
                SimpleNamespace(
                    data={"Q0": [SimpleNamespace(data=np.array([1, np.nan]))]}
                )
            ],
            "finite IQ shots",
        ),
        (
            [SimpleNamespace(data={"Q0": [SimpleNamespace(data=np.ones((2, 2)))]})],
            "finite IQ shots",
        ),
    ],
)
def test_batch_rejects_incomplete_or_invalid_shots(payload, message):
    """Invalid acquisition payloads should fail before statistical analysis."""

    async def sweep(*args, **kwargs):
        return SimpleNamespace(results=payload)

    exp = SimpleNamespace(
        pulse=SimpleNamespace(
            readout_duration=0, readout_pre_margin=0, readout_post_margin=0
        ),
        measurement_service=SimpleNamespace(run_sweep_measurement=sweep),
    )
    with pytest.raises(ValueError, match=message):
        measure_single_shot_batch(
            cast(Any, exp),
            [PulseSchedule(["Q0"])],
            n_shots=2,
            shot_interval=100,
        )


def test_batch_can_select_the_last_capture() -> None:
    """An opted-in caller should receive only the requested capture."""
    candidate_iq = np.array([10 + 20j, 30 + 40j])
    diagnostic_iq = np.array([1 + 2j, 3 + 4j])

    async def sweep(*args, **kwargs):
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    data={
                        "Q0": [
                            SimpleNamespace(data=candidate_iq),
                            SimpleNamespace(data=diagnostic_iq),
                        ]
                    }
                )
            ]
        )

    exp = SimpleNamespace(
        pulse=SimpleNamespace(
            readout_duration=0, readout_pre_margin=0, readout_post_margin=0
        ),
        measurement_service=SimpleNamespace(run_sweep_measurement=sweep),
    )

    result = measure_single_shot_batch(
        cast(Any, exp),
        [PulseSchedule(["Q0"])],
        n_shots=2,
        shot_interval=100,
        capture_index=-1,
    )

    np.testing.assert_array_equal(result[0]["Q0"], diagnostic_iq)


def test_batch_keeps_the_final_window_for_each_capture_channel() -> None:
    """A shared capture remains selected only on channels where it is last."""
    body = PulseSchedule(["Q00"])
    measurement = MeasurementSchedule(
        pulse_schedule=body,
        capture_schedule=CaptureSchedule(
            captures=[
                Capture(channels=["RQ00", "RQ01"], start_time=2, duration=2),
                Capture(channels=["RQ00"], start_time=6, duration=2),
            ]
        ),
    )

    def build(schedule, *, final_measurement, reset):
        assert schedule is not body
        assert final_measurement is True
        assert reset is None
        return measurement

    async def sweep(schedule, *, reset, **options):
        assert reset == "off"
        selected = schedule(0)
        assert selected.pulse_schedule is body
        assert {
            label: [window.start_time for window in windows]
            for label, windows in selected.capture_schedule.channels.items()
        } == {"RQ00": [6], "RQ01": [2]}
        return SimpleNamespace(
            results=[SimpleNamespace(data={"Q00": [SimpleNamespace(data=np.ones(2))]})]
        )

    exp = SimpleNamespace(
        backend_controller=object(),
        measurement_service=SimpleNamespace(
            build_measurement_schedule=build, run_sweep_measurement=sweep
        ),
    )
    [result] = measure_single_shot_batch(
        cast(Any, exp), [body], n_shots=2, shot_interval=0, final_capture_only=True
    )

    np.testing.assert_array_equal(result["Q00"], np.ones(2))
    assert len(measurement.capture_schedule.channels["RQ00"]) == 2


def test_batch_rejects_an_out_of_range_capture_index() -> None:
    """A requested capture must exist at every returned point and target."""

    async def sweep(*args, **kwargs):
        return SimpleNamespace(
            results=[SimpleNamespace(data={"Q0": [SimpleNamespace(data=np.ones(2))]})]
        )

    exp = SimpleNamespace(
        pulse=SimpleNamespace(
            readout_duration=0, readout_pre_margin=0, readout_post_margin=0
        ),
        measurement_service=SimpleNamespace(run_sweep_measurement=sweep),
    )

    with pytest.raises(ValueError, match=r"capture_index 1.*1 capture"):
        measure_single_shot_batch(
            cast(Any, exp),
            [PulseSchedule(["Q0"])],
            n_shots=2,
            shot_interval=100,
            capture_index=1,
        )
