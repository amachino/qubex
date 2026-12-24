"""Tests for prepending a reset schedule to an experiment schedule."""

import numpy as np
import pytest
from qxpulse.pulse_schedule import parallel_reset_schedules

from qubex.pulse import (
    Arbitrary,
    Blank,
    PhaseShift,
    PulseArray,
    PulseChannel,
    PulseSchedule,
    Waveform,
    prepend_reset,
)


def test_prepend_reset_aligns_all_channels_and_preserves_order(monkeypatch):
    """Every body channel starts after the entire reset block, including its wait."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 0.4)
    body = PulseSchedule(["Q01", "Q00"])
    body.add("Q01", Arbitrary([0.1, 0.2]))
    body.add("Q00", Arbitrary([0.3, 0.4]))
    body.set_frequency("Q01", 4.1)
    reset = PulseSchedule(["reset-tone", "Q00"])
    reset.add("reset-tone", Arbitrary([0.5, 0.6]))
    reset.add("reset-tone", Blank(0.4))
    reset.add("Q00", Arbitrary([0.7, 0.8, 0.0]))
    reset.set_frequency("reset-tone", 3.9)

    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    schedule = prepend_reset(body, reset=reset)

    assert schedule.labels == ["Q01", "Q00", "reset-tone"]
    assert schedule.get_frequencies() == {"Q01": 4.1, "Q00": None, "reset-tone": 3.9}
    assert schedule.is_valid()
    assert schedule.length == 5
    assert schedule.duration == pytest.approx(2.0, abs=1e-12)
    assert schedule.get_sampled_sequence("Q01") == pytest.approx(
        [0, 0, 0, 0.1, 0.2], abs=1e-12
    )
    assert schedule.get_sampled_sequence("Q00") == pytest.approx(
        [0.7, 0.8, 0, 0.3, 0.4], abs=1e-12
    )
    assert schedule.get_sampled_sequence("reset-tone") == pytest.approx(
        [0.5, 0.6, 0, 0, 0], abs=1e-12
    )


def test_prepend_reset_uses_explicit_pulse_period(monkeypatch):
    """Pulse sampling periods determine timing even with a different container default."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    reset = PulseSchedule()
    reset.add("reset-tone", Arbitrary([0.5, 0.6], sampling_period=0.4))
    body = PulseSchedule()
    body.add("Q00", Arbitrary([0.1], sampling_period=0.4))

    schedule = prepend_reset(body, reset=reset)

    assert schedule.duration == pytest.approx(1.2, abs=1e-12)
    assert schedule.length == 3
    assert schedule.get_sampled_sequence("Q00") == pytest.approx([0, 0, 0.1], abs=1e-12)


def test_prepend_reset_merges_metadata_and_retains_independent_inputs():
    """Metadata survives composition and changes to its output leave both inputs intact."""
    body = PulseSchedule([PulseChannel("Q00", target="qubit", frame="drive")])
    body_phase = PhaseShift(0.1)
    body.add("Q00", body_phase)
    body.add("Q00", Arbitrary([0.1]))
    reset = PulseSchedule([PulseChannel("Q00", frequency=4.0, target="qubit")])
    reset.add("Q00", PhaseShift(np.pi))
    reset.add("Q00", Arbitrary([0.2]))
    reset.add("Q00", PhaseShift(np.pi))

    schedule = prepend_reset(body, reset=reset)
    schedule.set_frequency("Q00", 4.1)
    body_phase.theta = 0.2
    schedule.add("Q00", Arbitrary([0.3]))

    assert schedule.get_target("Q00") == "qubit"
    assert schedule.get_frame("Q00") == "drive"
    assert schedule.get_sampled_sequence("Q00")[:2] == pytest.approx(
        [-0.2, 0.1 * np.exp(0.1j)], abs=1e-12
    )
    assert body.get_sampled_sequence("Q00") == pytest.approx(
        [0.1 * np.exp(0.2j)], abs=1e-12
    )
    assert reset.get_sampled_sequence("Q00") == pytest.approx([-0.2], abs=1e-12)
    assert reset.get_frequency("Q00") == 4.0
    assert prepend_reset(body, reset=reset).get_frequency("Q00") == 4.0


def test_prepend_reset_preserves_the_reset_carrier_despite_roundoff():
    """Equivalent carriers are combined at the registered reset frequency."""
    body = PulseSchedule([PulseChannel("Q00", frequency=np.nextafter(4.1, np.inf))])
    body.add("Q00", Arbitrary([0.1]))
    reset = PulseSchedule([PulseChannel("Q00", frequency=4.1)])
    reset.add("Q00", Arbitrary([0.2]))

    schedule = prepend_reset(body, reset=reset)

    assert schedule.get_frequency("Q00") == 4.1
    assert schedule.get_sampled_sequence("Q00") == pytest.approx([0.2, 0.1])


@pytest.mark.parametrize(
    ("attribute", "body_value", "reset_value"),
    [("frequency", 4.0, 4.1), ("target", "Q00", "Q01"), ("frame", "ge", "ef")],
)
def test_prepend_reset_rejects_conflicting_metadata(attribute, body_value, reset_value):
    """Conflicting metadata names the channel and field in the exception."""
    body = PulseSchedule([PulseChannel("shared", **{attribute: body_value})])
    reset = PulseSchedule([PulseChannel("shared", **{attribute: reset_value})])

    with pytest.raises(ValueError, match=rf"shared.*{attribute}"):
        prepend_reset(body, reset=reset)


def test_prepend_reset_rejects_frame_shift_on_a_shared_channel():
    """A reset with a residual frame shift cannot change the body phase."""
    body = PulseSchedule()
    body.add("Q00", Arbitrary([0.1]))
    reset = PulseSchedule()
    reset.add("Q00", Arbitrary([0.2]))
    reset.add("Q00", PhaseShift(np.pi / 2))

    with pytest.raises(ValueError, match=r"Q00.*frame shift"):
        prepend_reset(body, reset=reset)


def test_prepend_reset_checks_the_frame_of_a_repeated_body():
    """Repeating a body retains the frame checked when applying a reset."""
    body = PulseSchedule([PulseChannel("Q00", frame="ge")])
    body.add("Q00", Arbitrary([0.1]))
    reset = PulseSchedule([PulseChannel("Q00", frame="ef")])
    reset.add("Q00", Arbitrary([0.2]))

    with pytest.raises(ValueError, match=r"Q00.*conflicting frame"):
        prepend_reset(body.repeated(2), reset=reset)


@pytest.mark.parametrize("body_periods", [(0.8,), (0.4, 0.8)])
def test_prepend_reset_rejects_mixed_sampling_periods(body_periods):
    """Different sampling periods fail even if the waveform lengths look compatible."""
    reset = PulseSchedule()
    reset.add("Q00", Arbitrary([0.2], sampling_period=0.4))
    body = PulseSchedule()
    for period in body_periods:
        body.add("Q00", Arbitrary([0.1], sampling_period=period))

    with pytest.raises(ValueError, match="sampling period"):
        prepend_reset(body, reset=reset)


def test_prepend_reset_rejects_an_unaligned_block():
    """An unfinished block must be aligned before applying reset."""
    body = PulseSchedule(["Q00", "Q01"])
    body.add("Q00", Arbitrary([0.1]))
    reset = PulseSchedule()
    reset.add("Q00", Arbitrary([0.2]))

    with pytest.raises(ValueError, match=r"body.*aligned"):
        prepend_reset(body, reset=reset)


@pytest.mark.parametrize("nested", [False, True], ids=["prepopulated", "nested"])
def test_prepend_reset_uses_waveform_length_for_the_block_boundary(monkeypatch, nested):
    """A block boundary follows its samples even when the schedule offset differs."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 1.0)
    pulse = Arbitrary([0.1], sampling_period=0.4)
    if nested:
        source = PulseSchedule()
        source.add("Q00", pulse)
        reset = PulseSchedule()
        reset.call(source)
    else:
        reset = PulseSchedule([PulseChannel("Q00", sequence=PulseArray([pulse]))])
    body = PulseSchedule()
    body.add("Q01", Arbitrary([0.2], sampling_period=0.4))

    schedule = prepend_reset(body, reset=reset)

    assert schedule.duration == pytest.approx(0.8, abs=1e-12)
    assert schedule.get_sampled_sequence("Q01") == pytest.approx([0, 0.2], abs=1e-12)
    assert schedule.get_sampled_sequence("Q00") == pytest.approx([0.1, 0], abs=1e-12)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("call_block", [False, True])
def test_composed_reset_keeps_its_grid_when_extending_the_schedule(
    monkeypatch, parallel, call_block
):
    """Barriers and new channels follow the composition grid under a different default."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    reset = PulseSchedule()
    reset.add("Q00", Arbitrary([0.1], sampling_period=0.4))
    body = PulseSchedule()
    body.add("Q01", Arbitrary([0.2], sampling_period=0.4))
    schedule = (
        parallel_reset_schedules([reset, body])
        if parallel
        else prepend_reset(body, reset=reset)
    )
    original_length = schedule.length

    schedule.add("Q00", Arbitrary([0.3], sampling_period=0.4))
    schedule.barrier()
    waveform = Arbitrary([0.4], sampling_period=0.4)
    if call_block:
        additional = PulseSchedule()
        additional.add("Q02", waveform)
        schedule.call(additional)
    else:
        schedule.add("Q02", waveform)
    schedule.barrier()

    assert schedule.length == original_length + 2
    assert schedule.get_sampled_sequence("Q02") == pytest.approx(
        [0] * (original_length + 1) + [0.4]
    )
    assert schedule.get_sampled_sequence("Q01")[-2:] == pytest.approx([0, 0])


@pytest.mark.parametrize("call_block", [False, True])
def test_empty_waveform_after_reset_inherits_the_composed_grid(monkeypatch, call_block):
    """An empty waveform cannot change the sample grid for a new channel's delay."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    reset = PulseSchedule()
    reset.add("Q00", Arbitrary([0.1], sampling_period=0.4))
    schedule = prepend_reset(PulseSchedule(), reset=reset)

    if call_block:
        schedule.call(PulseSchedule(["Q01"]))
    else:
        schedule.add("Q01", Blank(0))
    schedule.add("Q01", Arbitrary([0.2], sampling_period=0.4))
    schedule.barrier()

    assert schedule.length == 2
    assert schedule.get_sampled_sequence("Q01") == pytest.approx([0, 0.2], abs=1e-12)


def test_prepend_reset_supports_zero_duration_blocks():
    """A label-only body waits for reset and a label-free reset acts as an empty block."""
    body = PulseSchedule(["Q00"])
    reset = PulseSchedule()
    reset.add("reset-tone", Arbitrary([0.2]))

    schedule = prepend_reset(body, reset=reset)
    empty_reset = prepend_reset(schedule, reset=PulseSchedule())

    assert schedule.get_sampled_sequence("Q00") == pytest.approx([0.0], abs=1e-12)
    assert empty_reset is not schedule
    assert empty_reset.get_sampled_sequence("reset-tone") == pytest.approx(
        [0.2], abs=1e-12
    )


def test_parallel_resets_align_ends_and_keep_channel_metadata(monkeypatch):
    """Parallel reset timing follows the samples and preserves channel metadata."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    short = PulseSchedule(
        [PulseChannel("short", frequency=4.2, target="Q01", frame="ef")]
    )
    short.add("short", Arbitrary([0.1], sampling_period=0.4))
    long = PulseSchedule()
    long.add("long", Arbitrary([0.2, 0.3], sampling_period=0.4))
    long.add("long", Blank(0.4, sampling_period=0.4))

    combined = parallel_reset_schedules([short, long])
    short.set_frequency("short", 4.3)

    assert combined.duration == pytest.approx(1.2, abs=1e-12)
    assert combined.get_sampled_sequence("short") == pytest.approx(
        [0, 0, 0.1], abs=1e-12
    )
    assert combined.get_sampled_sequence("long") == pytest.approx(
        [0.2, 0.3, 0], abs=1e-12
    )
    assert combined.get_frequency("short") == pytest.approx(4.2, abs=1e-12)
    assert combined.get_target("short") == "Q01"
    assert combined.get_frame("short") == "ef"


@pytest.mark.parametrize(
    ("label", "period", "message"),
    [("Q00", 0.4, "Q00"), ("Q01", 0.8, "sampling period")],
)
def test_parallel_resets_reject_incompatible_schedules(label, period, message):
    """Parallel reset blocks need distinct labels and a common sampling period."""
    first = PulseSchedule()
    first.add("Q00", Arbitrary([0.1], sampling_period=0.4))
    second = PulseSchedule()
    second.add(label, Arbitrary([0.2], sampling_period=period))

    with pytest.raises(ValueError, match=message):
        parallel_reset_schedules([first, second])
