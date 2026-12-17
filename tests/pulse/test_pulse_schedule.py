"""Tests for PulseSchedule behavior."""

# ruff: noqa: SLF001
from typing import Any, cast

import numpy as np
import pytest

import qubex as qx
from qubex.pulse import Arbitrary, Blank, PulseChannel, PulseSchedule

dt = qx.pulse.get_sampling_period()


def test_empty_init():
    """PulseSchedule should be initialized without any parameters."""
    ps = PulseSchedule()
    assert ps.labels == []
    assert ps.values == {}
    assert ps.length == 0
    assert ps.duration == 0.0


def test_init():
    """PulseSchedule should be initialized with valid parameters."""
    ps = PulseSchedule(["Q00", "Q01"])
    assert ps.labels == ["Q00", "Q01"]
    assert ps.values["Q00"] == pytest.approx([])
    assert ps.values["Q01"] == pytest.approx([])
    assert ps.length == 0
    assert ps.duration == 0.0


def test_barrier_accounts_for_preloaded_channels():
    """A channel supplied with samples contributes its full duration to barriers."""
    sequence = qx.PulseArray([Arbitrary([0.1, 0.2])])
    schedule = PulseSchedule([PulseChannel("Q00", sequence), PulseChannel("Q01")])
    schedule.barrier()

    assert schedule.duration == sequence.duration
    assert schedule.get_sampled_sequence("Q01") == pytest.approx([0.0, 0.0])


def test_from_waveforms_rejects_different_sampling_periods():
    """Equal sample counts cannot align waveforms on different grids."""
    with pytest.raises(ValueError, match="sampling period"):
        PulseSchedule.from_waveforms(
            {
                "Q00": Arbitrary([0.1], sampling_period=0.4),
                "Q01": Arbitrary([0.2], sampling_period=2.0),
            }
        )


def test_plot_uses_the_channel_period_for_the_last_step(monkeypatch):
    """The plot ends at the schedule duration even under a different global period."""
    monkeypatch.setattr(qx.pulse.Waveform, "SAMPLING_PERIOD", 2.0)
    schedule = PulseSchedule()
    schedule.add("Q00", Arbitrary([0.1, 0.2], sampling_period=0.4))
    plots = []
    monkeypatch.setattr(
        "qxpulse.pulse_schedule.show_figure", lambda fig, **_: plots.append(fig)
    )

    schedule.plot()

    [figure] = plots
    assert figure.data[0].x == pytest.approx([0.0, 0.4, 0.8], abs=1e-12)


def test_add():
    """PulseSchedule should add a pulse to the sequence."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 0, 1j]))
        ps.add("Q01", Arbitrary([1j, 0, 1]))
    assert ps.labels == ["Q00", "Q01"]
    assert ps.values["Q00"] == pytest.approx([1, 0, 1j])
    assert ps.values["Q01"] == pytest.approx([1j, 0, 1])
    assert ps.length == 3
    assert ps.duration == 3 * dt


def test_label_order():
    """PulseSchedule should maintain the order of labels."""
    with PulseSchedule(["Q01", "Q00"]) as ps:
        ps.add("Q01", Arbitrary([1]))
        ps.add("Q00", Arbitrary([1]))
    assert ps.labels == ["Q01", "Q00"]

    with PulseSchedule() as ps:
        ps.add("Q01", Arbitrary([1]))
        ps.add("Q00", Arbitrary([1]))
    assert ps.labels == ["Q01", "Q00"]


def test_barrier():
    """PulseSchedule should add a barrier to the sequence."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 0, 1j]))
        ps.barrier()
        ps.add("Q01", Arbitrary([1j, 0, 1]))
    assert ps.values["Q00"] == pytest.approx([1, 0, 1j, 0, 0, 0])
    assert ps.values["Q01"] == pytest.approx([0, 0, 0, 1j, 0, 1])


@pytest.mark.parametrize("declaration", ["initial", "local", "after_global"])
def test_barrier_aligns_idle_channels_to_the_active_grid(monkeypatch, declaration):
    """An idle channel uses the active waveform's grid when the global period differs."""
    monkeypatch.setattr(qx.pulse.Waveform, "SAMPLING_PERIOD", 2.0)
    labels = ["Q00", "Q01"]
    schedule = PulseSchedule(labels if declaration == "initial" else None)
    schedule.add("Q00", Arbitrary([0.1], sampling_period=0.4))
    if declaration == "after_global":
        schedule.barrier()
    schedule.barrier(labels)

    assert schedule.length == 1
    assert schedule.get_sampled_sequence("Q01") == pytest.approx([0.0], abs=1e-12)
    assert schedule.get_sequence("Q01").sampling_period == 0.4


def test_specific_barrier():
    """PulseSchedule should add a barrier to specific qubits."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1]))
        ps.barrier(["Q00", "Q01"])
        ps.add("Q01", Arbitrary([1, 1, 1]))
        ps.add("Q02", Arbitrary([1, 1, 1]))

    assert ps.values["Q00"] == pytest.approx([1, 0, 0, 0])
    assert ps.values["Q01"] == pytest.approx([0, 1, 1, 1])
    assert ps.values["Q02"] == pytest.approx([1, 1, 1, 0])


def test_call():
    """PulseSchedule should call another PulseSchedule."""
    with PulseSchedule() as ps1:
        ps1.add("Q00", Arbitrary([1, 1]))

    with PulseSchedule() as ps2:
        ps2.call(ps1)
        ps2.add("Q01", Arbitrary([1, 1]))

    assert ps2.values["Q00"] == pytest.approx([1, 1])
    assert ps2.values["Q01"] == pytest.approx([1, 1])


def test_copy():
    """PulseSchedule should be copied."""
    with PulseSchedule() as ps1:
        ps1.add("Q00", Arbitrary([1, 1]))

    ps2 = ps1.copy()
    assert isinstance(ps2, PulseSchedule)
    assert ps1 != ps2
    assert ps2.values["Q00"] == pytest.approx([1, 1])


def test_padded_can_skip_deepcopy_without_mutating_original_schedule() -> None:
    """Given shallow padding, when mutating the padded sequence, then the original schedule stays unchanged."""
    with PulseSchedule() as schedule:
        schedule.add("Q00", Arbitrary([1, 2]))

    padded = schedule.padded(4 * dt, deepcopy=False)

    original_sequence = schedule.get_sequence("Q00", copy=False)
    padded_sequence = padded.get_sequence("Q00", copy=False)
    padded_sequence.pad(6 * dt)

    assert padded_sequence is not original_sequence
    assert original_sequence.values == pytest.approx([1, 2])
    assert padded.get_sampled_sequence("Q00", copy=False) == pytest.approx(
        [1, 2, 0, 0, 0, 0]
    )


@pytest.mark.parametrize("method_name", ["pad", "padded"])
def test_padding_accepts_float_equivalent_total_duration(method_name):
    """PulseSchedule padding should accept total duration equal within float roundoff."""
    original_dt = qx.pulse.get_sampling_period()
    try:
        qx.pulse.set_sampling_period(0.4)
        with PulseSchedule(["Q00"]) as schedule:
            schedule.add("Q00", Blank(duration=183.2))

        if method_name == "pad":
            result = schedule
            schedule.pad(183.2)
        else:
            result = schedule.padded(183.2)

        assert result.length == 458
        assert result.duration == pytest.approx(183.2, abs=1e-12)
    finally:
        qx.pulse.set_sampling_period(original_dt)


@pytest.mark.parametrize("method_name", ["pad", "padded"])
def test_padding_accepts_channel_sampling_periods(method_name):
    """PulseSchedule padding should preserve channel-local sampling periods."""
    original_dt = qx.pulse.get_sampling_period()
    try:
        schedule = PulseSchedule()
        qx.pulse.set_sampling_period(0.4)
        schedule.add("Q00", Blank(duration=4.0))
        qx.pulse.set_sampling_period(0.8)
        schedule.add("RQ00", Blank(duration=8.0))
        qx.pulse.set_sampling_period(original_dt)

        if method_name == "pad":
            result = schedule
            schedule.pad(8.0)
        else:
            result = schedule.padded(8.0)

        q_sequence = result.get_sequence("Q00", copy=False)
        readout_sequence = result.get_sequence("RQ00", copy=False)
        assert q_sequence.sampling_period == pytest.approx(0.4)
        assert readout_sequence.sampling_period == pytest.approx(0.8)
        assert q_sequence.duration == pytest.approx(8.0)
        assert readout_sequence.duration == pytest.approx(8.0)
        assert q_sequence.length == 20
        assert readout_sequence.length == 10
        assert result.duration == pytest.approx(8.0)
    finally:
        qx.pulse.set_sampling_period(original_dt)


def test_padding_rejects_shorter_channel_duration_without_mutation():
    """PulseSchedule padding should reject shorter duration before mutating channels."""
    original_dt = qx.pulse.get_sampling_period()
    try:
        schedule = PulseSchedule()
        qx.pulse.set_sampling_period(0.4)
        schedule.add("Q00", Blank(duration=4.0))
        qx.pulse.set_sampling_period(0.8)
        schedule.add("RQ00", Blank(duration=8.0))
        qx.pulse.set_sampling_period(original_dt)

        with pytest.raises(ValueError, match="Total duration"):
            schedule.pad(7.2)

        assert schedule.get_sequence("Q00", copy=False).duration == pytest.approx(4.0)
        assert schedule.get_sequence("RQ00", copy=False).duration == pytest.approx(8.0)
        assert schedule.duration == pytest.approx(8.0)
    finally:
        qx.pulse.set_sampling_period(original_dt)


def test_scaled():
    """PulseSchedule should be scaled by a given parameter."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 2, 3]))
        ps.add("Q01", Arbitrary([1j, 2j, 3j]))

    scaled = ps.scaled(0.5)
    assert scaled != ps
    assert scaled.values["Q00"] == pytest.approx([0.5, 1, 1.5])
    assert scaled.values["Q01"] == pytest.approx([0.5j, 1j, 1.5j])


def test_detuned():
    """PulseSchedule should be detuned by a given parameter."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 2, 3]))
        ps.add("Q01", Arbitrary([1j, 2j, 3j]))

    detuned = ps.detuned(0.001)
    assert detuned != ps
    assert detuned.values["Q00"] == pytest.approx(
        [
            1,
            2 * np.exp(-1j * 0.001 * 2 * np.pi * dt),
            3 * np.exp(-2j * 0.001 * 2 * np.pi * dt),
        ]
    )
    assert detuned.values["Q01"] == pytest.approx(
        [
            1j,
            2j * np.exp(-1j * 0.001 * 2 * np.pi * dt),
            3j * np.exp(-2j * 0.001 * 2 * np.pi * dt),
        ]
    )


def test_shifted():
    """PulseSchedule should be shifted by a given parameter."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 2, 3]))
        ps.add("Q01", Arbitrary([1j, 2j, 3j]))

    shifted = ps.shifted(np.pi / 2)
    assert shifted != ps
    assert shifted.values["Q00"] == pytest.approx([1j, 2j, 3j])
    assert shifted.values["Q01"] == pytest.approx([-1, -2, -3])


def test_repeated():
    """PulseSchedule should be repeated a given number of times."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 2, 3]))
        ps.add("Q01", Arbitrary([1j, 2j, 3j]))

    repeated = ps.repeated(2)
    assert repeated != ps
    assert repeated.values["Q00"] == pytest.approx([1, 2, 3, 1, 2, 3])
    assert repeated.values["Q01"] == pytest.approx([1j, 2j, 3j, 1j, 2j, 3j])

    repeated = ps.repeated(0)
    assert repeated.values["Q00"] == pytest.approx([])
    assert repeated.values["Q01"] == pytest.approx([])


def test_inverted():
    """PulseSchedule should be inverted."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 2, 3]))
        ps.add("Q01", Arbitrary([1j, 2j, 3j]))

    inverted = ps.inverted()
    assert inverted != ps
    assert inverted.values["Q00"] == pytest.approx([-3, -2, -1])
    assert inverted.values["Q01"] == pytest.approx([-3j, -2j, -1j])


def test_get_sequences():
    """PulseSchedule should return the sequences."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 0, 1j]))
        ps.add("Q01", Arbitrary([1j, 0, 1]))
    seq = ps.get_sequences()
    assert seq["Q00"] != ps._channels["Q00"].sequence
    assert seq["Q01"] != ps._channels["Q01"].sequence
    assert seq["Q00"].values == pytest.approx([1, 0, 1j])
    assert seq["Q01"].values == pytest.approx([1j, 0, 1])


def test_get_sampled_sequences():
    """PulseSchedule should return the sampled sequences."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 0, 1j]))
        ps.add("Q01", Arbitrary([1j, 0, 1]))
    sampled = ps.get_sampled_sequences()
    assert sampled["Q00"] == pytest.approx([1, 0, 1j])
    assert sampled["Q01"] == pytest.approx([1j, 0, 1])


def test_sequence_accessors_warn_on_deprecated_duration_and_align_options():
    """Sequence accessors should emit deprecation warnings for duration and align options."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 0, 1j]))
        ps.add("Q01", Arbitrary([1j, 0, 1]))

    sequence = cast(Any, ps).get_sequence
    sequences = cast(Any, ps).get_sequences
    sampled_sequence = cast(Any, ps).get_sampled_sequence
    sampled_sequences = cast(Any, ps).get_sampled_sequences

    with pytest.warns(DeprecationWarning, match="duration"):
        padded = sequence("Q00", duration=5 * dt, align="end")
    assert padded.values == pytest.approx([0, 0, 1, 0, 1j])

    with pytest.warns(DeprecationWarning, match="duration"):
        padded_all = sequences(duration=5 * dt, align="end")
    assert padded_all["Q01"].values == pytest.approx([0, 0, 1j, 0, 1])

    with pytest.warns(DeprecationWarning, match="duration"):
        sampled_padded = sampled_sequence("Q00", duration=5 * dt, align="end")
    assert sampled_padded == pytest.approx([0, 0, 1, 0, 1j])

    with pytest.warns(DeprecationWarning, match="duration"):
        sampled_padded_all = sampled_sequences(duration=5 * dt, align="end")
    assert sampled_padded_all["Q01"] == pytest.approx([0, 0, 1j, 0, 1])


def test_sampled_sequence_accessors_support_copy_options():
    """Sampled sequence accessors should honor copy options."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 0, 1j]))
        ps.add("Q01", Arbitrary([1j, 0, 1]))

    sampled_default = ps.get_sampled_sequence("Q00")
    sampled_copied = ps.get_sampled_sequence("Q00", copy=True)
    assert sampled_default == pytest.approx([1, 0, 1j])
    assert sampled_copied == pytest.approx([1, 0, 1j])

    sampled_default_all = ps.get_sampled_sequences()
    sampled_copied_all = ps.get_sampled_sequences(copy=True)
    assert sampled_default_all["Q01"] == pytest.approx([1j, 0, 1])
    assert sampled_copied_all["Q01"] == pytest.approx([1j, 0, 1])


def test_sequence_accessors_warn_on_deprecated_align_option():
    """Sequence accessors should emit a deprecation warning for align option."""
    with PulseSchedule() as ps:
        ps.add("Q00", Arbitrary([1, 0, 1j]))

    with pytest.warns(DeprecationWarning, match="align"):
        sequence = ps.get_sequence("Q00", align="end")
    assert sequence.values == pytest.approx([1, 0, 1j])


def test_get_pulse_ranges():
    """PulseSchedule should return the pulse ranges."""
    with PulseSchedule() as ps:
        ps.add("Q01", Arbitrary([1, 1, 1]))
        ps.barrier()
        ps.add("Q02", Arbitrary([1, 1, 1]))
        ps.barrier()
        ps.add("RQ01", Arbitrary([1, 1, 1]))
        ps.add("RQ02", Arbitrary([1, 1, 1]))
        ps.barrier()
        ps.add("Q01", Arbitrary([1, 1, 1]))
        ps.barrier()
        ps.add("RQ01", Arbitrary([1, 1, 1]))
        ps.add("RQ02", Arbitrary([1, 1, 1]))

    ranges_all = ps.get_pulse_ranges()
    assert ranges_all["Q01"] == pytest.approx([range(0, 3), range(9, 12)])
    assert ranges_all["RQ01"] == pytest.approx([range(6, 9), range(12, 15)])
    assert ranges_all["Q02"] == pytest.approx([range(3, 6)])
    assert ranges_all["RQ02"] == pytest.approx([range(6, 9), range(12, 15)])

    ranges_read = ps.get_pulse_ranges(["RQ01", "RQ02"])
    assert ranges_read["RQ01"] == pytest.approx([range(6, 9), range(12, 15)])
    assert ranges_read["RQ02"] == pytest.approx([range(6, 9), range(12, 15)])


def test_get_pulse_and_blank_ranges_respect_empty_labels() -> None:
    """Given empty labels, when getting ranges, then both methods return empty mappings."""
    with PulseSchedule() as ps:
        ps.add("Q01", Arbitrary([1, 1, 1]))
        ps.add("Q01", Blank(2))

    assert ps.get_pulse_ranges([]) == {}
    assert ps.get_blank_ranges([]) == {}


def test_usecase():
    """PulseSchedule should be working in a typical usecase."""
    x90 = Arbitrary([1, 1]).scaled(0.5)
    x180 = x90.scaled(2)
    y90 = x90.shifted(np.pi / 2)
    z90 = qx.VirtualZ(np.pi / 2)
    z180 = qx.VirtualZ(np.pi)
    h = qx.PulseArray([z180, y90])

    with qx.PulseSchedule() as ps1:
        ps1.add("Q00", h)
        ps1.add("Q00", z90)
        ps1.add("Q00", x180)
        ps1.add("Q00", z90)
        ps1.add("Q00", h)

    seq1 = ps1.get_sampled_sequence("Q00")
    phase1 = ps1.get_final_frame_shift("Q00")
    assert seq1 == pytest.approx(
        [
            -0.5j,
            -0.5j,
            1j,
            1j,
            -0.5j,
            -0.5j,
        ]
    )
    assert np.abs(phase1) == pytest.approx(np.pi)

    with qx.PulseSchedule(["Q00"]) as ps2:
        ps2.call(ps1)
        ps2.call(ps1.inverted())

    seq2 = ps2.get_sampled_sequence("Q00")
    phase2 = ps2.get_final_frame_shift("Q00")
    assert seq2 == pytest.approx(
        [
            -0.5j,
            -0.5j,
            1j,
            1j,
            -0.5j,
            -0.5j,
            0.5j,
            0.5j,
            -1j,
            -1j,
            0.5j,
            0.5j,
        ]
    )
    assert phase2 == pytest.approx(0)


def test_length_is_stable_against_global_sampling_period_changes():
    """PulseSchedule length should be stable after global sampling period changes."""
    from qubex.pulse import get_sampling_period, set_sampling_period

    original_dt = get_sampling_period()
    try:
        set_sampling_period(2.0)
        with PulseSchedule() as ps:
            ps.add("Q00", Arbitrary([1, 2, 3]))

        assert ps.length == 3

        set_sampling_period(1.0)
        assert ps.length == 3
    finally:
        set_sampling_period(original_dt)
