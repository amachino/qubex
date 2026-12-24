"""Tests for PulseArray behavior."""

import numpy as np
import pytest

import qubex as qx
from qubex.pulse import Arbitrary, Blank, PulseArray, Waveform

dt = qx.pulse.get_sampling_period()


def test_inheritance():
    """PulseArray should inherit from Waveform."""
    assert issubclass(PulseArray, Waveform)


def test_empty_init():
    """PulseArray should be initialized without any parameters."""
    arr = PulseArray()
    assert arr.name == "PulseArray"
    assert arr.length == 0
    assert arr.duration == 0.0
    assert arr.phase == 0.0
    assert arr.scale == 1.0
    assert arr.detuning == 0.0
    assert arr.values == pytest.approx([])
    assert arr.times == pytest.approx([])


def test_empty_list():
    """PulseArray should be initialized with an empty list."""
    arr = PulseArray([])
    assert arr.name == "PulseArray"
    assert arr.length == 0
    assert arr.duration == 0.0
    assert arr.phase == 0.0
    assert arr.scale == 1.0
    assert arr.detuning == 0.0
    assert arr.values == pytest.approx([])
    assert arr.times == pytest.approx([])


def test_explicit_sampling_period_survives_array_transforms(monkeypatch):
    """Arrays and their transforms retain an explicitly selected sampling grid."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    arr = PulseArray([Arbitrary([0, 1, 2], sampling_period=0.4)], sampling_period=0.4)

    for transformed in (arr, arr.flattened(), arr.inverted()):
        assert transformed.sampling_period == 0.4
        assert transformed.duration == pytest.approx(1.2)


def test_plot_ends_on_the_arrays_sampling_grid(monkeypatch):
    """The final step in the waveform plot uses the array's sampling period."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    arr = PulseArray([Arbitrary([0, 1, 2], sampling_period=0.4)], sampling_period=0.4)
    plots = []
    monkeypatch.setattr(
        "qxpulse.pulse_array.show_figure", lambda fig, **_: plots.append(fig)
    )

    arr.plot(show_physical_pulse=True)

    [figure] = plots
    assert figure.data[0].x == pytest.approx([0.0, 0.4, 0.8, 1.2])


def test_init():
    """PulseArray should be initialized with valid parameters."""
    pulse_1 = Arbitrary([0, -0.5, +0.5j])
    pulse_2 = Arbitrary([1, 2, 3])
    arr = PulseArray([pulse_1.scaled(2), pulse_2.repeated(2)])
    assert arr.length == 9
    assert arr.duration == 9 * dt
    assert arr.times == pytest.approx(np.arange(9) * dt)
    assert arr.values == pytest.approx([0, -1, 1j, 1, 2, 3, 1, 2, 3])
    assert arr.real == pytest.approx([0, -1, 0, 1, 2, 3, 1, 2, 3])
    assert arr.imag == pytest.approx([0, 0, 1, 0, 0, 0, 0, 0, 0])
    assert arr.abs == pytest.approx([0, 1, 1, 1, 2, 3, 1, 2, 3])
    assert arr.angle == pytest.approx([0, np.pi, np.pi / 2, 0, 0, 0, 0, 0, 0])


def test_copy():
    """PulseArray should be copied."""
    arr = PulseArray([Arbitrary([1, 2, 3]), Arbitrary([4, 5, 6])])
    copy = arr.copy()
    assert isinstance(copy, PulseArray)
    assert copy is not arr
    assert copy.values == pytest.approx(arr.values)


@pytest.mark.parametrize("repetitions", [0, 1, 2, 3])
def test_repeated_updates_cached_duration(repetitions: int) -> None:
    """Repeating an array with a cached duration should report its new duration."""
    arr = PulseArray([Arbitrary([1, 2, 3])])
    original_duration = arr.cached_duration

    repeated = arr.repeated(repetitions)

    assert repeated.cached_duration == pytest.approx(
        original_duration * repetitions, rel=1e-12, abs=1e-12
    )
    assert repeated.duration == repeated.cached_duration
    assert arr.duration == original_duration
    assert arr.cached_duration == original_duration


@pytest.mark.parametrize("operation", ["add", "added", "pad", "padded"])
def test_length_changes_invalidate_cached_duration(operation):
    """Extending a previously scheduled array updates the next schedule's timing."""
    array = PulseArray([Arbitrary([0.1])])
    assert array.cached_duration == dt
    if operation == "add":
        array.add(Blank(dt))
    elif operation == "added":
        array = array.added(Blank(dt))
    elif operation == "pad":
        array.pad(2 * dt)
    else:
        array = array.padded(2 * dt)

    with qx.pulse.PulseSchedule() as schedule:
        schedule.add("Q00", array)

    assert schedule.duration == pytest.approx(2 * dt, abs=1e-12)


def test_padded():
    """PulseArray should be padded with zeros."""
    arr = PulseArray([Arbitrary([1, 1]), Arbitrary([2, 2])])
    padded = arr.padded(10 * dt)
    assert padded != arr
    assert padded.values == pytest.approx([1, 1, 2, 2, 0, 0, 0, 0, 0, 0])

    padded_right = arr.padded(10 * dt, "right")
    assert padded_right.values == pytest.approx([1, 1, 2, 2, 0, 0, 0, 0, 0, 0])

    padded_left = arr.padded(10 * dt, "left")
    assert padded_left.values == pytest.approx([0, 0, 0, 0, 0, 0, 1, 1, 2, 2])


@pytest.mark.parametrize("method_name", ["pad", "padded"])
def test_padding_accepts_float_equivalent_total_duration(method_name):
    """PulseArray padding should accept total duration equal within float roundoff."""
    original_dt = qx.pulse.get_sampling_period()
    try:
        qx.pulse.set_sampling_period(0.4)
        arr = PulseArray([Blank(duration=183.2)])

        if method_name == "pad":
            result = arr
            arr.pad(183.2)
        else:
            result = arr.padded(183.2)

        assert result.length == 458
        assert result.duration == pytest.approx(183.2, abs=1e-12)
    finally:
        qx.pulse.set_sampling_period(original_dt)


def test_padding_rejects_total_duration_below_float_tolerance():
    """PulseArray padding should reject meaningfully shorter total duration."""
    original_dt = qx.pulse.get_sampling_period()
    try:
        qx.pulse.set_sampling_period(0.4)
        arr = PulseArray([Blank(duration=183.2)])

        with pytest.raises(ValueError, match="Total duration"):
            arr.padded(183.2 - 1e-6)
    finally:
        qx.pulse.set_sampling_period(original_dt)


def test_scaled():
    """PulseArray should be scaled by a given parameter."""
    pulse = Arbitrary([1, 2, 3])
    arr = PulseArray([pulse, pulse.scaled(2)])
    scaled = arr.scaled(0.1)
    assert scaled != arr
    assert scaled.values == pytest.approx([0.1, 0.2, 0.3, 0.2, 0.4, 0.6])


def test_detuned():
    """PulseArray should be detuned by a given parameter."""
    arr = PulseArray([Arbitrary([0.1, 0.1, 0.1])])
    detuned = arr.detuned(0.001)
    assert detuned != arr
    assert detuned.values == pytest.approx(
        [
            0.1,
            0.1 * np.exp(-1j * 0.001 * 2 * np.pi * dt),
            0.1 * np.exp(-2j * 0.001 * 2 * np.pi * dt),
        ]
    )


def test_shifted():
    """PulseArray should be shifted by a given parameter."""
    arr = PulseArray([Arbitrary([1, -1, 1j])])
    shifted = arr.shifted(np.pi / 2)
    assert shifted != arr
    assert shifted.values == pytest.approx([1j, -1j, -1])


def test_repeated():
    """PulseArray should be repeated a given number of times."""
    arr = PulseArray([Arbitrary([1, 2, 3]), Arbitrary([4, 5, 6])])
    repeated = arr.repeated(2)
    assert repeated != arr
    assert repeated.values == pytest.approx([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6])


def test_nested():
    """PulseArray should be nested."""
    pulse = Arbitrary([1, 2, 3])
    arr = PulseArray([pulse, pulse.scaled(2)])
    nested = PulseArray([arr, arr.scaled(2)])
    assert nested.values == pytest.approx([1, 2, 3, 2, 4, 6, 2, 4, 6, 4, 8, 12])


def test_elements_returns_detached_list_view():
    """PulseArray elements should return a detached list view."""
    arr = PulseArray([Arbitrary([1 + 0j])])

    exposed = arr.elements
    exposed.append(Arbitrary([2 + 0j]))

    assert arr.values == pytest.approx([1 + 0j])
