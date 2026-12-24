"""Tests for backend target registry helpers."""

from __future__ import annotations

from typing import Literal, cast

import pytest

from qubex.system import Qubit, Resonator, Target, TargetType
from qubex.system.control_system import (
    CapChannel,
    CapPort,
    GenChannel,
    GenPort,
    PortType,
)
from qubex.system.target import CapTarget
from qubex.system.target_registry import TargetRegistry


def _make_qubit(label: str) -> Qubit:
    return Qubit(
        index=0,
        label=label,
        chip_id="chip",
        resonator=f"R{label}",
        _bare_frequency=5.0,
        _anharmonicity=-0.3,
        _control_frequency_ge=5.0,
        _control_frequency_ef=4.7,
    )


def _make_resonator(label: str, qubit: str) -> Resonator:
    return Resonator(
        index=0,
        label=label,
        chip_id="chip",
        qubit=qubit,
        _readout_frequency=6.5,
    )


def _make_gen_channel(*, sideband: Literal["U", "L"] = "U") -> GenChannel:
    port = GenPort(
        id="B0-P0",
        box_id="B0",
        number=0,
        type=PortType.CTRL,
        channels=(),
        sideband=sideband,
        lo_freq=9_000_000_000,
        cnco_freq=1_000_000_000,
    )
    return GenChannel(id="B0-P0-CH0", number=0, _port=port, fnco_freq=0)


def _make_cap_channel() -> CapChannel:
    port = CapPort(
        id="B0-P1",
        box_id="B0",
        number=1,
        type=PortType.READ_IN,
        channels=(),
        lo_freq=9_000_000_000,
        cnco_freq=1_000_000_000,
    )
    return CapChannel(id="B0-P1-CH0", number=0, _port=port, fnco_freq=0)


def _build_registry() -> TargetRegistry:
    qubit0 = _make_qubit("Q00")
    qubit1 = _make_qubit("Q01")
    read0 = _make_resonator("RQ00", "Q00")
    read1 = _make_resonator("RQ01", "Q01")
    gen_channel = _make_gen_channel()

    ge0 = Target.new_ge_target(qubit=qubit0, channel=gen_channel)
    ef0 = Target.new_ef_target(qubit=qubit0, channel=gen_channel)
    fh0 = Target.new_fh_target(qubit=qubit0, channel=gen_channel)
    readout0 = Target.new_read_target(resonator=read0, channel=gen_channel)
    readout1 = Target.new_read_target(resonator=read1, channel=gen_channel)
    cr_default = Target.new_cr_target(control_qubit=qubit0, channel=gen_channel)
    cr_pair = Target.new_cr_target(
        control_qubit=qubit0,
        target_qubit=qubit1,
        channel=gen_channel,
    )
    cap_read0 = CapTarget.new_read_target(
        resonator=read0,
        channel=_make_cap_channel(),
    )

    return TargetRegistry(
        gen_targets={
            ge0.label: ge0,
            ef0.label: ef0,
            fh0.label: fh0,
            readout0.label: readout0,
            readout1.label: readout1,
            cr_default.label: cr_default,
            cr_pair.label: cr_pair,
        },
        cap_targets={cap_read0.label: cap_read0},
    )


def test_target_registry_resolves_qubit_and_phase_labels() -> None:
    """Given mixed labels, when resolving labels, then qubit/control/read labels are returned."""
    registry = _build_registry()

    assert registry.resolve_qubit_label("Q00") == "Q00"
    assert registry.resolve_qubit_label("Q00-ef") == "Q00"
    assert registry.resolve_qubit_label("Q00-fh") == "Q00"
    assert registry.resolve_qubit_label("RQ00") == "Q00"
    assert registry.resolve_ge_label("RQ00") == "Q00"
    assert registry.resolve_ef_label("RQ00") == "Q00-ef"
    assert registry.resolve_fh_label("RQ00") == "Q00-fh"
    assert registry.resolve_read_label("Q00-ef") == "RQ00"


def test_reset_aliases_do_not_replace_ef_or_fh_targets() -> None:
    """Reset aliases resolve to their qubit without taking over transition lookup."""
    qubit = _make_qubit("Q00")
    channel = _make_gen_channel()
    reset_targets = [
        Target.new_target(
            label=label,
            frequency=frequency,
            object=qubit,
            channel=channel,
            type=TargetType.CTRL_RESET,
        )
        for label, frequency in (("Q00-f0g1", 1.6), ("Q00-ef-reset", 4.7))
    ]
    registry = TargetRegistry(
        gen_targets=[
            *reset_targets,
            Target.new_ef_target(qubit=qubit, channel=channel),
            Target.new_fh_target(qubit=qubit, channel=channel),
        ]
    )

    for target in reset_targets:
        assert registry.resolve_qubit_label(target.label) == "Q00"
        assert registry.resolve_ef_label(target.label) == "Q00-ef"
        assert registry.resolve_fh_label(target.label) == "Q00-fh"


def test_target_registry_resolves_cr_labels() -> None:
    """Given registered CR targets, when resolving, then default and pair labels are returned."""
    registry = _build_registry()

    assert registry.resolve_cr_label("Q00") == "Q00-CR"
    assert registry.resolve_cr_label("Q00", "Q01") == "Q00-Q01"
    assert registry.resolve_cr_label("Q00-CR") == "Q00-CR"
    assert registry.resolve_cr_pair("Q00-CR") == ("Q00", "CR")
    assert registry.resolve_cr_pair("Q00-Q01") == ("Q00", "Q01")


def test_target_registry_resolves_cr_pairs_independent_of_registration_order() -> None:
    """Given CR targets before GE targets, when building the registry, then CR pairs still resolve."""
    qubit0 = _make_qubit("Q00")
    qubit1 = _make_qubit("Q01")
    gen_channel = _make_gen_channel()
    cr_pair = Target.new_cr_target(
        control_qubit=qubit0,
        target_qubit=qubit1,
        channel=gen_channel,
    )
    ge0 = Target.new_ge_target(qubit=qubit0, channel=gen_channel)
    ge1 = Target.new_ge_target(qubit=qubit1, channel=gen_channel)

    registry = TargetRegistry(gen_targets=[cr_pair, ge0, ge1])

    assert registry.resolve_cr_pair("Q00-Q01") == ("Q00", "Q01")
    assert registry.resolve_cr_label("Q00", "Q01") == "Q00-Q01"


def test_target_registry_legacy_resolution_is_opt_in() -> None:
    """Given parser-compatible labels, when legacy flag is enabled, then single-qubit fallback works."""
    registry = _build_registry()

    with pytest.raises(ValueError, match="Qubit label could not be resolved"):
        registry.resolve_qubit_label("Q00_read")

    assert registry.resolve_qubit_label("Q00_read", allow_legacy=True) == "Q00"
    assert registry.resolve_ge_label("Q00_read", allow_legacy=True) == "Q00"
    assert registry.resolve_ef_label("Q00_read", allow_legacy=True) == "Q00-ef"
    assert registry.resolve_read_label("Q00_read", allow_legacy=True) == "RQ00"


def test_target_registry_resolves_custom_2q_metadata_without_label_parsing() -> None:
    """Given custom 2Q targets, when resolving qubits, then target metadata is used."""
    qubit0 = _make_qubit("Q00")
    qubit1 = _make_qubit("Q01")
    channel = _make_gen_channel()
    ge0 = Target.new_ge_target(qubit=qubit0, channel=channel)
    ge1 = Target.new_ge_target(qubit=qubit1, channel=channel)
    bswap = Target.new_target(
        label="CUSTOM-BSWAP",
        frequency=5.3,
        object=qubit0,
        channel=channel,
        type=TargetType.CTRL_2Q,
        metadata={"gate": "BSWAP", "active_qubit": "Q00", "passive_qubit": "Q01"},
    )
    generic = Target.new_target(
        label="CUSTOM-GENERIC",
        frequency=5.4,
        object=qubit0,
        channel=channel,
        type=TargetType.CTRL_2Q,
        metadata={"qubits": ("Q00", "Q01")},
    )
    registry = TargetRegistry(gen_targets=[ge0, ge1, bswap, generic])

    assert registry.resolve_2q_qubits("CUSTOM-BSWAP") == ("Q00", "Q01")
    assert registry.resolve_2q_qubits("CUSTOM-GENERIC") == ("Q00", "Q01")


def test_target_registry_does_not_parse_custom_2q_label_without_metadata() -> None:
    """Given custom 2Q target without metadata, when resolving qubits, then label is not parsed."""
    qubit0 = _make_qubit("Q00")
    qubit1 = _make_qubit("Q01")
    channel = _make_gen_channel()
    ge0 = Target.new_ge_target(qubit=qubit0, channel=channel)
    ge1 = Target.new_ge_target(qubit=qubit1, channel=channel)
    bswap = Target.new_target(
        label="Q00-Q01-bSWAP",
        frequency=5.3,
        object=qubit0,
        channel=channel,
        type=TargetType.CTRL_2Q,
    )
    registry = TargetRegistry(gen_targets=[ge0, ge1, bswap])

    with pytest.raises(ValueError, match="2Q target `Q00-Q01-bSWAP` is not registered"):
        registry.resolve_2q_qubits("Q00-Q01-bSWAP")


def test_target_registry_measurement_output_label_prefers_qubit() -> None:
    """Given target labels, when mapping measurement output, then qubit labels are preferred."""
    registry = _build_registry()

    assert registry.measurement_output_label("RQ00") == "Q00"
    assert registry.measurement_output_label("Q00") == "Q00"
    assert registry.measurement_output_label("M0") == "M0"


def test_target_registry_get_target_variants_return_registered_targets() -> None:
    """Given registered labels, when fetching target variants, then matching targets are returned."""
    registry = _build_registry()

    ge = registry.get_gen_target("Q00")
    read_out = registry.get_gen_target("RQ00")
    read_in = registry.get_cap_target("RQ00")

    assert ge.label == "Q00"
    assert read_out.label == "RQ00"
    assert read_in.label == "RQ00"


def test_target_registry_raises_for_unknown_labels() -> None:
    """Given unknown labels, when resolving, then descriptive errors are raised."""
    registry = _build_registry()
    qubit = _make_qubit("Q10")
    ge = Target.new_ge_target(qubit=qubit, channel=_make_gen_channel())
    no_read_registry = TargetRegistry(gen_targets={ge.label: ge})

    with pytest.raises(ValueError, match="Qubit label could not be resolved"):
        registry.resolve_qubit_label("BAD")
    with pytest.raises(ValueError, match="Readout target is not registered"):
        no_read_registry.resolve_read_label("Q10")
    with pytest.raises(KeyError, match="Generator target `BAD` is not registered"):
        registry.get_gen_target("BAD")
    with pytest.raises(KeyError, match="Capture target `BAD` is not registered"):
        registry.get_cap_target("BAD")


def test_target_registry_rejects_non_target_entries() -> None:
    """Given invalid entries, when building registry, then TypeError is raised."""
    qubit = _make_qubit("Q00")
    ge = Target.new_target(
        label="GEN",
        frequency=5.0,
        object=qubit,
        channel=_make_gen_channel(),
        type=TargetType.UNKNOWN,
    )

    invalid_entries = cast(dict[str, Target], {"GEN": ge, "RAW": object()})
    with pytest.raises(TypeError, match="gen_targets entries must be Target"):
        TargetRegistry(gen_targets=invalid_entries)


def test_target_registry_register_adds_generator_and_capture_targets() -> None:
    """Given empty registry, when registering targets, then metadata resolution succeeds."""
    registry = TargetRegistry()
    qubit = _make_qubit("Q00")
    resonator = _make_resonator("RQ00", "Q00")
    gen_channel = _make_gen_channel()
    cap_channel = _make_cap_channel()
    ge_target = Target.new_ge_target(qubit=qubit, channel=gen_channel)
    cap_target = CapTarget.new_read_target(resonator=resonator, channel=cap_channel)

    registry.register(ge_target)
    registry.register(cap_target)

    assert registry.resolve_ge_label("Q00") == "Q00"
    assert registry.resolve_read_label("Q00") == "RQ00"
    assert registry.get_cap_target("RQ00").label == "RQ00"


def test_target_registry_register_overwrites_existing_label() -> None:
    """Given duplicate label, when registering again, then latest target is stored."""
    qubit = _make_qubit("Q00")
    old_channel = _make_gen_channel(sideband="U")
    new_channel = _make_gen_channel(sideband="L")
    old_target = Target.new_ge_target(qubit=qubit, channel=old_channel)
    new_target = Target.new_target(
        label=old_target.label,
        frequency=5.123,
        object=qubit,
        channel=new_channel,
        type=TargetType.CTRL_GE,
    )
    registry = TargetRegistry(gen_targets={old_target.label: old_target})

    registry.register(new_target)

    updated = registry.get_gen_target("Q00")
    assert updated.frequency == 5.123
    assert updated.channel.port.sideband == "L"
