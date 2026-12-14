"""Deploy and validate reset aliases on QuEL-3 control ports."""

from __future__ import annotations

from collections.abc import Mapping

from qubex.backend.quel3 import Quel3BackendController
from qubex.backend.quel3.models import InstrumentSpec
from qubex.experiment import Experiment
from qubex.system import TargetType
from qubex.system.control_system import GenPort


def _validate_instrument(
    instrument: InstrumentSpec, port_id: str, frequency_ghz: float
) -> None:
    """Check the port, role, and frequency range reported by QuEL-3."""
    alias = instrument.alias
    if instrument.port_id != port_id or instrument.role != "TRANSMITTER":
        raise ValueError(
            f"Target alias {alias!r} must be a transmitter on port {port_id!r}."
        )
    # Compare in GHz so a saved value at either endpoint survives unit conversion.
    lower = instrument.frequency_range_min_hz / 1e9
    upper = instrument.frequency_range_max_hz / 1e9
    if not lower <= frequency_ghz <= upper:
        raise ValueError(
            f"Target alias {alias!r} on {port_id!r} does not cover frequency {frequency_ghz} GHz "
            f"in its deployed range [{lower}, {upper}] GHz."
        )


def _prepare_reset_targets(
    exp: Experiment,
    backend: Quel3BackendController,
    target: str,
    frequencies: Mapping[str, float | None],
    *,
    control_port: GenPort | None = None,
) -> dict[str, InstrumentSpec]:
    """Deploy missing reset aliases and return their confirmed instruments."""
    targets = exp.experiment_system.gen_targets
    port = targets[target].channel.port if control_port is None else control_port
    if not isinstance(port.number, int):
        raise TypeError(
            f"QuEL-3 reset for {target!r} requires an integer generator port."
        )
    port_id = f"{port.box_id}:tx_p{port.number:02d}"
    instruments = {
        spec.alias: spec for spec in backend.get_instrument_configuration().instruments
    }
    missing: dict[str, float] = {}
    confirmed: dict[str, InstrumentSpec] = {}
    for label, frequency in frequencies.items():
        if frequency is None:
            continue
        registered = targets.get(label)
        if registered is not None and (
            registered.qubit != target
            or registered.type != TargetType.CTRL_RESET
            or registered.channel.port != port
        ):
            raise ValueError(
                f"Reset alias {label!r} conflicts with the target on port {port_id!r}."
            )
        instrument = instruments.get(label)
        if instrument is not None:
            _validate_instrument(instrument, port_id, frequency)
            confirmed[label] = instrument
        if registered is None or instrument is None:
            missing[label] = frequency

    for label, frequency in missing.items():
        exp.register_custom_target(
            label=label,
            frequency=frequency,
            box_id=port.box_id,
            port_number=port.number,
            qubit_label=target,
            target_type=TargetType.CTRL_RESET,
        )
        instrument = next(
            (
                spec
                for spec in backend.get_instrument_configuration().instruments
                if spec.alias == label
            ),
            None,
        )
        if instrument is None:
            raise RuntimeError(
                f"QuEL-3 deployment did not confirm reset alias {label!r}."
            )
        _validate_instrument(instrument, port_id, frequency)
        confirmed[label] = instrument
    return confirmed
