"""Configure QuEL-1 control ports for single-tone g0e1 reset."""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from rich.prompt import Confirm

from qubex.backend.backend_controller import BACKEND_KIND_QUEL1
from qubex.backend.quel1 import Quel1BackendController
from qubex.backend.quel1.quel1_backend_constants import AWG_SAFE_MAX_HZ, LO_STEP_HZ
from qubex.experiment import Experiment
from qubex.external_devices import ExternalDevicesController
from qubex.pulse import set_sampling_period
from qubex.system.config_loader import ConfigLoader
from qubex.system.control_system import GenPort, PortType
from qubex.system.experiment_system import ExperimentSystem
from qubex.system.quel1.quel1_port_configurator import (
    QUEL1_BOX_TYPES,
    ControlChannelConfig,
    ControlMixingConfig,
    MixingUtil,
    _collect_cr_targets,
)
from qubex.system.quel1.quel1_system_constants import (
    CNCO_CENTER_CTRL_HZ,
    FNCO_MAX_HZ,
    NCO_STEP_HZ,
)
from qubex.system.target import Target
from qubex.system.target_registry import TargetRegistry
from qubex.system.target_type import TargetType
from qubex.typing import ConfigurationMode

from .parameters import _frequency_hz, _reset_path, _saved_frequencies

if TYPE_CHECKING:
    from qxdriver_quel1.sysconf.db import SystemConfigDatabase

logger = logging.getLogger(__name__)

# Limit combined FNCO and waveform offsets, independently of the AWG bandwidth.
_MAX_IF_OFFSET_HZ = 800_000_000
# Cover the default coarse scan and the fine scan around any interior peak.
_DEFAULT_SWEEP_OFFSETS_GHZ = (-0.080, 0.010)


@dataclass(frozen=True)
class G0E1PortConfiguration:
    """Applied QuEL-1 reset layout and the CR directions it cannot support."""

    box_id: str
    port_number: int | tuple[int, int]
    channels: dict[int, tuple[str, ...]]
    g0e1_frequency_ghz: float
    unavailable_cr: tuple[str, ...]


def configure_g0e1_reset(
    exp: Experiment,
    targets: str | Collection[str],
    *,
    frequencies_ghz: Mapping[str, float] | None = None,
    sweep_half_width_ghz: float | None = None,
    path: Path | str | None = None,
    exclude: str | Collection[str] | None = None,
    confirm: bool = True,
) -> dict[str, G0E1PortConfiguration] | None:
    """
    Configure a connected QuEL-1 experiment with a g0e1 channel on each selected port.

    Pass all qubits that should use g0e1 in this configuration. Use
    `restore_g0e1_configuration` to return to a standard layout in this session.

    Parameters
    ----------
    exp : Experiment
        Connected QuEL-1 family experiment. This initializes the selected
        experiment boxes, including their readout, capture, and pump ports.
    targets : str or Collection[str]
        Active qubits to configure for g0e1. Each must have its own control
        port with two or three channels. GE and EF share channel 0 when both
        fit within the safe AWG band. On a three-channel port EF can move to
        channel 1. The last channel carries g0e1. CR can share any channel
        other than channel 0 when it fits along with the assigned tones.
    frequencies_ghz : Mapping[str, float] or None, optional
        Absolute RF center overrides. Other targets use the saved frequency
        or half the sum of the GE and resonator frequencies.
    sweep_half_width_ghz : float or None, optional
        Reserve this width on each side of the g0e1 center. When omitted,
        reserve a fixed range of −80 to +10 MHz relative to the g0e1 center.
    path : Path or str or None, optional
        Saved calibration file. Defaults to `.calibration/<system_id>/g0e1_reset.yaml`.
    exclude : str or Collection[str] or None, optional
        Exclusions as in `Experiment.configure()`. Defaults to the current
        experiment-system exclusions.
    confirm : bool, optional
        Prompt before applying the planned configuration.

    Returns
    -------
    dict[str, G0E1PortConfiguration] or None
        Applied layouts keyed by qubit, or `None` if cancelled. CR directions
        unavailable in the new configuration are also logged.

    Notes
    -----
    `exp.reload()` rebuilds the standard model and clears registered reset
    schedules. To resume g0e1 afterwards, reapply this configuration with the
    selected targets and exclusions, then prepare and register the reset pulses.
    Apply the configuration outside `exp.modified_frequencies()` scopes.
    The AWG offset limit is ±200 MHz, including the full reserved g0e1 sweep.
    When layouts cover the same number of CR directions, prefer directions
    available in the standard configuration and then greater frequency margin.

    Examples
    --------
    >>> exp.connect()
    >>> layouts = configure_g0e1_reset(exp, "Q31")
    """
    backend = exp.backend_controller
    if not isinstance(backend, Quel1BackendController):
        raise TypeError("configure_g0e1_reset requires a QuEL-1 family backend.")
    if not exp.is_connected():
        raise RuntimeError("Connect the QuEL-1 experiment before configuring g0e1.")
    labels = (targets,) if isinstance(targets, str) else tuple(targets)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Specify a nonempty set of distinct g0e1 targets.")
    unknown = set(labels) - set(exp.qubit_labels)
    if unknown:
        raise ValueError(f"Inactive g0e1 target(s): {', '.join(sorted(unknown))}.")
    if sweep_half_width_ghz is None:
        low_offset, high_offset = _DEFAULT_SWEEP_OFFSETS_GHZ
    else:
        if not math.isfinite(sweep_half_width_ghz) or sweep_half_width_ghz < 0:
            raise ValueError("sweep_half_width_ghz must be finite and nonnegative.")
        low_offset, high_offset = -sweep_half_width_ghz, sweep_half_width_ghz
    sweep_offsets_hz = (low_offset * 1e9, high_offset * 1e9)
    overrides = dict(frequencies_ghz or {})
    if set(overrides) - set(labels):
        raise ValueError("g0e1 frequency overrides must refer to selected targets.")
    system_id = exp.config_loader.system_id
    calibration_path = _reset_path(system_id, path)
    saved = _saved_frequencies(
        calibration_path, system_id, set(labels) - overrides.keys()
    )
    current = exp.experiment_system
    excluded = (
        current.targets_to_exclude
        if exclude is None
        else [exclude]
        if isinstance(exclude, str)
        else list(exclude)
    )
    loader = _load_standard_configuration(exp, excluded=excluded)
    system = loader.get_experiment_system()
    plans, report = _plan_layouts(
        system, labels, saved | overrides, sweep_offsets_hz, current.cr_targets
    )
    if confirm:
        changes = "\n".join(
            f"{label} ({port.box_id}:{port.port_number}): {port.channels}"
            + (
                f" (unavailable CR targets {', '.join(port.unavailable_cr)})"
                if port.unavailable_cr
                else ""
            )
            for label, port in report.items()
        )
        if not Confirm.ask(
            f"Apply g0e1 and initialize the experiment boxes?\n{changes}"
        ):
            return None

    _install_reset_layouts(system, plans)
    _apply_configuration(exp, backend, loader)
    for label, port in report.items():
        if port.unavailable_cr:
            logger.warning(
                "%s g0e1 configuration: unavailable CR targets %s",
                label,
                ", ".join(port.unavailable_cr),
            )
    return report


def restore_g0e1_configuration(
    exp: Experiment,
    *,
    mode: ConfigurationMode | None = None,
    confirm: bool = True,
) -> None:
    """
    Restore the standard QuEL-1 configuration after using g0e1.

    The configuration can be reapplied if a previous restore failed readback.
    Restore it outside `exp.modified_frequencies()` scopes.

    Parameters
    ----------
    exp : Experiment
        Connected experiment configured with `configure_g0e1_reset`.
    mode : ConfigurationMode or None, optional
        Standard control layout to restore. Defaults to the active standard
        mode before applying the g0e1 layout.
    confirm : bool, optional
        Prompt before applying the standard configuration.
    """
    backend = exp.backend_controller
    if not isinstance(backend, Quel1BackendController):
        raise TypeError("restore_g0e1_configuration requires a QuEL-1 family backend.")
    current = exp.experiment_system
    if not exp.is_connected():
        raise RuntimeError(
            "Connect the QuEL-1 experiment before restoring its configuration."
        )
    loader = _load_standard_configuration(
        exp, mode=mode, excluded=current.targets_to_exclude
    )
    if confirm and not Confirm.ask("Restore the standard QuEL-1 configuration?"):
        return
    _apply_configuration(exp, backend, loader)


def _load_standard_configuration(
    exp: Experiment,
    *,
    excluded: list[str],
    mode: ConfigurationMode | None = None,
) -> ConfigLoader:
    """Stage the standard configuration without changing the active session."""
    current = exp.config_loader
    loader = ConfigLoader(
        system_id=current.system_id,
        config_dir=current.config_path,
        params_dir=current.params_path,
        autoload=False,
    )
    if mode is None:
        mode = exp.experiment_system._configuration_mode  # noqa: SLF001
    loader.load(targets_to_exclude=excluded, configuration_mode=mode)
    if loader.backend_kind != BACKEND_KIND_QUEL1:
        raise ValueError("The staged configuration must use the QuEL-1 backend.")
    return loader


def _apply_configuration(
    exp: Experiment,
    backend: Quel1BackendController,
    loader: ConfigLoader,
) -> None:
    """Install the staged model, synchronize the driver, and push once."""
    if exp.ctx.frequency_overrides:
        raise ValueError(
            "Exit exp.modified_frequencies() before changing the g0e1 configuration."
        )

    system = loader.get_experiment_system()
    external_devices = ExternalDevicesController(loader.external_devices_config)
    manager = exp.system_manager
    previous_state = manager.cached_state
    labels = exp.qubit_labels
    selected_muxes = {
        system.get_mux_by_qubit(label).index
        for label in labels
        if system.get_qubit_port_set(label) is not None
    }
    box_ids = {box.id for box in system.get_boxes_for_qubits(labels)}
    box_ids.update(
        port.box_id
        for mux, port in system.wiring_info.pump
        if mux.index in selected_muxes
    )
    targets = system.gen_targets
    control_ports = {
        label: targets[label].channel.port for label in labels if label in targets
    }
    changed_channels = _changed_control_channels(exp.experiment_system, system)
    # Install the prepared configuration with the connected controller.
    # SystemManager.load() constructs and immediately publishes a standard model.
    try:
        _remove_driver_bindings(backend, changed_channels, control_ports)
        manager._external_devices_controller = external_devices  # noqa: SLF001
        manager._config_loader = loader  # noqa: SLF001
        manager._experiment_system = system  # noqa: SLF001
        manager._sync_experiment_system_to_backend_controller()  # noqa: SLF001
        exp.session_service.ctx.reset_schedules.clear()
        manager.push(
            box_ids=sorted(box_ids), target_labels=list(exp.targets), confirm=False
        )
        _verify_port_settings(backend, control_ports)
    except Exception:
        # A failed push can leave partial hardware writes. Keep the intended
        # model available for retry without marking it as verified.
        manager._cached_state = previous_state  # noqa: SLF001
        raise
    set_sampling_period(exp.measurement.sampling_period)


def _plan_layouts(
    system: ExperimentSystem,
    labels: Sequence[str],
    frequencies: Mapping[str, float],
    sweep_offsets_hz: tuple[float, float],
    previous_cr: Sequence[Target],
) -> tuple[
    dict[str, tuple[float, ControlMixingConfig]], dict[str, G0E1PortConfiguration]
]:
    plans: dict[str, tuple[float, ControlMixingConfig]] = {}
    report: dict[str, G0E1PortConfiguration] = {}
    selected = set(labels)
    standard_cr = {
        target.label
        for target in system.cr_targets
        if target.qubit in selected and target.is_available
    }
    for label in labels:
        port = system.get_control_port(label)
        if system.get_box(port.box_id).type not in QUEL1_BOX_TYPES:
            raise TypeError(f"{label} is not wired to a QuEL-1 family port.")
        if any(
            other.label != label and other_port.id == port.id
            for other, other_port in system.wiring_info.ctrl
        ):
            raise ValueError(
                f"{label} ({port.box_id}:{port.number}) has a shared control port. "
                "g0e1 requires a dedicated control port."
            )
        if port.n_channels not in (2, 3):
            raise ValueError(
                f"{label} ({port.box_id}:{port.number}) has {port.n_channels} AWG "
                "channel(s). g0e1 requires two or three."
            )
        frequency = (
            frequencies[label]
            if label in frequencies
            else _estimate_reset_frequency(system, label)
        )
        cr = {
            candidate["label"]: candidate["frequency"]
            for candidate in _collect_cr_targets(
                qubit=system.get_qubit(label),
                get_spectator_qubits=system.get_spectator_qubits,
                excluded_targets=system.targets_to_exclude,
            )
        }
        config = _plan_control_port(
            system, label, frequency, sweep_offsets_hz, cr, standard_cr
        )
        plans[label] = frequency, config
        channels = {
            index: tuple(settings["targets"])
            for index, settings in sorted(config["channels"].items())
        }
        unavailable = {target.label for target in previous_cr if target.qubit == label}
        unavailable.update(cr)
        for assigned in channels.values():
            unavailable.difference_update(assigned)
        report[label] = G0E1PortConfiguration(
            port.box_id, port.number, channels, frequency, tuple(sorted(unavailable))
        )
    return plans, report


def _estimate_reset_frequency(system: ExperimentSystem, label: str) -> float:
    """Estimate the reset carrier from the GE and resonator frequencies."""
    qubit = system.get_qubit(label)
    resonator = system.get_resonator(qubit.resonator)
    readout_frequency = next(
        (
            frequency
            for frequency in (
                resonator.frequency_e,
                resonator.frequency_g,
                resonator.frequency,
            )
            if math.isfinite(frequency) and frequency > 0
        ),
        math.nan,
    )
    return (qubit.frequency + readout_frequency) / 2


@dataclass(frozen=True)
class _ChannelOption:
    """One FNCO center and its margins for the required tones and CR directions."""

    center: int
    required_margin: float
    cr_margins: dict[str, float]


@dataclass(frozen=True)
class _PortLayout:
    """Selected oscillator settings and CR routing before building target bindings."""

    lo: int | None
    cnco: int
    shared_ge_ef: bool
    channels: tuple[_ChannelOption, ...]
    cr_channels: dict[str, int]


def _plan_control_port(
    system: ExperimentSystem,
    label: str,
    frequency_ghz: float,
    sweep_offsets_hz: tuple[float, float],
    cr_frequencies: Mapping[str, float],
    standard_cr: set[str],
) -> ControlMixingConfig:
    """Fit GE, EF, g0e1, and the available CR directions on one control port."""
    qubit = system.get_qubit(label)
    port = system.get_control_port(label)
    ge = _frequency_hz(qubit.frequency, f"GE frequency for {label}")
    ef = _frequency_hz(qubit.control_frequency_ef, f"EF frequency for {label}")
    reset = _frequency_hz(frequency_ghz, f"g0e1 frequency for {label}")
    ge_low, ge_high = sorted((ge, ef))
    reset_low = reset + sweep_offsets_hz[0]
    reset_high = reset + sweep_offsets_hz[1]
    lower, upper = min(ge_low, reset_low), max(ge_high, reset_high)
    if reset_low <= 0 or not math.isfinite(reset_high):
        raise ValueError(f"Invalid g0e1 sweep range for {label}.")
    # Mixer outputs lie on an LO-shifted NCO grid. Enumerate both grids before
    # evaluating the actual coarse frequency returned by MixingUtil.
    grid = math.gcd(LO_STEP_HZ, NCO_STEP_HZ)
    first = math.floor((upper - _MAX_IF_OFFSET_HZ) / grid)
    last = math.ceil((lower + _MAX_IF_OFFSET_HZ) / grid)
    best_score: tuple[bool, int, int, float, float] | None = None
    best: _PortLayout | None = None
    seen: set[tuple[int | None, int]] = set()
    three_channels = port.n_channels == 3
    for index in range(first, last + 1):
        lo, cnco, coarse = MixingUtil.calc_lo_cnco(
            index * grid, CNCO_CENTER_CTRL_HZ, port.sideband
        )
        required_if_offset = max(upper - coarse, coarse - lower)
        if (lo, cnco) in seen or required_if_offset > _MAX_IF_OFFSET_HZ:
            continue
        seen.add((lo, cnco))
        gate_options = _channel_options(coarse, (ge_low, ge_high), {})
        shared_ge_ef = bool(gate_options)
        if not shared_ge_ef:
            if not three_channels or (best is not None and best.shared_ge_ef):
                continue
            gate_options = _channel_options(coarse, (ge, ge), {})
        if not gate_options:
            continue
        gate = max(gate_options, key=lambda option: option.required_margin)
        eligible_cr = {
            cr: frequency
            for cr, frequency in cr_frequencies.items()
            if abs(frequency - coarse) <= _MAX_IF_OFFSET_HZ
        }
        reset_options = _channel_options(coarse, (reset_low, reset_high), eligible_cr)
        if three_channels:
            middle_band = None if shared_ge_ef else (ef, ef)
            middle_options = _channel_options(coarse, middle_band, eligible_cr)
            other_channels = product(middle_options, reset_options)
        else:
            other_channels = product(reset_options)

        for others in other_channels:
            cr_routes = _assign_cr(others)
            required_margins = (
                gate.required_margin,
                *(c.required_margin for c in others),
            )
            if_margin = _MAX_IF_OFFSET_HZ - max(
                required_if_offset,
                max((abs(eligible_cr[cr] - coarse) for cr in cr_routes), default=0.0),
            )
            minimum_margin = min(
                if_margin,
                *required_margins,
                *(margin for _, margin in cr_routes.values()),
            )
            score = (
                shared_ge_ef,
                len(cr_routes),
                len(standard_cr.intersection(cr_routes)),
                minimum_margin,
                sum(required_margins),
            )
            if best_score is not None and score <= best_score:
                continue
            best_score = score
            best = _PortLayout(
                lo=lo,
                cnco=cnco,
                shared_ge_ef=shared_ge_ef,
                channels=(gate, *others),
                cr_channels={cr: channel for cr, (channel, _) in cr_routes.items()},
            )

    if best is None:
        if not three_channels:
            raise ValueError(
                f"{label} ({port.box_id}:{port.number}): GE and EF must share channel 0 "
                "within the safe AWG band while leaving channel 1 for the g0e1 sweep."
            )
        raise ValueError(
            f"{label} ({port.box_id}:{port.number}): GE, EF and the g0e1 sweep "
            f"[{reset_low / 1e9:g}, {reset_high / 1e9:g}] GHz do not fit the QuEL-1 bandwidth."
        )
    return _build_control_config(label, port, best)


def _channel_options(
    coarse: int, required_band: tuple[float, float] | None, cr: Mapping[str, float]
) -> list[_ChannelOption]:
    """List FNCO centers that cover the required tones and any eligible CR targets."""
    options = []
    for offset in range(-FNCO_MAX_HZ, FNCO_MAX_HZ + 1, NCO_STEP_HZ):
        center = coarse + offset
        required_margin = AWG_SAFE_MAX_HZ - max(
            (abs(frequency - center) for frequency in required_band or ()), default=0.0
        )
        if required_margin < 0:
            continue
        cr_margins = {
            label: AWG_SAFE_MAX_HZ - abs(frequency - center)
            for label, frequency in cr.items()
            if abs(frequency - center) <= AWG_SAFE_MAX_HZ
        }
        if required_band is not None or cr_margins or offset == 0:
            options.append(_ChannelOption(center, required_margin, cr_margins))
    return options


def _assign_cr(channels: Sequence[_ChannelOption]) -> dict[str, tuple[int, float]]:
    """Place each CR direction once, preferring more margin then the lower channel."""
    routes: dict[str, tuple[int, float]] = {}
    for number, channel in enumerate(channels, start=1):
        for label, margin in channel.cr_margins.items():
            if label not in routes or margin > routes[label][1]:
                routes[label] = (number, margin)
    return routes


def _build_control_config(
    label: str, port: GenPort, layout: _PortLayout
) -> ControlMixingConfig:
    """Build the final bindings and use zero FNCO for channels without targets."""
    targets: list[list[str]] = [[] for _ in layout.channels]
    targets[0].append(label)
    targets[0 if layout.shared_ge_ef else 1].append(f"{label}-ef")
    targets[-1].append(f"{label}-g0e1")
    if layout.cr_channels:
        targets[min(layout.cr_channels.values())].append(f"{label}-CR")
        for cr, channel in sorted(layout.cr_channels.items()):
            targets[channel].append(cr)

    channels: dict[int, ControlChannelConfig] = {}
    for number, (option, labels) in enumerate(
        zip(layout.channels, targets, strict=True)
    ):
        fnco = 0
        if labels:
            fnco, _ = MixingUtil.calc_fnco(
                option.center, port.sideband, layout.lo, layout.cnco
            )
        channels[number] = {"fnco": fnco, "targets": labels}
    return {"lo": layout.lo, "cnco": layout.cnco, "channels": channels}


def _install_reset_layouts(
    system: ExperimentSystem,
    plans: Mapping[str, tuple[float, ControlMixingConfig]],
) -> None:
    """Apply g0e1 oscillator settings and targets to a staged experiment system."""
    ports = {label: system.get_control_port(label) for label in plans}
    port_ids = {port.id for port in ports.values()}
    targets = {
        label: target
        for label, target in system.gen_targets.items()
        if target.channel.port.id not in port_ids
    }
    for label, (frequency, config) in plans.items():
        port = ports[label]
        port.lo_freq = config["lo"]
        port.cnco_freq = config["cnco"]
        reset_label = f"{label}-g0e1"
        for number, settings in config["channels"].items():
            channel = port.channels[number]
            channel.fnco_freq = settings["fnco"]
            for target_label in settings["targets"]:
                if target_label == reset_label:
                    target = Target.new_target(
                        label=reset_label,
                        object=system.get_qubit(label),
                        channel=channel,
                        frequency=frequency,
                        type=TargetType.CTRL_RESET,
                        metadata={"reset": "g0e1"},
                    )
                else:
                    target = system._build_quel1_control_target(  # noqa: SLF001
                        target_label=target_label,
                        channel=channel,
                        lo=config["lo"],
                        cnco=config["cnco"],
                        fnco=settings["fnco"],
                        ssb=port.sideband,
                    )
                targets[target.label] = target

    # Registering targets individually cannot remove displaced EF or CR labels.
    system._target_registry = TargetRegistry(  # noqa: SLF001
        gen_targets=dict(sorted(targets.items())), cap_targets=system.cap_targets
    )


def _reset_channel_ids(system: ExperimentSystem) -> set[str]:
    """Find all channels on control ports configured for g0e1."""
    return {
        channel.id
        for target in system.gen_targets.values()
        if target.type is TargetType.CTRL_RESET
        and target.metadata.get("reset") == "g0e1"
        for channel in target.channel.port.channels
    }


def _changed_control_channels(
    current: ExperimentSystem, staged: ExperimentSystem
) -> set[str]:
    """Find g0e1 channels and any control channels with changed assignments."""
    changed = _reset_channel_ids(current) | _reset_channel_ids(staged)
    before, after = (
        {
            (label, target.channel.id)
            for label, target in system.gen_targets.items()
            if target.channel.port.type == PortType.CTRL
        }
        for system in (current, staged)
    )
    changed.update(channel for _, channel in before.symmetric_difference(after))
    return changed


def _remove_driver_bindings(
    backend: Quel1BackendController,
    channel_ids: set[str],
    control_ports: Mapping[str, GenPort],
) -> None:
    """Remove prior relations for the control channels being reassigned."""
    database = cast("SystemConfigDatabase", backend.qubecalib.system_config_database)
    # A standard configure can drop the reset target from the model while
    # leaving its dedicated channel and the old gate bindings in the driver.
    for label, port in control_ports.items():
        port_channels = {channel.id for channel in port.channels}
        if port_channels.intersection(database.get_channels_by_target(f"{label}-g0e1")):
            channel_ids.update(port_channels)
    relations = database.relation_channel_target
    removed = {label for channel, label in relations if channel in channel_ids}
    relations[:] = [
        (channel, label) for channel, label in relations if channel not in channel_ids
    ]
    still_bound = {label for _, label in relations}
    for label in removed - still_bound:
        database.target_settings.pop(label, None)


def _verify_port_settings(
    backend: Quel1BackendController,
    ports: Mapping[str, GenPort],
) -> None:
    """Verify that the active control ports match the intended oscillator settings."""
    dumps = {box: backend.dump_box(box) for box in {p.box_id for p in ports.values()}}
    for label, port in ports.items():
        actual = dumps[port.box_id].get("ports", {}).get(port.number, {})
        _validate_port_readback(label, port, actual)


def _validate_port_readback(
    label: str, port: GenPort, actual: Mapping[str, Any]
) -> None:
    """Require the readback to match the control port's output settings."""
    channels = actual.get("channels")
    if (
        actual.get("lo_freq") != port.lo_freq
        or actual.get("cnco_freq") != port.cnco_freq
        or (port.sideband is not None and actual.get("sideband") != port.sideband)
        or (
            port.rfswitch is not None
            and actual.get("rfswitch", port.rfswitch) != port.rfswitch
        )
        or not isinstance(channels, Mapping)
        or channels.keys() != {channel.number for channel in port.channels}
        or any(
            channels[channel.number].get("fnco_freq") != channel.fnco_freq
            for channel in port.channels
        )
    ):
        raise RuntimeError(
            f"g0e1 readback mismatch for {label} ({port.box_id}:{port.number}). "
            "Reapply the intended configuration before using this control port."
        )
