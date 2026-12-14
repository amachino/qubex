"""Configure QuEL-1 control ports for single-tone g0e1 reset."""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml
from rich.prompt import Confirm

from qubex.backend.backend_controller import BACKEND_KIND_QUEL1
from qubex.backend.quel1 import Quel1BackendController
from qubex.backend.quel1.quel1_backend_constants import LO_STEP_HZ
from qubex.experiment import Experiment
from qubex.experiment.experiment_constants import CALIBRATION_DIR
from qubex.external_devices import ExternalDevicesController
from qubex.pulse import set_sampling_period
from qubex.system.config_loader import ConfigLoader
from qubex.system.control_system import GenPort, PortType
from qubex.system.experiment_system import ExperimentSystem
from qubex.system.quel1.quel1_port_configurator import (
    QUEL1_BOX_TYPES,
    ControlMixingConfig,
    CrTargetConfig,
    MixingUtil,
    _collect_cr_targets,
)
from qubex.system.quel1.quel1_system_constants import (
    AWG_MAX_HZ,
    CNCO_CENTER_CTRL_HZ,
    FNCO_MAX_HZ,
    NCO_STEP_HZ,
)
from qubex.system.target import Target
from qubex.system.target_registry import TargetRegistry
from qubex.system.target_type import TargetType
from qubex.typing import ConfigurationMode

if TYPE_CHECKING:
    from qxdriver_quel1.sysconf.db import SystemConfigDatabase

logger = logging.getLogger(__name__)

# Limit combined FNCO and waveform offsets, independently of the AWG bandwidth.
_MAX_IF_OFFSET_HZ = 800_000_000


@dataclass(frozen=True)
class G0E1PortConfiguration:
    """Applied QuEL-1 reset layout and CR directions lost during configuration."""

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
    sweep_half_width_ghz: float = 0.06,
    path: Path | str | None = None,
    exclude: str | Collection[str] | None = None,
    confirm: bool = True,
) -> dict[str, G0E1PortConfiguration] | None:
    """
    Configure a connected QuEL-1 experiment with dedicated g0e1 channels.

    Pass all qubits that should use g0e1 in this configuration. Use
    `restore_g0e1_configuration` to return to a standard layout in this session.

    Parameters
    ----------
    exp : Experiment
        Connected QuEL-1 family experiment. This initializes the selected
        experiment boxes, including their readout, capture, and pump ports.
    targets : str or Collection[str]
        Active qubits to configure for g0e1. Each must have its own control
        port with two or three channels. Two-channel ports use GE/EF and g0e1.
        Three-channel ports use GE/EF, CR, and g0e1, in that order.
    frequencies_ghz : Mapping[str, float] or None, optional
        Absolute RF center overrides. Other targets use the saved frequency
        or half the sum of the GE and resonator frequencies.
    sweep_half_width_ghz : float, optional
        Reserved sweep range on each side of the g0e1 center. Defaults to 0.06.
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
    sweep_half_width_hz = sweep_half_width_ghz * 1e9
    if not math.isfinite(sweep_half_width_hz) or sweep_half_width_hz < 0:
        raise ValueError("sweep_half_width_ghz must be finite and nonnegative.")
    overrides = dict(frequencies_ghz or {})
    if set(overrides) - set(labels):
        raise ValueError("g0e1 frequency overrides must refer to selected targets.")
    system_id = exp.config_loader.system_id
    calibration_path = _reset_calibration_path(system_id, path)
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
        system, labels, saved | overrides, sweep_half_width_hz, current.cr_targets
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


def _reset_calibration_path(system_id: str, path: Path | str | None) -> Path:
    """Resolve the local g0e1 calibration path."""
    if path is not None:
        return Path(path)
    return Path(CALIBRATION_DIR) / system_id / "g0e1_reset.yaml"


def _read_reset_document(path: Path, system_id: str) -> dict[str, Any]:
    """Read the versioned g0e1 calibration document for this system."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid g0e1 reset calibration in {path}: {exc}") from exc
    if (
        not isinstance(document, dict)
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("system_id") != system_id
        or not isinstance(document.get("data"), dict)
    ):
        raise ValueError(f"Invalid version or system ID in g0e1 calibration {path}.")
    return document


def _saved_frequencies(
    path: Path, system_id: str, labels: set[str]
) -> dict[str, float]:
    """Read the portion of the reset calibration needed for port planning."""
    if not labels:
        return {}
    try:
        data = _read_reset_document(path, system_id)["data"]
    except FileNotFoundError:
        return {}
    result: dict[str, float] = {}
    for label in sorted(labels.intersection(data)):
        entry = data[label]
        frequency = entry.get("g0e1_frequency_ghz") if isinstance(entry, dict) else None
        if isinstance(frequency, bool) or not isinstance(frequency, (int, float)):
            raise TypeError(f"Invalid g0e1 frequency for {label} in {path}.")
        _frequency_hz(frequency, f"g0e1 frequency for {label}")
        result[label] = float(frequency)
    return result


def _plan_layouts(
    system: ExperimentSystem,
    labels: Sequence[str],
    frequencies: Mapping[str, float],
    sweep_half_width_hz: float,
    previous_cr: Sequence[Target],
) -> tuple[
    dict[str, tuple[float, ControlMixingConfig]], dict[str, G0E1PortConfiguration]
]:
    plans: dict[str, tuple[float, ControlMixingConfig]] = {}
    report: dict[str, G0E1PortConfiguration] = {}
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
        cr = (
            _collect_cr_targets(
                qubit=system.get_qubit(label),
                get_spectator_qubits=system.get_spectator_qubits,
                excluded_targets=system.targets_to_exclude,
            )
            if port.n_channels == 3
            else []
        )
        config = _plan_control_port(system, label, frequency, sweep_half_width_hz, cr)
        plans[label] = frequency, config
        channels = {
            index: tuple(settings["targets"])
            for index, settings in sorted(config["channels"].items())
        }
        unavailable = {target.label for target in previous_cr if target.qubit == label}
        unavailable.update(target["label"] for target in cr)
        unavailable.difference_update(channels[1])
        report[label] = G0E1PortConfiguration(
            port.box_id, port.number, channels, frequency, tuple(sorted(unavailable))
        )
    return plans, report


def _estimate_reset_frequency(system: ExperimentSystem, label: str) -> float:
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


def _plan_control_port(
    system: ExperimentSystem,
    label: str,
    frequency_ghz: float,
    sweep_half_width_hz: float,
    candidates: Sequence[CrTargetConfig],
) -> ControlMixingConfig:
    """Fit GE, EF, g0e1, and the available CR directions on one control port."""
    qubit = system.get_qubit(label)
    port = system.get_control_port(label)
    ge = _frequency_hz(qubit.frequency, f"GE frequency for {label}")
    ef = _frequency_hz(qubit.control_frequency_ef, f"EF frequency for {label}")
    reset = _frequency_hz(frequency_ghz, f"g0e1 frequency for {label}")
    ge_low, ge_high = sorted((ge, ef))
    reset_low, reset_high = reset - sweep_half_width_hz, reset + sweep_half_width_hz
    lower, upper = min(ge_low, reset_low), max(ge_high, reset_high)
    if reset_low <= 0 or not math.isfinite(reset_high):
        raise ValueError(f"Invalid g0e1 sweep range for {label}.")
    # Mixer outputs lie on an LO-shifted NCO grid. Enumerate both grids before
    # evaluating the actual coarse frequency returned by MixingUtil.
    grid = math.gcd(LO_STEP_HZ, NCO_STEP_HZ)
    first = math.floor((upper - _MAX_IF_OFFSET_HZ) / grid)
    last = math.ceil((lower + _MAX_IF_OFFSET_HZ) / grid)
    best_score = (-1, -math.inf, -math.inf)
    best: ControlMixingConfig | None = None
    seen: set[tuple[int | None, int]] = set()
    for index in range(first, last + 1):
        lo, cnco, coarse = MixingUtil.calc_lo_cnco(
            index * grid, CNCO_CENTER_CTRL_HZ, port.sideband
        )
        if (lo, cnco) in seen or max(
            upper - coarse, coarse - lower
        ) > _MAX_IF_OFFSET_HZ:
            continue
        seen.add((lo, cnco))
        gate = _center_for_required_frequencies(coarse, ge_low, ge_high)
        pump = _center_for_required_frequencies(coarse, reset_low, reset_high)
        if gate is None or pump is None:
            continue
        cr_center, cr_labels, cr_margin = _center_for_cr(coarse, candidates)
        margins = (gate[1], pump[1], cr_margin)
        if_margin = _MAX_IF_OFFSET_HZ - max(
            max(upper - coarse, coarse - lower),
            max(
                (
                    abs(c["frequency"] - coarse)
                    for c in candidates
                    if c["label"] in cr_labels
                ),
                default=0.0,
            ),
        )
        score = (len(cr_labels), min(if_margin, *margins), sum(margins))
        if score <= best_score:
            continue
        best_score = score
        gate_fnco, _ = MixingUtil.calc_fnco(gate[0], port.sideband, lo, cnco)
        reset_fnco, _ = MixingUtil.calc_fnco(pump[0], port.sideband, lo, cnco)
        best = {
            "lo": lo,
            "cnco": cnco,
            "channels": {
                0: {"fnco": gate_fnco, "targets": [label, f"{label}-ef"]},
                port.n_channels - 1: {"fnco": reset_fnco, "targets": [f"{label}-g0e1"]},
            },
        }
        if port.n_channels == 3:
            cr_fnco, _ = MixingUtil.calc_fnco(cr_center, port.sideband, lo, cnco)
            best["channels"][1] = {
                "fnco": cr_fnco,
                "targets": [f"{label}-CR", *cr_labels] if cr_labels else [],
            }
    if best is None:
        raise ValueError(
            f"{label} ({port.box_id}:{port.number}): GE, EF and the g0e1 sweep "
            f"[{reset_low / 1e9:g}, {reset_high / 1e9:g}] GHz do not fit the QuEL-1 bandwidth."
        )
    return best


def _frequency_hz(value: float, name: str) -> float:
    """Convert a positive finite carrier frequency from GHz to Hz."""
    hz = value * 1e9
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError(f"{name} must be a finite positive frequency in GHz.")
    return hz


def _center_for_required_frequencies(
    coarse: int, lower: float, upper: float
) -> tuple[int, float] | None:
    """Choose the quantized RF center with the greatest AWG margin."""
    first = math.ceil(max(-FNCO_MAX_HZ, upper - AWG_MAX_HZ - coarse) / NCO_STEP_HZ)
    last = math.floor(min(FNCO_MAX_HZ, lower + AWG_MAX_HZ - coarse) / NCO_STEP_HZ)
    if first > last:
        return None
    ideal = round(((lower + upper) / 2 - coarse) / NCO_STEP_HZ)
    center = coarse + min(max(ideal, first), last) * NCO_STEP_HZ
    margin = AWG_MAX_HZ - max(abs(lower - center), abs(upper - center))
    return (center, margin) if margin > 0 else None


def _center_for_cr(
    coarse: int, candidates: Sequence[CrTargetConfig]
) -> tuple[int, list[str], float]:
    """Cover the most CR directions, then prefer greater AWG margin."""
    eligible = [
        c for c in candidates if abs(c["frequency"] - coarse) <= _MAX_IF_OFFSET_HZ
    ]
    if not eligible:
        return coarse, [], float(AWG_MAX_HZ)
    best_center, best_labels, best_margin = coarse, [], float(AWG_MAX_HZ)
    best_score = (0, -math.inf, -math.inf)
    for index in range(-FNCO_MAX_HZ // NCO_STEP_HZ, FNCO_MAX_HZ // NCO_STEP_HZ + 1):
        center = coarse + index * NCO_STEP_HZ
        covered = [c for c in eligible if abs(c["frequency"] - center) < AWG_MAX_HZ]
        if not covered:
            continue
        margin = AWG_MAX_HZ - max(abs(c["frequency"] - center) for c in covered)
        if_margin = _MAX_IF_OFFSET_HZ - max(
            abs(c["frequency"] - coarse) for c in covered
        )
        score = (len(covered), min(margin, if_margin), margin)
        if score > best_score:
            best_score = score
            best_center, best_labels, best_margin = (
                center,
                [c["label"] for c in covered],
                margin,
            )
    return best_center, best_labels, best_margin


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
