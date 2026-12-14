"""Restore a calibrated two-tone reset in a configured QuEL-3 session."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    field_validator,
    model_validator,
)
from qxpulse import PulseSchedule
from typing_extensions import Self

from qubex.backend.quel3 import Quel3BackendController
from qubex.contrib.experiment._reset.support import (
    _build_drive_block,
    _grid_duration,
    _prepare_reset_targets,
    _ResetTone,
)
from qubex.experiment import Experiment
from qubex.experiment.experiment_constants import CALIBRATION_DIR


class _ResetParameters(BaseModel):
    """One saved two-tone reset setting."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    f0g1_amplitude: PositiveFloat
    f0g1_frequency_ghz: PositiveFloat
    ef_reset_amplitude: PositiveFloat
    ef_reset_frequency_ghz: PositiveFloat
    drive_duration_ns: PositiveFloat
    ramp_duration_ns: PositiveFloat
    wait_duration_ns: float = Field(ge=0)
    calibrated_at: str

    @field_validator("calibrated_at")
    @classmethod
    def _validate_calibrated_at(cls, value: str) -> str:
        """Require a timestamp with an explicit timezone."""
        # Python 3.10 requires the numeric offset form of UTC.
        timestamp = value[:-1] + "+00:00" if value.endswith("Z") else value
        if datetime.fromisoformat(timestamp).utcoffset() is None:
            raise ValueError("calibrated_at must include a timezone.")
        return value

    @model_validator(mode="after")
    def _validate_pulse(self) -> Self:
        """Check the amplitude budget, ramp lengths, and frequencies."""
        if self.f0g1_amplitude + self.ef_reset_amplitude > 1.0:
            raise ValueError("f0g1_amplitude + ef_reset_amplitude must be at most 1.")
        if self.drive_duration_ns < 2 * self.ramp_duration_ns:
            raise ValueError(
                "drive_duration_ns must cover two ramp_duration_ns intervals."
            )
        if not all(
            math.isfinite(frequency * 1e9)
            for frequency in (self.f0g1_frequency_ghz, self.ef_reset_frequency_ghz)
        ):
            raise ValueError("Reset frequencies must be finite when converted to Hz.")
        return self


class _ResetFile(BaseModel):
    """Versioned collection of reset settings for a single system."""

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: int = Field(ge=1, le=1)
    system_id: str
    data: dict[str, _ResetParameters]


def _read_reset_file(path: Path, system_id: str) -> _ResetFile:
    """Load and validate the saved entries for this system."""
    try:
        document = _ResetFile.model_validate(
            yaml.safe_load(path.read_text(encoding="utf-8"))
        )
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid f0g1 reset settings in {path}: {exc}") from exc
    if document.system_id != system_id:
        raise ValueError(
            f"f0g1 reset system_id in {path} is {document.system_id!r}, expected {system_id!r}."
        )
    return document


def _load_reset_parameters(path: Path, system_id: str, target: str) -> _ResetParameters:
    """Read the saved settings for one qubit."""
    document = _read_reset_file(path, system_id)
    if target not in document.data:
        raise ValueError(f"No f0g1 reset settings for {target!r} in {path}.")
    return document.data[target]


def _build_reset_schedule(
    target: str,
    parameters: _ResetParameters,
    sampling_period: float,
    *,
    drive_duration_ns: float | None = None,
) -> PulseSchedule:
    """Build two simultaneous flat-top drives followed by their common wait."""
    drive = _grid_duration(
        "drive_duration_ns",
        parameters.drive_duration_ns
        if drive_duration_ns is None
        else drive_duration_ns,
        sampling_period,
    )
    ramp = _grid_duration(
        "ramp_duration_ns", parameters.ramp_duration_ns, sampling_period
    )
    wait = _grid_duration(
        "wait_duration_ns", parameters.wait_duration_ns, sampling_period
    )
    if ramp == 0:
        raise ValueError("ramp_duration_ns must span at least one sample.")
    if drive < 2 * ramp:
        raise ValueError("drive_duration_ns must cover two ramp_duration_ns intervals.")
    return _build_drive_block(
        (
            _ResetTone(
                f"{target}-f0g1",
                parameters.f0g1_frequency_ghz,
                parameters.f0g1_amplitude,
            ),
            _ResetTone(
                f"{target}-ef-reset",
                parameters.ef_reset_frequency_ghz,
                parameters.ef_reset_amplitude,
            ),
        ),
        drive=drive,
        ramp=ramp,
        wait=wait,
        sampling_period=sampling_period,
    )


def _configured_backend(exp: Experiment, target: str) -> Quel3BackendController:
    """Require a connected QuEL-3 session and an active control target."""
    backend = exp.backend_controller
    if not isinstance(backend, Quel3BackendController):
        raise TypeError("f0g1 reset requires a QuEL-3 backend.")
    if not exp.is_connected():
        raise RuntimeError(
            "Connect and configure the QuEL-3 experiment before preparing f0g1 reset."
        )
    if target not in exp.qubit_labels or target not in exp.targets:
        raise ValueError(f"No configured control target for qubit {target!r}.")
    return backend


def _validate_diagnostic_carriers(
    exp: Experiment, targets: Sequence[str], *, extra_channels: Sequence[str] = ()
) -> None:
    """Protect calibrated state preparation, gates, and readout during acquisition."""
    overrides = exp.ctx.frequency_overrides
    if not overrides:
        return

    calibrated_channels = set(extra_channels)
    for target in targets:
        calibrated_channels.update(
            (
                exp.ctx.resolve_ge_label(target),
                exp.ctx.resolve_ef_label(target),
                exp.ctx.resolve_read_label(target),
            )
        )
    conflicts = sorted(calibrated_channels.intersection(overrides))
    if conflicts:
        raise ValueError(
            "f0g1 reset acquisition requires calibrated carriers. "
            f"Remove temporary frequency overrides for {', '.join(conflicts)}."
        )


def _reset_path(exp: Experiment, path: Path | str | None) -> Path:
    """Resolve the local reset calibration path."""
    return (
        Path(path)
        if path is not None
        else Path(CALIBRATION_DIR) / exp.config_loader.system_id / "f0g1_reset.yaml"
    )


def _load_configured_reset(
    exp: Experiment, target: str, path: Path | str | None
) -> tuple[Quel3BackendController, _ResetParameters]:
    """Resolve the backend and saved settings for an active QuEL-3 target."""
    backend = _configured_backend(exp, target)
    return backend, _load_reset_parameters(
        _reset_path(exp, path), exp.config_loader.system_id, target
    )


def _preparations(exp: Experiment, target: str) -> dict[str, PulseSchedule]:
    """Prepare g, e, and f with the calibrated GE and EF pi pulses."""
    ge = exp.ctx.resolve_ge_label(target)
    ef = exp.ctx.resolve_ef_label(target)
    ground = PulseSchedule([ge, ef])
    with ground.copy() as excited:
        excited.add(ge, exp.pulse.x180(ge))
    with excited.copy() as second_excited:
        second_excited.add(ef, exp.pulse.x180(ef))
    return {"g": ground, "e": excited, "f": second_excited}


def prepare_f0g1_reset(
    exp: Experiment, target: str, *, path: Path | str | None = None
) -> PulseSchedule:
    """
    Prepare a saved f0g1 reset on the target's QuEL-3 control port.

    Parameters
    ----------
    exp : Experiment
        Connected QuEL-3 experiment after `configure()`.
    target : str
        Active qubit label in the experiment and the saved settings.
    path : Path | str | None, optional
        Path to a version 1 `f0g1_reset.yaml` file. Defaults to
        `.calibration/<system_id>/f0g1_reset.yaml` in the working directory.

    Returns
    -------
    PulseSchedule
        Two tones at the saved frequencies, followed by the saved wait.

    Notes
    -----
    Missing reset aliases are deployed on the qubit control port through
    `register_custom_target()`. For automatic shot insertion, pass the returned
    schedule to `exp.register_reset_schedule(target, schedule)`.
    """
    backend, parameters = _load_configured_reset(exp, target, path)
    schedule = _build_reset_schedule(
        target, parameters, exp.ctx.measurement.sampling_period
    )
    _prepare_reset_targets(exp, backend, target, schedule.get_frequencies())
    return schedule
