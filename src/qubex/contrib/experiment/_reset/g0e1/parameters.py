"""Read and save the g0e1 reset calibration format."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, field_validator

from qubex.contrib.experiment._reset.storage import (
    _reset_file_path,
    _update_reset_file,
    _validate_timestamp,
)


def _reset_path(system_id: str, path: Path | str | None) -> Path:
    """Resolve the local reset calibration file."""
    return _reset_file_path(system_id, "g0e1_reset.yaml", path)


class _ResetParameters(BaseModel):
    """Saved drive and timing for one g0e1 reset."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    g0e1_frequency_ghz: PositiveFloat
    g0e1_amplitude: float = Field(gt=0, le=1)
    drive_duration_ns: PositiveFloat
    ramp_duration_ns: PositiveFloat
    wait_duration_ns: float = Field(ge=0)
    calibrated_at: str

    @field_validator("calibrated_at")
    @classmethod
    def _validate_calibrated_at(cls, value: str) -> str:
        """Require a calibration timestamp with an explicit timezone."""
        return _validate_timestamp(value)


def _frequency_hz(value: float, name: str) -> float:
    """Convert a positive finite carrier frequency from GHz to Hz."""
    hz = value * 1e9
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError(f"{name} must be a finite positive frequency in GHz.")
    return hz


def _read_reset_file(path: Path, system_id: str) -> dict[str, Any]:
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
        data = _read_reset_file(path, system_id)["data"]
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


def _load_reset_parameters(
    system_id: str, target: str, path: Path | str | None
) -> _ResetParameters:
    """Read and validate the saved reset settings for one qubit."""
    source = _reset_path(system_id, path)
    data = _read_reset_file(source, system_id)["data"]
    if target not in data:
        raise ValueError(f"No g0e1 reset settings for {target!r} in {source}.")
    try:
        parameters = _ResetParameters.model_validate(data[target])
        _frequency_hz(parameters.g0e1_frequency_ghz, "g0e1 frequency")
    except ValueError as exc:
        raise ValueError(
            f"Invalid g0e1 reset settings for {target!r} in {source}: {exc}"
        ) from exc
    return parameters


def _load_or_create_reset_file(path: Path, system_id: str) -> dict[str, Any]:
    """Allow a new destination while validating any existing reset document."""
    try:
        return _read_reset_file(path, system_id)
    except FileNotFoundError:
        return {"schema_version": 1, "system_id": system_id, "data": {}}


def _save_reset_calibration(
    destination: Path, system_id: str, target: str, parameters: _ResetParameters
) -> dict[str, object]:
    """Merge one qubit into the calibration file and return its saved settings."""
    entry = parameters.model_dump()

    def update() -> dict[str, object]:
        document = _load_or_create_reset_file(destination, system_id)
        document["data"][target] = entry
        return document

    _update_reset_file(destination, update)
    return entry
