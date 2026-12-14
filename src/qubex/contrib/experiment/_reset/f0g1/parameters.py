"""Read and save the f0g1 reset calibration format."""

from __future__ import annotations

import math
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
from typing_extensions import Self

from qubex.contrib.experiment._reset.storage import (
    _reset_file_path,
    _update_reset_file,
    _validate_timestamp,
)


def _reset_path(system_id: str, path: Path | str | None) -> Path:
    """Resolve the local reset calibration file."""
    return _reset_file_path(system_id, "f0g1_reset.yaml", path)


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
        return _validate_timestamp(value)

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


def _load_reset_parameters(
    system_id: str, target: str, path: Path | str | None
) -> _ResetParameters:
    """Read the saved settings for one qubit."""
    source = _reset_path(system_id, path)
    document = _read_reset_file(source, system_id)
    if target not in document.data:
        raise ValueError(f"No f0g1 reset settings for {target!r} in {source}.")
    return document.data[target]


def _load_or_create_reset_file(destination: Path, system_id: str) -> _ResetFile:
    """Allow a new output file while validating the identity of existing data."""
    try:
        return _read_reset_file(destination, system_id)
    except FileNotFoundError:
        return _ResetFile(schema_version=1, system_id=system_id, data={})


def _save_reset_calibration(
    destination: Path, system_id: str, target: str, parameters: _ResetParameters
) -> dict[str, object]:
    """Merge one qubit into the calibration file and return its saved settings."""

    def update() -> dict[str, object]:
        document = _load_or_create_reset_file(destination, system_id)
        document.data[target] = parameters
        return document.model_dump()

    _update_reset_file(destination, update)
    return parameters.model_dump()
