"""Shared file handling for saved reset parameters."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import yaml

from qubex.experiment.experiment_constants import CALIBRATION_DIR

_RESET_FILE_LOCK = Lock()


def _reset_file_path(system_id: str, filename: str, path: Path | str | None) -> Path:
    """Resolve the default path or an explicit reset calibration file."""
    if path is not None:
        return Path(path)
    return Path(CALIBRATION_DIR) / system_id / filename


def _validate_timestamp(value: str) -> str:
    """Require a calibration timestamp with an explicit timezone."""
    # Python 3.10 requires the numeric offset form of UTC.
    timestamp = value[:-1] + "+00:00" if value.endswith("Z") else value
    if datetime.fromisoformat(timestamp).utcoffset() is None:
        raise ValueError("calibrated_at must include a timezone.")
    return value


def _update_reset_file(
    destination: Path, update: Callable[[], dict[str, object]]
) -> None:
    """Build a YAML document under a lock and publish it with atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _RESET_FILE_LOCK, ExitStack() as scope:
        if os.name == "posix":
            import fcntl

            # Serialize read/merge/replace across processes without a lock file.
            directory = os.open(destination.parent, os.O_RDONLY)
            scope.callback(os.close, directory)
            fcntl.flock(directory, fcntl.LOCK_EX)
        document = update()
        try:
            mode = stat.S_IMODE(destination.stat().st_mode)
        except FileNotFoundError:
            mode = None
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                yaml.safe_dump(document, stream, sort_keys=False)
            if mode is not None:
                temporary.chmod(mode)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
