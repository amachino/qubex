"""Tests for saturation-onset readout amplitude optimization."""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from qubex.experiment.services.characterization_service import (
    _find_saturation_onset_index,
    _moving_average,
)


class TestMovingAverage:
    """Tests for the private moving-average helper."""

    def test_smooths_with_edge_replication(self) -> None:
        """Smoothing preserves length and replicates edge values."""
        # Arrange
        y = np.array([0.0, 1.0, 0.0, 2.0, 0.0])

        # Act
        smoothed = _moving_average(y, window=3)

        # Assert
        assert smoothed.shape == y.shape
        assert_allclose(smoothed[0], (0.0 + 0.0 + 1.0) / 3, rtol=1e-12)


class TestFindSaturationOnsetIndex:
    """Regression tests for the saturation-onset detector."""

    def test_ignores_high_amplitude_spike(self) -> None:
        """A high-amplitude spike does not shift the detected onset upward."""
        # Arrange
        rng = np.random.default_rng(42)
        amplitudes = np.linspace(0.0, 0.30, 31)
        true_fid = 0.98 * (1.0 - np.exp(-amplitudes / 0.06))
        noisy = true_fid + rng.normal(0.0, 0.005, size=amplitudes.size)
        noisy[-1] += 0.015  # +3σ spike at the final point

        # Act
        onset_idx = _find_saturation_onset_index(amplitudes, noisy)

        # Assert
        assert 0.10 <= amplitudes[onset_idx] <= 0.25
