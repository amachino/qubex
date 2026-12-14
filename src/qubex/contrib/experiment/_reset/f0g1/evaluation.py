"""Measure GEF populations as a function of f0g1 drive duration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from qubex.contrib.experiment._reset.evaluation import (
    _drive_durations,
    _evaluate_reset,
    _evaluation_calibration,
    _resolve_evaluation_options,
)
from qubex.contrib.experiment._reset.quel3 import _prepare_reset_targets
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    _DEFAULT_N_SHOTS,
    GefPopulationCalibration,
)
from qubex.experiment import Experiment
from qubex.experiment.models.result import Result

from .pulses import (
    _build_reset_schedule,
    _load_configured_reset,
    _preparations,
    _validate_diagnostic_carriers,
)


def evaluate_f0g1_reset(
    exp: Experiment,
    target: str,
    *,
    path: Path | str | None = None,
    max_drive_duration_ns: float | None = None,
    calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    final_n_shots: int | None = None,
    final_n_bootstrap: int = 0,
    shot_interval: float | None = None,
    measure_reference: bool = False,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> Result:
    """
    Evaluate a saved f0g1 reset from each of the GEF preparation states.

    Parameters
    ----------
    exp : Experiment
        Connected and configured QuEL-3 experiment with calibrated GE/EF pi pulses.
    target : str
        Active qubit label.
    path : Path | str | None, optional
        Saved reset settings. Defaults to `.calibration/<system_id>/f0g1_reset.yaml`.
    max_drive_duration_ns : float | None, optional
        Last drive duration on the sampling grid. Defaults to the saved drive duration.
    calibration : Mapping[str, GefPopulationCalibration] | None, optional
        Reusable GEF calibration keyed by qubit. When omitted, calibrate once.
        A reused calibration must include raw IQ shots when bootstrapping.
    n_shots : int, optional
        Shots per GEF measurement configuration at zero and intermediate times.
    calibration_n_shots : int, optional
        Shots per GEF calibration configuration when acquiring a new calibration.
    final_n_shots : int | None, optional
        Shots per GEF configuration at the endpoint, including the optional reference.
        Defaults to four times `n_shots`.
    final_n_bootstrap : int, optional
        Resamples for endpoint confidence intervals, including calibration shot noise.
        Defaults to zero. Includes the drive-off control when requested.
    shot_interval : float | None, optional
        Shot interval in ns. Defaults to the configured measurement interval.
    measure_reference : bool, optional
        Acquire a drive-off control with the endpoint timing for each preparation.
    enable_tqdm : bool, optional
        Whether to show GEF acquisition progress.
    plot : bool, optional
        Whether to display the population sweep and final population heatmap.

    Returns
    -------
    Result
        Population trajectories indexed by duration, prepared state, and measured
        state, with both state axes ordered g/e/f. Endpoint population and
        residual-excitation summaries include analytic standard errors. The
        result also holds the saved YAML parameters, reusable GEF calibration,
        requested controls, and a figure with a linear duration axis including
        the dwell-free zero point.
        `get_figure("final_populations")` returns the endpoint heatmap.
        When requested, `data["off_reference"]` contains the drive-off populations
        and their standard errors, ordered by prepared state and measured state.
        It also contains bootstrap results when `final_n_bootstrap` is positive.

    Notes
    -----
    This function may deploy missing reset aliases. The GEF acquisition uses
    the explicitly constructed pulses under a local `use_reset("off")` scope.
    Temporary frequency overrides on the reset, GE, EF, or readout channels
    raise an error.
    Analytic errors treat the GEF calibration as fixed.
    """
    options = _resolve_evaluation_options(
        exp,
        calibration=calibration,
        n_shots=n_shots,
        calibration_n_shots=calibration_n_shots,
        final_n_shots=final_n_shots,
        final_n_bootstrap=final_n_bootstrap,
        shot_interval=shot_interval,
        measure_reference=measure_reference,
        enable_tqdm=enable_tqdm,
        plot=plot,
    )
    backend, parameters = _load_configured_reset(exp, target, path)
    _validate_diagnostic_carriers(
        exp, [target], extra_channels=(f"{target}-f0g1", f"{target}-ef-reset")
    )
    calibration = _evaluation_calibration(
        target, calibration, options.final_n_bootstrap
    )

    sampling_period = exp.ctx.measurement.sampling_period
    durations = _drive_durations(
        parameters.ramp_duration_ns,
        parameters.drive_duration_ns
        if max_drive_duration_ns is None
        else max_drive_duration_ns,
        sampling_period,
    )
    preparations = _preparations(exp, target)
    resets = [
        _build_reset_schedule(
            target, parameters, sampling_period, drive_duration_ns=float(duration)
        )
        for duration in durations[1:]
    ]

    _prepare_reset_targets(exp, backend, target, resets[-1].get_frequencies())
    return _evaluate_reset(
        exp,
        target,
        reset_name="f0g1",
        durations=durations,
        preparations=preparations,
        resets=resets,
        parameters=parameters.model_dump(),
        calibration=calibration,
        options=options,
    )
