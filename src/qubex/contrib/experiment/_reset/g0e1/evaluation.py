"""Measure GEF populations as a function of g0e1 drive duration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from qxpulse import PulseArray, PulseChannel, PulseSchedule

from qubex.contrib.experiment._reset.evaluation import (
    _drive_durations,
    _evaluate_reset,
    _evaluation_calibration,
    _resolve_evaluation_options,
)
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    _DEFAULT_N_SHOTS,
    GefPopulationCalibration,
)
from qubex.experiment import Experiment
from qubex.experiment.models.result import Result

from .parameters import _load_reset_parameters
from .pulses import (
    _build_reset_schedule,
    _calibrated_reset_tone,
    _configured_reset_target,
    _ge_pi_pulse,
    _prepare_reset_target,
    _validate_gef_carriers,
)


def evaluate_g0e1_reset(
    exp: Experiment,
    target: str,
    *,
    path: Path | str | None = None,
    max_drive_duration_ns: float | None = None,
    sweep_duration: bool = False,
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
    Evaluate a saved g0e1 reset from initial g and e states at the final duration.

    Parameters
    ----------
    exp : Experiment
        Connected experiment after `configure_g0e1_reset()` on QuEL-1 or
        `configure()` on QuEL-3, with calibrated GE and EF pi pulses.
    target : str
        Active qubit label.
    path : Path | str | None, optional
        Saved reset settings. Defaults to `.calibration/<system_id>/g0e1_reset.yaml`.
    max_drive_duration_ns : float | None, optional
        Drive duration to evaluate on the sampling grid. Defaults to the saved
        drive duration. With a sweep, this is its endpoint.
    sweep_duration : bool, optional
        Also measure zero and intermediate drive durations. Defaults to false.
    calibration : Mapping[str, GefPopulationCalibration] | None, optional
        Reusable GEF calibration keyed by qubit. When omitted, calibrate once.
        A reused calibration must include raw IQ shots when bootstrapping.
    n_shots : int, optional
        Shots per GEF configuration at zero and intermediate times.
    calibration_n_shots : int, optional
        Shots per GEF calibration configuration when acquiring a new calibration.
    final_n_shots : int | None, optional
        Shots per endpoint and optional reference configuration. Defaults to four
        times `n_shots`.
    final_n_bootstrap : int, optional
        Resamples for endpoint and optional reference confidence intervals.
        Defaults to zero.
    shot_interval : float | None, optional
        Shot interval in ns. Defaults to the configured measurement interval.
    measure_reference : bool, optional
        Measure a reference with the endpoint timing and both the g0e1 drive and
        the final GE inversion idle.
    enable_tqdm : bool, optional
        Whether to show GEF acquisition progress.
    plot : bool, optional
        Whether to show the final population heatmap and any requested sweep.

    Returns
    -------
    Result
        Populations indexed by drive duration, prepared state (`g`, `e`), and
        measured state (`g`, `e`, `f`). The duration axis contains only the
        endpoint by default. The result includes endpoint standard errors,
        residual excitation, and reusable GEF calibration. The primary figure
        is the endpoint heatmap by default. A sweep makes the duration plot the
        primary figure and includes a zero-duration measurement immediately
        after state preparation.
        `get_figure("final_populations")` returns the endpoint heatmap.
        When requested, `data["off_reference"]` contains the drive-off populations
        and their standard errors, ordered by prepared state and measured state.
        It also contains bootstrap results when `final_n_bootstrap` is positive.

    Notes
    -----
    QuEL-3 may deploy the reset alias. Acquisition uses explicit reset pulses
    under a local `use_reset("off")` scope. Temporary frequency overrides on the
    g0e1, GE, EF, or readout channels raise an error. Analytic errors treat the
    GEF calibration as fixed.
    """
    options = _resolve_evaluation_options(
        exp,
        calibration=calibration,
        n_shots=n_shots,
        calibration_n_shots=calibration_n_shots,
        final_n_shots=final_n_shots,
        final_n_bootstrap=final_n_bootstrap,
        shot_interval=shot_interval,
        sweep_duration=sweep_duration,
        measure_reference=measure_reference,
        enable_tqdm=enable_tqdm,
        plot=plot,
    )
    backend, ge, reset_label = _configured_reset_target(exp, target)
    ef_label = _validate_gef_carriers(exp, target)
    calibration = _evaluation_calibration(
        target, calibration, options.final_n_bootstrap
    )

    parameters = _load_reset_parameters(exp.config_loader.system_id, target, path)
    measurement = exp.measurement
    period = measurement.sampling_period
    durations = _drive_durations(
        parameters.ramp_duration_ns,
        parameters.drive_duration_ns
        if max_drive_duration_ns is None
        else max_drive_duration_ns,
        period,
        sweep_duration=options.sweep_duration,
    )
    pi = _ge_pi_pulse(exp, ge.label)
    word_length = measurement.constraint_profile.word_length_samples
    tone = _calibrated_reset_tone(
        exp,
        backend,
        reset_label,
        parameters.g0e1_frequency_ghz,
        parameters.g0e1_amplitude,
        period,
    )
    resets = [
        _build_reset_schedule(
            ge.label,
            tone,
            parameters,
            pi,
            period,
            word_length=word_length,
            drive_duration_ns=float(duration),
        )
        for duration in durations
        if duration > 0
    ]
    ground = PulseSchedule(
        [PulseChannel(ge.label, sequence=PulseArray(sampling_period=period))]
    )
    with ground.copy() as excited:
        excited.add(ge.label, pi)

    # Check the EF analyzer pulse before preparing a missing QuEL-3 alias.
    exp.pulse.x180(ef_label)
    _prepare_reset_target(exp, backend, ge, reset_label, parameters.g0e1_frequency_ghz)
    return _evaluate_reset(
        exp,
        target,
        reset_name="g0e1",
        durations=durations,
        preparations={"g": ground, "e": excited},
        resets=resets,
        parameters=parameters.model_dump(),
        drive_amplitudes=(("g0e1", tone.amplitude),),
        calibration=calibration,
        options=options,
    )
