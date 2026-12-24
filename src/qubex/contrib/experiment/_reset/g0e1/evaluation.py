"""Measure GEF populations as a function of g0e1 drive duration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from qxpulse import PulseArray, PulseChannel, PulseSchedule

from qubex.contrib.experiment._reset.evaluation import (
    _DEFAULT_FINAL_EVALUATION_SHOTS,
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
    drive_duration: float | None = None,
    sweep_duration: bool = False,
    n_shots: int = _DEFAULT_FINAL_EVALUATION_SHOTS,
    sweep_n_shots: int = _DEFAULT_N_SHOTS,
    gef_calibration: Mapping[str, GefPopulationCalibration] | None = None,
    gef_calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    final_n_bootstrap: int = 0,
    shot_interval: float | None = None,
    measure_off_reference: bool = False,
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
    drive_duration : float or None
        Drive duration in ns, including both ramps. Defaults to the saved
        drive duration. When sweeping, this is the endpoint.
    sweep_duration : bool
        Also measure zero and intermediate drive durations. Defaults to False.
    n_shots : int
        Shots per GEF configuration at the endpoint and optional off reference.
        Defaults to 16384.
    sweep_n_shots : int
        Shots per GEF configuration at zero and intermediate sweep points.
        Defaults to 4096.
    gef_calibration : Mapping[str, GefPopulationCalibration] or None
        Reusable GEF population estimation calibration keyed by qubit.
        Defaults to None, which acquires a calibration. Reuse with bootstrapping
        requires raw calibration IQ shots.
    gef_calibration_n_shots : int
        Shots per GEF calibration configuration when acquiring a new calibration.
        Defaults to 8192.
    final_n_bootstrap : int
        Resamples for endpoint and optional reference confidence intervals.
        Defaults to zero.
    shot_interval : float or None
        Shot interval in ns. Defaults to the configured measurement interval.
    measure_off_reference : bool
        Acquire a drive-off reference with the endpoint timing and both
        the g0e1 drive and final GE inversion idle. Defaults to False.
    enable_tqdm : bool
        Show GEF acquisition progress. Defaults to True.
    plot : bool
        Show the final population heatmap and any requested sweep. Defaults to True.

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
        `data["measurement_options"]` records the acquisition settings.
        Its `sweep_n_shots` is None when the duration sweep is omitted.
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
        gef_calibration=gef_calibration,
        n_shots=n_shots,
        sweep_n_shots=sweep_n_shots,
        gef_calibration_n_shots=gef_calibration_n_shots,
        final_n_bootstrap=final_n_bootstrap,
        shot_interval=shot_interval,
        sweep_duration=sweep_duration,
        measure_off_reference=measure_off_reference,
        enable_tqdm=enable_tqdm,
        plot=plot,
    )
    backend, ge, reset_label = _configured_reset_target(exp, target)
    ef_label = _validate_gef_carriers(exp, target)
    calibration = _evaluation_calibration(
        target, gef_calibration, options.final_n_bootstrap
    )

    parameters = _load_reset_parameters(exp.config_loader.system_id, target, path)
    measurement = exp.measurement
    period = measurement.sampling_period
    durations = _drive_durations(
        parameters.ramp_duration_ns,
        parameters.drive_duration_ns if drive_duration is None else drive_duration,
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
