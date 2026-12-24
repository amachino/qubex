"""Exercise the staged f0g1 calibration with synthetic population measurements."""

import os
import stat
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import plotly.graph_objects as go
import pytest
import yaml
from qxpulse import Arbitrary, Waveform

from qubex import contrib
from qubex.backend.quel3 import Quel3BackendController
from qubex.backend.quel3.models import InstrumentConfiguration, InstrumentSpec
from qubex.contrib.experiment._reset import calibration as acquisition
from qubex.contrib.experiment._reset.f0g1 import calibration as module
from qubex.contrib.experiment.f0g1_reset import (
    calibrate_f0g1_drive,
    calibrate_f0g1_reset,
    prepare_f0g1_reset,
)
from qubex.contrib.experiment.gef_population_estimation import GefPopulationCalibration
from qubex.experiment.models.result import Result


@pytest.fixture
def session(monkeypatch):
    """Monitor real schedule construction, scoped reset, and fake GEF acquisition."""
    target = "Q064"
    f0g1, ef = f"{target}-f0g1", f"{target}-ef-reset"
    ge_label, ef_label, read_label = target, f"{target}-ef", f"R{target}"
    period = 0.4
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", period)
    port = SimpleNamespace(box_id="quel3-test", number=16)
    targets = {
        ge_label: SimpleNamespace(frequency=4.0, channel=SimpleNamespace(port=port)),
        ef_label: SimpleNamespace(frequency=3.8),
        read_label: SimpleNamespace(frequency=6.15),
    }
    instruments = {}
    backend = object.__new__(Quel3BackendController)
    monkeypatch.setattr(
        backend,
        "get_instrument_configuration",
        lambda: InstrumentConfiguration(instruments=tuple(instruments.values())),
    )
    calibration = {
        target: GefPopulationCalibration(target, np.zeros((3, 5)), {}, {}, 16.0)
    }
    state = SimpleNamespace(
        batches=[],
        no_ef_peak=False,
        f0g1_tau=480,
        f0g1_decay_ground=None,
        f0g1_fine_ground=None,
        maximum_rabi_ghz=0.5,
        ef_coarse_center=3.7890,
        ef_fine_ground=None,
    )
    monkeypatch.setattr(
        Quel3BackendController,
        "instrument_sampling_periods_fs",
        property(lambda _: dict.fromkeys(instruments, round(period * 1e6))),
    )

    def register_custom_target(*, label, frequency, box_id, port_number, **kwargs):
        instruments[label] = InstrumentSpec(
            alias=label,
            port_id=f"{box_id}:tx_p{port_number:02d}",
            role="TRANSMITTER",
            frequency_range_min_hz=(frequency - 0.1) * 1e9,
            frequency_range_max_hz=(frequency + 0.1) * 1e9,
        )
        targets[label] = SimpleNamespace(
            qubit=kwargs["qubit_label"],
            type=kwargs["target_type"],
            channel=SimpleNamespace(port=port),
        )

    exp = SimpleNamespace(
        backend_controller=backend,
        config_loader=SimpleNamespace(system_id="144Qv3-quel3"),
        experiment_system=SimpleNamespace(gen_targets=targets),
        targets=targets,
        qubit_labels=[target],
        is_connected=lambda: True,
        ctx=SimpleNamespace(
            measurement=SimpleNamespace(sampling_period=period),
            experiment_system=SimpleNamespace(measurement_defaults=None),
            frequency_overrides={},
            resolve_ge_label=lambda _: ge_label,
            resolve_ef_label=lambda _: ef_label,
            resolve_read_label=lambda _: read_label,
        ),
        pulse=SimpleNamespace(x180=lambda _: Arbitrary(np.full(20, 0.15))),
        register_custom_target=register_custom_target,
        calc_control_amplitude=lambda _, rabi_rate: rabi_rate / state.maximum_rabi_ghz,
        policy="required",
    )

    @contextmanager
    def use_reset(policy):
        previous, exp.policy = exp.policy, policy
        try:
            yield
        finally:
            exp.policy = previous

    def tone(schedule, label):
        ranges = schedule.get_pulse_ranges().get(label, [])
        if not ranges:
            return 0.0, 0.0, 0.0
        samples = schedule.get_sampled_sequence(label)[ranges[0].start : ranges[0].stop]
        # Qubex I/Q modulation convention, using interior nonzero samples.
        offset = -np.angle(samples[2] / samples[1]) / (2 * np.pi * period)
        return (
            schedule.get_frequency(label) + offset,
            len(samples) * period,
            float(np.abs(samples).max()),
        )

    def measure(experiment, *, targets, sequences, progress_label, **options):
        assert experiment is exp
        assert targets == [target]
        assert exp.policy == "off"
        state.batches.append((progress_label, sequences, options))
        fits = {}
        for name, schedule in sequences.items():
            assert schedule.is_valid()
            assert schedule.get_frequency(ef_label) is None
            f, t, _ = tone(schedule, f0g1)
            ef_frequency, ef_duration, _ = tone(schedule, ef)
            if ef_duration:
                coarse = "coarse" in progress_label
                width = 0.009 if coarse else 0.00065
                center = state.ef_coarse_center if coarse else 3.7886
                peak = np.exp(-0.5 * ((ef_frequency - center) / width) ** 2)
                if state.no_ef_peak and not coarse:
                    peak = 0.0
                pg, pe = 0.02 + 0.75 * peak, 0.93 - 0.78 * peak
                if not coarse and state.ef_fine_ground is not None:
                    pg = state.ef_fine_ground(ef_frequency)
                    pe = 0.95 - pg
            else:
                peak = np.exp(-0.5 * ((f - 1.6633) / 0.015) ** 2)
                pg = 0.02 + 0.90 * (1 - np.exp(-t / state.f0g1_tau)) * peak
                if t == 0 and progress_label == "f0g1 decay":
                    pg = 0.12
                if (
                    progress_label == "f0g1 decay"
                    and state.f0g1_decay_ground is not None
                ):
                    pg = state.f0g1_decay_ground[int(name)]
                if progress_label == "f0g1 fine" and state.f0g1_fine_ground is not None:
                    pg = state.f0g1_fine_ground[int(name)]
                pe = 0.02
            fits[name] = {
                target: SimpleNamespace(
                    population=np.array([pg, pe, 1 - pg - pe]),
                    population_standard_error=np.full(3, 0.004),
                )
            }
        return Result(data={"fits": fits, "calibration": calibration})

    def show(*args, **kwargs):
        pytest.fail("plot=False should not display a figure")

    exp.use_reset = use_reset
    monkeypatch.setattr(acquisition, "measure_gef_populations", measure)
    monkeypatch.setattr(go.Figure, "show", show)
    return SimpleNamespace(exp=exp, state=state, instruments=instruments, tone=tone)


@pytest.fixture
def shown_stages(session, monkeypatch):
    """Record each displayed stage and how many sweeps had been acquired."""
    shown = []

    def show(figure):
        [title] = figure.layout.annotations
        stage = title.text.split("<br>", 1)[0]
        shown.append(
            (
                stage,
                len(session.state.batches),
                any(trace.name == "Fit" for trace in figure.data),
            )
        )

    monkeypatch.setattr(go.Figure, "show", show)
    return shown


@pytest.mark.parametrize(
    ("label", "full_reset"),
    [
        (label, full)
        for label in ("Q064", "Q064-ef", "RQ064", "Q064-f0g1")
        for full in (False, True)
    ]
    + [("Q064-ef-reset", True)],
)
def test_calibration_rejects_temporary_carrier_overrides(
    session, tmp_path, label, full_reset
):
    """Temporary carriers stop calibration before alias setup or acquisition."""
    session.exp.ctx.frequency_overrides = {label: 4.2}
    if full_reset:
        calibrate = calibrate_f0g1_reset
        options = {"path": tmp_path / "f0g1_reset.yaml"}
    else:
        calibrate = calibrate_f0g1_drive
        options = {}
    with pytest.raises(ValueError, match=rf"temporary.*{label}"):
        calibrate(session.exp, "Q064", plot=False, **options)
    assert not session.instruments
    assert not session.state.batches


@pytest.mark.parametrize(
    ("options", "reference", "amplitude"),
    [
        ({}, 1.65, 0.95),
        (
            {
                "f0g1_coarse_center_frequency": 1.656,
                "target_ge_equivalent_rabi_frequency": 0.4,
            },
            1.656,
            0.8,
        ),
    ],
    ids=["configured", "explicit-reference-and-rate"],
)
def test_full_calibration_saves_a_reusable_reset(
    session, monkeypatch, tmp_path, options, reference, amplitude
):
    """The two sweeps and decay fit produce one reusable version 1 reset entry."""
    monkeypatch.chdir(tmp_path)
    convert = Mock(wraps=session.exp.calc_control_amplitude)
    monkeypatch.setattr(session.exp, "calc_control_amplitude", convert)
    result = calibrate_f0g1_reset(session.exp, "Q064", plot=False, **options)

    assert result.data["success"] is True
    convert.assert_any_call(
        "Q064", options.get("target_ge_equivalent_rabi_frequency", 1.0)
    )
    assert session.exp.policy == "required"
    batches = session.state.batches
    assert batches[0][2]["calibration"] is None
    assert all(options["calibration"] is not None for _, _, options in batches[1:])
    assert all(options["n_shots"] == 2048 for _, _, options in batches)
    assert batches[0][2]["calibration_n_shots"] == 8192
    assert result.get_figure("ef_frequency").data
    assert result.get_figure("ef_frequency").layout.width == 600
    ef_coarse_title, ef_fine_title = [
        annotation.text
        for annotation in result.get_figure("ef_frequency").layout.annotations
    ]
    for title, stage in ((ef_coarse_title, "coarse"), (ef_fine_title, "reset")):
        assert f"f0g1 amp {amplitude:g}" in title
        assert (
            f"ef-reset amp {result.data['ef_amplitudes'][f'{stage}_applied']:.4g}"
            in title
        )
        assert "Drive 2400 ns" in title
    traces = result.get_figure("f0g1_decay").to_dict()["data"]
    assert len(traces[0]["x"]) == 6
    assert traces[0]["x"][0] == 0
    assert traces[0]["y"][0] == pytest.approx(0.12)
    assert traces[-1]["x"][0] == traces[0]["x"][1]
    path = Path(".calibration/144Qv3-quel3/f0g1_reset.yaml")
    document = yaml.safe_load(path.read_text())
    assert isinstance(document, dict)
    saved = document["data"]["Q064"]
    assert saved["f0g1_amplitude"] == pytest.approx(amplitude)
    assert saved["f0g1_frequency_ghz"] == pytest.approx(1.6633, abs=0.00015)
    assert saved["ef_reset_frequency_ghz"] == pytest.approx(3.7886, abs=0.00006)
    assert saved["ef_reset_amplitude"] == pytest.approx(2 / (4 * np.pi * 480 * 0.5))
    assert saved["drive_duration_ns"] == pytest.approx(9620, abs=0.4)
    assert saved["wait_duration_ns"] == pytest.approx(128)
    drive = result.data["f0g1_calibration"]
    assert drive.sweeps["f0g1_fine"].drive_duration_ns == pytest.approx(350.4)
    assert saved["calibrated_at"].endswith("+00:00")
    reset = prepare_f0g1_reset(session.exp, "Q064")
    assert reset.is_valid()
    assert reset.duration == pytest.approx(saved["drive_duration_ns"] + 128)
    sweeps = {label: sequences for label, sequences, _ in batches}
    f0g1_tone, ef_tone = "Q064-f0g1", "Q064-ef-reset"
    coarse = sweeps["f0g1 coarse"]
    assert all(
        schedule.get_frequency(f0g1_tone) == pytest.approx(reference)
        for schedule in coarse.values()
    )
    assert session.tone(coarse["0"], f0g1_tone)[1:] == pytest.approx((256, amplitude))
    assert session.tone(sweeps["ef coarse"]["0"], ef_tone)[1] == pytest.approx(2400)
    assert session.tone(sweeps["ef fine"]["0"], ef_tone)[1] == pytest.approx(2400)
    ef_fine_spacing = 0.004 / 6
    for stage, tone, expected in (
        ("f0g1 coarse", f0g1_tone, reference + np.linspace(-0.060, 0.060, 21)),
        ("f0g1 fine", f0g1_tone, 1.662 + np.linspace(-0.006, 0.006, 9)),
        ("ef coarse", ef_tone, 3.8 + np.linspace(-0.048, 0.012, 16)),
        ("ef fine", ef_tone, 3.788 + np.linspace(-0.004, 0.004, 13)),
        (
            "ef refinement",
            ef_tone,
            (3.788 + ef_fine_spacing)
            + ef_fine_spacing * np.array([-1.5, -0.5, 0.5, 1.5]),
        ),
    ):
        frequencies = [session.tone(s, tone)[0] for s in sweeps[stage].values()]
        np.testing.assert_allclose(frequencies, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("tau", "scale_options", "max_rabi_ghz", "duration_factor", "half_width"),
    [
        (100, {}, 0.5, 5, 0.002 + 4 / (4 * np.pi * 100)),
        (100, {}, 0.025, 5, 0.0045),
        (480, {"ef_reset_rabi_scale": 16}, 0.5, 5, 0.002 + 32 / (4 * np.pi * 480)),
        (480, {"ef_reset_rabi_scale": 16}, 0.01, 5, 0.004),
        (480, {"ef_reset_rabi_scale": 1}, 0.5, 0.4001, 0.002 + 1 / 192.4),
        (40, {"ef_reset_rabi_scale": 0.5}, 0.5, 20, 0.002 + 2 / (4 * np.pi * 40)),
    ],
    ids=[
        "default-scale",
        "default-scale-capped",
        "applied-rabi-rate",
        "amplitude-cap",
        "sampled-pulse-length",
        "decay-rate",
    ],
)
def test_ef_fine_grid_scales_when_resuming_calibration(
    session, tmp_path, tau, scale_options, max_rabi_ghz, duration_factor, half_width
):
    """Size the EF scan from the resumed time constant and applied drive settings."""
    drive = calibrate_f0g1_drive(session.exp, "Q064", plot=False)
    assert drive.success
    session.state.maximum_rabi_ghz = max_rabi_ghz
    gef_calibration = dict(drive.calibration or {})
    result = calibrate_f0g1_reset(
        session.exp,
        "Q064",
        f0g1_drive_calibration=replace(drive, tau_fg_ns=tau),
        gef_calibration=gef_calibration,
        ef_fine_duration_factor=duration_factor,
        path=tmp_path / "reset.yaml",
        plot=False,
        **scale_options,
    )

    assert result.data["success"] is True
    sweeps = {stage: sequences for stage, sequences, _ in session.state.batches}
    assert session.state.batches[3][2]["calibration"] is gef_calibration
    fine = [session.tone(s, "Q064-ef-reset")[0] for s in sweeps["ef fine"].values()]
    np.testing.assert_allclose(
        fine, 3.788 + np.linspace(-half_width, half_width, 13), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("refine", [True, False])
def test_ef_grid_accepts_explicit_offsets(session, tmp_path, refine):
    """Use the supplied fine grid with optional refinement."""
    fine_offsets = [-0.004, -0.002, -0.001, 0, 0.001, 0.002, 0.004]
    result = calibrate_f0g1_reset(
        session.exp,
        "Q064",
        ef_fine_offsets=fine_offsets,
        refine_ef_frequency=refine,
        path=tmp_path / "reset.yaml",
        plot=False,
    )

    assert result.data["success"] is True
    sweeps = result.data["ef_sweeps"]
    expected = 3.788 + np.array(fine_offsets)
    if refine:
        extra = 3.789 + np.array([-0.0015, -0.0005, 0.0005, 0.0015])
        np.testing.assert_allclose(sweeps["ef_refinement"].x, extra, rtol=0, atol=1e-12)
        expected = np.sort(np.r_[expected, extra])
    else:
        assert "ef_refinement" not in sweeps
    np.testing.assert_allclose(sweeps["ef_fine"].x, expected, rtol=0, atol=1e-12)


def test_invalid_refinement_flag_stops_before_acquisition(session, tmp_path):
    """Reject ambiguous refinement flags before preparing the reset tones."""
    with pytest.raises(TypeError, match="refine_ef_frequency must be boolean"):
        calibrate_f0g1_reset(
            session.exp,
            "Q064",
            path=tmp_path / "reset.yaml",
            refine_ef_frequency="false",  # type: ignore[reportArgumentType]
            plot=False,
        )
    assert not session.instruments
    assert not session.state.batches


def test_ef_refinement_preserves_fine_fit_tolerance(session, tmp_path):
    """Check the fitted center against the fine grid even after adding refinement points."""
    center = 3.78857

    def ground_population(frequency):
        ground = 0.02 + 0.75 * np.exp(-0.5 * ((frequency - center) / 0.0018) ** 2)
        # Raise one measured point so the sample maximum is at the coarse peak.
        if np.isclose(frequency, 3.788, rtol=0, atol=1e-12):
            ground += 0.04
        return ground

    session.state.ef_fine_ground = ground_population
    result = calibrate_f0g1_reset(
        session.exp, "Q064", path=tmp_path / "reset.yaml", plot=False
    )

    assert result.data["success"] is True, result.data["message"]
    assert result.data["reset_parameters"]["ef_reset_frequency_ghz"] == pytest.approx(
        center, abs=0.00002
    )


def test_full_calibration_displays_each_stage_before_the_next_measurement(
    session, shown_stages, tmp_path
):
    """Show each completed stage with its fit, merging the EF refinement into fine."""
    result = calibrate_f0g1_reset(
        session.exp, "Q064", path=tmp_path / "reset.yaml", plot=True
    )

    assert result.data["success"] is True
    assert shown_stages == [
        ("f0g1_coarse", 1, False),
        ("f0g1_fine", 2, True),
        ("f0g1_decay", 3, True),
        ("ef_coarse", 4, False),
        ("ef_fine", 6, True),
    ]
    assert len(result.get_figure("ef_frequency").layout.annotations) == 2


def test_ef_fallback_is_saved_and_can_be_retried(session, shown_stages, tmp_path):
    """Use the measured EF maximum and retain the single-tone calibration for retry."""
    path = tmp_path / "reset.yaml"
    session.state.no_ef_peak = True
    fallback = calibrate_f0g1_reset(
        session.exp, "Q064", path=path, wait_duration=256, plot=True
    )
    assert fallback.data["success"] is True
    fine = fallback.data["ef_sweeps"]["ef_fine"]
    assert fine.selection.source == "measured_peak"
    assert fallback.data["reset_parameters"]["ef_reset_frequency_ghz"] == fine.x[0]
    traces = fallback.get_figure("ef_frequency").to_dict()["data"]
    assert any(trace["name"] == "Selected point" for trace in traces)
    assert shown_stages[-2:] == [("ef_coarse", 4, False), ("ef_fine", 5, False)]
    assert path.is_file()

    drive = fallback.data["f0g1_calibration"]
    assert isinstance(drive, module.F0G1DriveCalibration)
    entry = {
        "f0g1_amplitude": 0.8,
        "ef_reset_amplitude": 0.01,
        "f0g1_frequency_ghz": 1.65,
        "ef_reset_frequency_ghz": 3.8,
        "drive_duration_ns": 4000,
        "ramp_duration_ns": 16,
        "wait_duration_ns": 256,
        "calibrated_at": "2026-12-08T05:00:00Z",
    }
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "system_id": "144Qv3-quel3",
                "data": {"Q063": entry},
            }
        )
    )
    if os.name == "posix":
        path.chmod(0o640)
    session.state.batches.clear()
    shown_stages.clear()
    session.state.no_ef_peak = False
    result = calibrate_f0g1_reset(
        session.exp,
        "Q064",
        f0g1_drive_calibration=drive,
        path=path,
        plot=True,
        gef_calibration_n_shots=1,
    )
    assert result.data["success"] is True
    assert result.data["reset_parameters"]["wait_duration_ns"] == pytest.approx(256)
    assert shown_stages == [("ef_coarse", 1, False), ("ef_fine", 3, True)]
    assert all(label.startswith("ef ") for label, _, _ in session.state.batches)
    assert all(
        options["calibration"] is drive.calibration
        for _, _, options in session.state.batches
    )
    document = yaml.safe_load(path.read_text())
    assert isinstance(document, dict)
    assert document["data"]["Q063"] == entry
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640


@pytest.mark.parametrize("unresolved_ef", [False, True])
def test_calibration_preserves_results_when_display_fails(
    session, monkeypatch, tmp_path, caplog, unresolved_ef
):
    """A renderer error leaves successful calibration and unresolved diagnostics intact."""
    path = tmp_path / "reset.yaml"
    session.state.no_ef_peak = unresolved_ef
    show = Mock(side_effect=ValueError("Renderer unavailable"))
    monkeypatch.setattr(go.Figure, "show", show)

    result = calibrate_f0g1_reset(session.exp, "Q064", path=path, plot=True)

    assert show.call_count == 5
    assert result.get_figure("ef_frequency").data
    assert "Renderer unavailable" in caplog.text
    assert result.data["success"] is True
    assert result.data["ef_sweeps"]["ef_fine"].selection.source == (
        "measured_peak" if unresolved_ef else "fit"
    )
    assert path.is_file()


def test_ef_fine_sweep_outside_band_can_resume(session, tmp_path):
    """An ef sweep derived outside the band returns the reusable drive and coarse figure."""
    session.state.ef_coarse_center = 3.896
    path = tmp_path / "reset.yaml"
    result = calibrate_f0g1_reset(
        session.exp,
        "Q064",
        path=path,
        ef_coarse_offsets=[0.084, 0.088, 0.092, 0.096, 0.099],
        ef_fine_offsets=[-0.004, -0.002, 0, 0.002, 0.004, 0.008],
        plot=False,
    )

    assert result.data["failed_stage"] == "ef_fine"
    drive = result.data["f0g1_calibration"]
    assert isinstance(drive, module.F0G1DriveCalibration)
    assert drive.success
    assert result.get_figure("ef_frequency").data
    assert all(label != "ef fine" for label, _, _ in session.state.batches)
    assert not path.exists()


def test_ef_fit_failure_uses_the_maximum_after_refinement(
    session, monkeypatch, tmp_path
):
    """Adopt a measured point from the merged fine sweep when the Gaussian fit fails."""
    monkeypatch.setattr(
        module, "curve_fit", Mock(side_effect=RuntimeError("fit failed"))
    )
    result = calibrate_f0g1_reset(
        session.exp, "Q064", path=tmp_path / "reset.yaml", plot=False
    )

    assert result.data["success"] is True
    sweeps = result.data["ef_sweeps"]
    assert "ef_refinement" in sweeps
    fine = sweeps["ef_fine"]
    assert fine.fit is None
    assert fine.selection.source == "measured_peak"
    assert "did not converge" in fine.selection.reason
    assert fine.selection.value == fine.x[np.argmax(fine.populations[:, 0])]


def test_calibration_rejects_too_few_driven_durations_before_acquisition(session):
    """The drive-off reference cannot count toward the four fitted samples."""
    with pytest.raises(ValueError, match="four positive factors"):
        calibrate_f0g1_drive(
            session.exp,
            "Q064",
            f0g1_decay_duration_factors=[0, 0.5, 1, 2],
            plot=False,
        )

    assert not session.instruments
    assert not session.state.batches


def test_decay_requires_four_distinct_positive_durations(session, shown_stages):
    """The decay stage requires four driven points after sample-grid alignment."""
    result = calibrate_f0g1_drive(
        session.exp,
        "Q064",
        f0g1_decay_duration_factors=[0, 0.0001, 0.0002, 1, 4],
        plot=True,
    )

    assert result.failed_stage == "f0g1_decay"
    assert result.sweeps["f0g1_coarse"].drive_duration_ns == pytest.approx(256)
    assert result.message is not None
    assert "positive durations" in result.message
    assert [label for label, _, _ in session.state.batches] == [
        "f0g1 coarse",
        "f0g1 fine",
    ]
    assert shown_stages == [("f0g1_coarse", 1, False), ("f0g1_fine", 2, True)]


@pytest.mark.parametrize(
    ("endpoint", "source"),
    [
        (0.8, "endpoint"),
        (0.6, "endpoint_limited"),
        (0.1, "endpoint_limited"),
        (1.0, "endpoint_limited"),
    ],
)
def test_decay_uses_the_endpoint_when_the_fit_fails(session, endpoint, source):
    """Use a bounded endpoint estimate when the driven points show no net increase."""
    session.state.f0g1_decay_ground = [0.1] + [endpoint] * 5
    result = calibrate_f0g1_drive(session.exp, "Q064", plot=False)

    assert result.success
    decay = result.sweeps["f0g1_decay"]
    assert decay.fit is None
    assert decay.selection is not None
    assert decay.selection.source == source
    assert decay.selection.reason is not None
    if endpoint == 0.1:
        assert "did not exceed the reference" in decay.selection.reason
    if source == "endpoint_limited":
        bound = "lower" if endpoint == 1.0 else "upper"
        assert f"{bound} duration bound" in decay.selection.reason
    longest = decay.x[-1] - 20
    if endpoint in (0.1, 0.6):
        expected = longest
    elif endpoint == 1.0:
        expected = decay.x[1] - 20
    else:
        expected = -longest / np.log((1 - endpoint) / 0.9)
    assert result.tau_fg_ns == pytest.approx(expected, abs=1e-8)
    traces = result.figures["f0g1_decay"].to_dict()["data"]
    marker = next(t for t in traces if t["name"] == "Selected point")
    assert marker["x"] == [decay.x[-1]]


def test_decay_endpoint_can_use_the_first_driven_point_as_reference(
    session, monkeypatch
):
    """Use elapsed time between driven points when the sweep has no drive-off sample."""
    session.state.f0g1_decay_ground = [0.1, 0.25, 0.4, 0.6, 0.8]
    monkeypatch.setattr(
        acquisition, "curve_fit", Mock(side_effect=RuntimeError("unresolved decay"))
    )
    result = calibrate_f0g1_drive(
        session.exp,
        "Q064",
        f0g1_decay_duration_factors=[0.25, 0.5, 1, 2, 4],
        plot=False,
    )

    assert result.success
    decay = result.sweeps["f0g1_decay"]
    assert decay.x[0] > 0
    assert decay.selection is not None
    assert decay.selection.source == "endpoint"
    expected = -(decay.x[-1] - decay.x[0]) / np.log(0.2 / 0.9)
    assert result.tau_fg_ns == pytest.approx(expected, abs=1e-8)


def test_f0g1_fine_fit_uses_the_contiguous_high_population_region(session):
    """Fit the broad Q084 peak beyond the immediate neighbors of its sampled maximum."""
    # Rounded populations from the Q084 fine sweep, with a 1 MHz step.
    session.state.f0g1_fine_ground = [
        0.35524,
        0.36108,
        0.38930,
        0.41981,
        0.46357,
        0.47015,
        0.49692,
        0.51854,
        0.54624,
        0.56244,
        0.56097,
        0.56616,
        0.57241,
        0.56613,
        0.57209,
        0.54961,
        0.56029,
        0.54478,
        0.51347,
        0.50725,
        0.50337,
    ]
    result = calibrate_f0g1_drive(
        session.exp, "Q064", f0g1_fine_offsets=np.arange(-10, 11) / 1000, plot=False
    )

    assert result.success, result.message
    fine = result.sweeps["f0g1_fine"]
    assert fine.fit is not None
    np.testing.assert_allclose(
        fine.fit[0][[0, -1]], fine.x[[4, 20]], rtol=0, atol=1e-12
    )
    assert result.frequency_ghz == pytest.approx(fine.x[12] + 0.00069050, abs=1e-8)


def test_f0g1_fine_prefers_the_high_population_region_when_it_has_five_points(session):
    """When both windows have five samples, keep the five above the threshold."""
    session.state.f0g1_fine_ground = [
        0.18,
        0.30,
        0.49,
        0.56,
        0.55,
        0.53,
        0.48,
        0.37,
        0.28,
    ]
    result = calibrate_f0g1_drive(session.exp, "Q064", plot=False)

    assert result.success, result.message
    fine = result.sweeps["f0g1_fine"]
    assert fine.fit is not None
    np.testing.assert_allclose(fine.fit[0][[0, -1]], fine.x[[2, 6]], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("ground", "offset_from_edge_ghz", "used_fit"),
    [
        ([0.15, 0.23, 0.31, 0.42, 0.50, 0.59, 0.63, 0.60, 0.64], -0.001208824, True),
        ([0.15, 0.20, 0.588, 0.43, 0.53, 0.55, 0.582, 0.592, 0.60], 0.0, False),
        ([0.03, 0.08, 0.13, 0.18, 0.23, 0.28, 0.36, 0.46, 0.60], 0.0, False),
    ],
    ids=["interior-vertex", "vertex-outside-window", "upward-fit"],
)
def test_f0g1_fine_can_resolve_a_peak_at_the_sweep_edge(
    session, ground, offset_from_edge_ghz, used_fit
):
    """Use a valid in-window vertex or a measured point from the top of an edge peak."""
    session.state.f0g1_fine_ground = ground
    result = calibrate_f0g1_drive(session.exp, "Q064", plot=False)

    assert result.success, result.message
    fine = result.sweeps["f0g1_fine"]
    assert (fine.fit is not None) is used_fit
    assert result.frequency_ghz == pytest.approx(
        fine.x[-1] + offset_from_edge_ghz, abs=1e-8
    )
    schedule = session.state.batches[2][1]["1"]
    assert session.tone(schedule, "Q064-f0g1")[0] == pytest.approx(
        result.frequency_ghz, abs=1e-12
    )


@pytest.mark.parametrize(
    "ground",
    [
        [0.50] * 9,
        [0.50] * 8 + [0.501],
        [0.30, 0.39, 0.42, 0.46, 0.50, 0.51, 0.505, 0.507, 0.503],
    ],
    ids=["constant", "flat-at-edge", "unresolved-right-flank"],
)
def test_f0g1_fine_uses_measured_maximum_when_contrast_is_unresolved(session, ground):
    """Continue to the decay sweep with the sampled maximum and mark it in the figure."""
    session.state.f0g1_fine_ground = ground
    result = calibrate_f0g1_drive(session.exp, "Q064", plot=False)

    assert result.success
    fine = result.sweeps["f0g1_fine"]
    peak = int(np.argmax(ground))
    assert result.frequency_ghz == fine.x[peak]
    assert fine.selection is not None
    assert fine.selection.source == "measured_peak"
    assert fine.selection.reason is not None
    assert "contrast is unresolved" in fine.selection.reason
    traces = result.figures["f0g1_frequency"].to_dict()["data"]
    marker = next(t for t in traces if t["name"] == "Selected point")
    assert marker["x"] == [fine.x[peak]]
    assert marker["y"] == [ground[peak]]


def test_fine_duration_reports_when_the_internal_limit_is_applied(session, caplog):
    """Report a clipped fine duration and use it for the decay sweep."""
    session.state.f0g1_tau = 6000
    result = calibrate_f0g1_drive(session.exp, "Q064", plot=False)

    assert result.success
    assert result.sweeps["f0g1_fine"].drive_duration_ns == pytest.approx(2048)
    assert result.sweeps["f0g1_decay"].x[-1] == pytest.approx(8192)
    assert "estimated f0g1 fine duration" in caplog.text
    assert "using 2048 ns" in caplog.text


def test_default_fine_duration_can_reach_two_ramps(session):
    """A short fine pulse still leaves enough driven points for the decay fit."""
    session.state.f0g1_tau = 28
    result = calibrate_f0g1_drive(
        session.exp, "Q064", f0g1_coarse_duration=32, plot=False
    )

    assert result.success
    assert result.wait_duration_ns == pytest.approx(128)
    assert result.sweeps["f0g1_fine"].drive_duration_ns == pytest.approx(32)
    np.testing.assert_allclose(result.sweeps["f0g1_decay"].x, [0, 32, 64, 96, 128])


def test_fine_duration_limit_must_allow_both_ramps(session):
    """Reject ramps longer than the maximum fine pulse before acquisition."""
    with pytest.raises(ValueError, match="allowing both ramps"):
        calibrate_f0g1_drive(
            session.exp,
            "Q064",
            ramp_duration=1024.4,
            f0g1_coarse_duration=2050,
            plot=False,
        )
    assert not session.state.batches


def test_explicit_amplitude_and_target_rabi_frequency_are_mutually_exclusive(session):
    """Reject simultaneous amplitude and Rabi-rate requests."""
    with pytest.raises(ValueError, match="target_ge_equivalent_rabi_frequency"):
        calibrate_f0g1_drive(
            session.exp,
            "Q064",
            f0g1_amplitude=0.6,
            target_ge_equivalent_rabi_frequency=0.4,
            plot=False,
        )
    assert not session.state.batches


def test_calibration_caps_coarse_ef_amplitude(session, tmp_path):
    """Record requested and effective probe settings at the common port limit."""
    session.state.maximum_rabi_ghz = 0.05
    result = calibrate_f0g1_reset(
        session.exp, "Q064", path=tmp_path / "reset.yaml", plot=False
    )
    settings = result.data["ef_amplitudes"]
    assert isinstance(settings, dict)
    assert settings["coarse_requested"] == pytest.approx(0.08)
    assert settings["coarse_applied"] == pytest.approx(0.05)
    coarse = session.state.batches[3][1]["0"]
    assert session.tone(coarse, "Q064-ef-reset")[2] == pytest.approx(0.05)


def test_invalid_sweep_band_is_rejected_before_acquisition(session):
    """A sweep outside the deployed band cannot reach the GEF measurement layer."""
    with pytest.raises(ValueError, match=r"Q064-f0g1.*range"):
        calibrate_f0g1_drive(
            session.exp, "Q064", f0g1_coarse_offsets=[-0.12, 0.0, 0.06], plot=False
        )
    assert not session.state.batches


def test_calibration_functions_are_exported():
    """Expose calibration from the existing contrib entry point."""
    assert contrib.calibrate_f0g1_drive is calibrate_f0g1_drive
    assert contrib.calibrate_f0g1_reset is calibrate_f0g1_reset
