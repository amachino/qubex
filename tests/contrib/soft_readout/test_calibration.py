"""Exercise soft readout calibration without measurement hardware."""

from itertools import combinations
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, xlogy
from scipy.stats import multivariate_normal, ncx2
from sklearn.mixture import GaussianMixture

from qubex.contrib.experiment import analyze_soft_readout, calibrate_soft_readout
from qubex.contrib.experiment.soft_readout import (
    _log_softplus_difference,
    _optimal_partition,
)
from qubex.experiment import Experiment
from qubex.measurement.classifiers import StateClassifierGMM

MEANS = np.array([[-2.0, 0.0], [2.0, 0.0]])
COVARIANCES = np.array([np.eye(2), np.eye(2)])


def _information(probabilities):
    total = probabilities.sum(axis=1, keepdims=True)
    return np.sum(
        xlogy(probabilities, probabilities) - xlogy(probabilities, total / 2)
    ) / (2 * np.log(2))


def test_equal_covariances_have_identical_scores():
    """Equal covariances give the same linear and quadratic score and quantizer."""
    linear = analyze_soft_readout(MEANS, COVARIANCES, degree=1)
    quadratic = analyze_soft_readout(MEANS, COVARIANCES)
    np.testing.assert_allclose(linear.coefficients, [-4, 0, 0])
    np.testing.assert_allclose(quadratic.coefficients, [0, 0, 0, -4, 0, 0])
    np.testing.assert_allclose(linear.thresholds, quadratic.thresholds)
    np.testing.assert_allclose(
        linear.conditional_probabilities, quadratic.conditional_probabilities
    )
    assert linear.continuous_mutual_information == pytest.approx(
        quadratic.continuous_mutual_information, abs=1e-8
    )


def test_heteroscedastic_scores_and_likelihood():
    """Unequal covariances produce the specified quadratic and distinct information bounds."""
    covariances = COVARIANCES.copy()
    covariances[1, 1, 1] = 4
    linear = analyze_soft_readout(MEANS, covariances, degree=1)
    quadratic = analyze_soft_readout(MEANS, covariances)
    np.testing.assert_allclose(quadratic.coefficients, [0, 0, -0.375, -4, 0, np.log(2)])
    assert abs(quadratic.thresholds[0] + quadratic.thresholds[-1]) > 1e-3
    assert (
        quadratic.continuous_mutual_information > linear.continuous_mutual_information
    )
    assert (
        quadratic.hard_mutual_information
        < quadratic.mutual_information
        < quadratic.continuous_mutual_information
    )


def test_correlated_gaussians_and_state_swap():
    """The cross term agrees with Gaussian log densities and swapping states negates the score."""
    covariances = np.array([[[1, 0.3], [0.3, 2]], [[2, -0.4], [-0.4, 1]]])
    result = analyze_soft_readout(MEANS, covariances)
    swapped = analyze_soft_readout(MEANS[::-1], covariances[::-1])
    iq = np.array([0.25 + 0.75j, -2 - 1j, 1.5 + 0.5j])
    points = np.column_stack((iq.real, iq.imag))
    expected = multivariate_normal.logpdf(
        points, MEANS[0], covariances[0]
    ) - multivariate_normal.logpdf(points, MEANS[1], covariances[1])
    np.testing.assert_allclose(result.compute_llr(iq), expected)
    np.testing.assert_allclose(result.coefficients, -swapped.coefficients)


@pytest.mark.parametrize("degree", [1, 2])
def test_quantizers_from_one_through_eight_bits(degree):
    """Quantizers preserve hard decisions, probability mass and information bounds."""
    previous_information = 0.0
    for n_bits in range(1, 9):
        result = analyze_soft_readout(MEANS, COVARIANCES, degree=degree, n_bits=n_bits)
        levels = 2**n_bits
        assert result.thresholds.shape == (levels - 1,)
        assert result.llr_values.shape == (levels,)
        assert np.all(np.diff(result.thresholds) > 0)
        assert result.thresholds[levels // 2 - 1] == 0
        assert result.quantize(0j) == levels // 2
        np.testing.assert_array_equal(
            result.quantize([-1e-10, 0, 1e-10]) < levels // 2, [False, False, True]
        )
        probabilities = result.conditional_probabilities
        assert probabilities.shape == (levels, 2)
        assert np.all(probabilities >= 0)
        np.testing.assert_allclose(probabilities.sum(axis=0), 1)
        np.testing.assert_allclose(
            result.llr_values, np.log(probabilities[:, 0] / probabilities[:, 1])
        )
        assert result.hard_mutual_information <= result.mutual_information + 1e-12
        assert result.mutual_information <= result.continuous_mutual_information + 1e-8
        assert result.mutual_information >= previous_information - 1e-8
        previous_information = result.mutual_information
        if n_bits == 1:
            assert result.mutual_information == pytest.approx(
                result.hard_mutual_information
            )


def test_two_bit_optimum_against_dense_search():
    """The symmetric two-bit optimum agrees with a dense independent boundary search."""
    result = analyze_soft_readout(MEANS, COVARIANCES)
    scores = np.linspace(0.01, 24, 20_001)
    cdf = ndtr((scores[:, None] - [8, -8]) / 4)
    left = ndtr(np.array([-8, 8]) / 4)
    gains = np.array([_information(np.stack((row - left, 1 - row))) for row in cdf])
    reference = scores[np.argmax(gains)]
    np.testing.assert_allclose(result.thresholds, [-reference, 0, reference], atol=0.08)
    assert result.mutual_information == pytest.approx(2 * gains.max(), abs=2e-6)


def test_dp_matches_exhaustive_search():
    """The dynamic program attains the best partition of a small candidate set."""
    cdf = np.array(
        [[0, 0], [0.04, 0.27], [0.3, 0.55], [0.6, 0.76], [0.7, 0.99], [1, 1]]
    )
    with np.errstate(divide="ignore"):
        edges = _optimal_partition(np.log(cdf), np.log1p(-cdf), 3)
    expected = max(
        _information(np.diff(cdf[[0, *cuts, 5]], axis=0))
        for cuts in combinations(range(1, 5), 2)
    )
    assert _information(np.diff(cdf[edges], axis=0)) == pytest.approx(expected)


def test_gmm_reuses_state_mapping_and_raw_iq(monkeypatch):
    """The contrib entry point uses original IQ coordinates and ignores mixture weights."""
    means = np.array([[0.7, -0.2], [-0.2, 0.3], [0.0, 1.0]])
    variances = np.array([0.12, 0.07, 0.2])
    model = GaussianMixture(n_components=3, covariance_type="spherical")
    model.means_ = means
    model.covariances_ = variances
    model.weights_ = np.array([0.8, 0.1, 0.1])
    clf = StateClassifierGMM({}, model, {0: 1, 1: 0, 2: 2}, np.eye(3), 0.17, 0.46, "")
    monkeypatch.setattr(
        StateClassifierGMM, "fit", lambda *args, **kwargs: pytest.fail("Unexpected fit")
    )
    exp = cast(Experiment, SimpleNamespace(classifiers={"Q00": clf}))
    result = calibrate_soft_readout(exp, "Q00", plot=False)
    model.weights_ = np.array([0.1, 0.8, 0.1])
    other = calibrate_soft_readout(exp, "Q00", plot=False)
    np.testing.assert_array_equal(other.thresholds, result.thresholds)
    np.testing.assert_array_equal(other.llr_values, result.llr_values)
    raw = np.array([1 + 2j, -2 + 1j])
    transformed = raw * clf.scale * np.exp(-1j * clf.phase)
    points = np.column_stack((transformed.real, transformed.imag))
    expected = multivariate_normal.logpdf(
        points, means[1], variances[1] * np.eye(2)
    ) - multivariate_normal.logpdf(points, means[0], variances[0] * np.eye(2))
    np.testing.assert_allclose(result.compute_llr(raw), expected)


def test_one_sided_score_distribution():
    """Concentric spherical Gaussians give a bounded score with known tail probabilities."""
    covariances = COVARIANCES.copy()
    covariances[1] *= 4
    result = analyze_soft_readout(np.zeros((2, 2)), covariances)
    assert np.all(result.thresholds < np.log(4))
    cdf = np.column_stack(
        [ncx2.sf((np.log(4) - result.thresholds) / (0.375 * v), 2, 0) for v in [1, 4]]
    )
    np.testing.assert_allclose(
        result.conditional_probabilities,
        np.diff(np.vstack(([0, 0], cdf, [1, 1])), axis=0),
        atol=1e-12,
    )


def test_extreme_normal_tails_keep_finite_llr():
    """Linear-score bin likelihoods use log probabilities even beyond float probability range."""
    result = analyze_soft_readout(22 * MEANS, COVARIANCES, n_bits=1)
    assert np.all(np.isfinite(result.llr_values))
    assert result.llr_values[1] > 900


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"degree": 3}, "degree"),
        ({"n_bits": True}, "n_bits"),
        ({"n_bits": 0}, "n_bits"),
        ({"n_bits": 1024}, "resource"),
    ],
)
def test_invalid_options(options, message):
    """Invalid inputs and infeasible sizes are rejected before allocating the optimizer."""
    with pytest.raises(ValueError, match=message):
        analyze_soft_readout(MEANS, COVARIANCES, **options)


def test_invalid_covariance_and_constant_score():
    """The analyzer rejects singular covariances and constant scores."""
    with pytest.raises(ValueError, match="positive definite"):
        analyze_soft_readout(MEANS, np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="constant"):
        analyze_soft_readout(np.zeros((2, 2)), COVARIANCES, degree=1)


def test_linear_probabilities_use_original_projected_variances():
    """The degree-one score is calibrated against each original projected variance."""
    covariances = COVARIANCES.copy()
    covariances[1, 0, 0] = 4
    result = analyze_soft_readout(
        MEANS, covariances, degree=1, preserve_hard_decision=False, n_bits=1
    )
    np.testing.assert_allclose(result.coefficients, [-1.6, 0, 0])
    expected = ndtr((result.thresholds[0] - np.array([3.2, -3.2])) / [1.6, 3.2])
    np.testing.assert_allclose(
        result.conditional_probabilities, [expected, 1 - expected]
    )
    assert abs(result.thresholds[0]) > 0.1
    assert (
        result.hard_mutual_information
        < result.mutual_information
        < result.continuous_mutual_information
    )


def test_diagnostic_figure_has_all_four_panels():
    """The diagnostic figure includes all four requested panels and information values."""
    result = analyze_soft_readout(MEANS, COVARIANCES, plot=True)
    assert result.figure is not None
    assert len(result.figure.layout.annotations) == 4
    assert "quantized" in result.figure.layout.title.text


def test_classifier_without_unique_ge_labels_is_rejected():
    """A non-bijective component map cannot silently select a substitute state."""
    model = GaussianMixture(n_components=2)
    clf = StateClassifierGMM({}, model, {0: 0, 1: 0}, np.eye(2), 1, 0, "")
    with pytest.raises(ValueError, match="one-to-one"):
        calibrate_soft_readout(
            cast(Experiment, SimpleNamespace(classifiers={"Q00": clf})),
            "Q00",
            plot=False,
        )


def test_unequal_spherical_covariances_at_eight_and_nine_bits():
    """The quadratic path resolves high-bit bins with distinct spherical covariances."""
    covariances = COVARIANCES.copy()
    covariances[1] *= 4
    eight = analyze_soft_readout(MEANS, covariances, n_bits=8)
    nine = analyze_soft_readout(MEANS, covariances, n_bits=9)
    assert nine.llr_values.size == 512
    assert np.all(np.diff(nine.thresholds) > 0)
    assert np.isfinite(nine.llr_values).all()
    np.testing.assert_allclose(nine.conditional_probabilities.sum(axis=0), 1)
    assert (
        eight.mutual_information
        <= nine.mutual_information
        <= nine.continuous_mutual_information
    )
    assert nine.mutual_information - eight.mutual_information < 1e-4


def test_linear_lut_keeps_likelihood_sign_independent_of_hard_bit():
    """An asymmetric linear-score bin can favor e without changing its hard g bit."""
    covariances = COVARIANCES.copy()
    covariances[1, 0, 0] = 9
    result = analyze_soft_readout(MEANS / 5, covariances, degree=1, n_bits=3)
    code = result.quantize(-10j - 10)
    assert code == 7
    assert result.llr_values[code] < 0
    assert result.thresholds[3] == 0


@pytest.mark.parametrize("keep_hard_bit", [False, True])
def test_llr_refinement_improves_three_bit_grid_solution(keep_hard_bit):
    """Continuous refinement improves an exact LLR quantizer while respecting zero."""
    result = analyze_soft_readout(
        MEANS, COVARIANCES, n_bits=3, preserve_hard_decision=keep_hard_bit
    )
    left, right = result.llr_values[:-1], result.llr_values[1:]
    # Check the optimal boundary condition by equating the two bin log losses.
    positive = np.logaddexp(0, right) - np.logaddexp(0, left)
    negative = np.logaddexp(0, -left) - np.logaddexp(0, -right)
    np.testing.assert_allclose(
        result.thresholds, np.log(positive / negative), atol=2e-4
    )
    assert result.mutual_information > 0.909518
    if keep_hard_bit:
        assert result.thresholds[3] == 0.0


@pytest.mark.parametrize("bins", [2, 3, 4, 5, 6])
def test_partition_pruning_preserves_exhaustive_optimum(bins):
    """Branch pruning keeps every possible partition with the requested bin count."""
    cdf = np.array(
        [
            [0, 0],
            [0.02, 0.37],
            [0.02, 0.37],
            [0.09, 0.5],
            [0.44, 0.7],
            [0.92, 0.96],
            [0.96, 0.96],
            [1, 1],
        ]
    )
    with np.errstate(divide="ignore"):
        edges = _optimal_partition(np.log(cdf), np.log1p(-cdf), bins)
    probabilities = np.diff(cdf[edges], axis=0)
    assert np.all(probabilities.sum(axis=1) > 0)
    allowed = (
        np.diff(cdf[[0, *cuts, len(cdf) - 1]], axis=0)
        for cuts in combinations(range(1, len(cdf) - 1), bins - 1)
    )
    expected = max(_information(p) for p in allowed if np.all(p.sum(axis=1) > 0))
    assert _information(probabilities) == pytest.approx(expected)


def test_asymmetric_llr_refinement_preserves_zero_only_when_requested():
    """A constrained quantizer keeps zero even when a free boundary improves information."""
    covariances = COVARIANCES.copy()
    covariances[1] *= 4
    fixed = analyze_soft_readout(MEANS, covariances, n_bits=3)
    free = analyze_soft_readout(
        MEANS, covariances, n_bits=3, preserve_hard_decision=False
    )
    assert fixed.thresholds[3] == 0.0
    assert abs(free.thresholds[3]) > 0.01
    assert free.mutual_information > fixed.mutual_information


def test_boundary_update_remains_finite_in_saturated_tails():
    """The boundary update retains both softplus differences for extreme bin LLRs."""
    lower = np.array([-1000.0, 998.0])
    upper = np.array([-998.0, 1000.0])
    log_difference = _log_softplus_difference(lower, upper)
    np.testing.assert_allclose(
        log_difference, [-998 + np.log1p(-np.exp(-2)), np.log(2)]
    )


def test_quadratic_score_and_bins_are_translation_invariant():
    """A large IQ offset preserves the score and quantization of both states."""
    covariances = COVARIANCES.copy()
    covariances[1] *= 4
    origin = np.array([1e9, -4e9])
    original = analyze_soft_readout(MEANS, covariances)
    shifted = analyze_soft_readout(MEANS + origin, covariances)
    iq = np.array([-2 - 1j, 0, 2 + 1j])
    shifted_iq = iq + complex(*origin)
    np.testing.assert_allclose(shifted.thresholds, original.thresholds)
    np.testing.assert_allclose(
        shifted.compute_llr(shifted_iq), original.compute_llr(iq)
    )
    np.testing.assert_array_equal(shifted.quantize(shifted_iq), original.quantize(iq))


def test_mutual_information_for_nearly_indistinguishable_gaussians():
    """Nearly identical Gaussians retain small positive information in every metric."""
    delta = 1e-9
    result = analyze_soft_readout([[-delta, 0], [delta, 0]], COVARIANCES, n_bits=3)
    assert result.continuous_mutual_information == pytest.approx(
        delta**2 / (2 * np.log(2)), rel=1e-6, abs=0
    )
    assert result.hard_mutual_information == pytest.approx(
        delta**2 / (np.pi * np.log(2)), rel=1e-6, abs=0
    )
    assert (
        result.hard_mutual_information
        < result.mutual_information
        < result.continuous_mutual_information
    )


def test_plot_accepts_thin_positive_definite_gaussians():
    """Plotting uses the same positive-definite covariance model as calibration."""
    covariance = np.diag([1, 1e-12])
    result = analyze_soft_readout(MEANS, [covariance, covariance], plot=True)
    assert result.figure is not None
    contours = [
        trace
        for trace in result.figure.to_plotly_json()["data"]
        if trace.get("name") in {"g", "e"} and trace["type"] == "contour"
    ]
    assert len(contours) == 2
    for trace in contours:
        density = np.asarray(trace["z"])
        assert np.isfinite(density).all()
        assert np.max(density) == pytest.approx(1.0)


def test_continuous_information_with_strongly_unequal_spherical_covariances():
    """Narrow posterior transitions agree with independent exponential integration."""
    ratio = 1000
    covariances = [np.eye(2), ratio * np.eye(2)]
    result = analyze_soft_readout(np.zeros((2, 2)), covariances, n_bits=1)

    def expected_loss(sign, slope):
        def integrand(x):
            score = np.log(ratio) - slope * x
            return np.exp(-x) * np.logaddexp(0, sign * score)

        crossing = np.log(ratio) / slope
        # Resolve the narrow neighborhood of the posterior transition.
        points = [x for x in (crossing, crossing + 48 / slope) if x < 48]
        return quad(integrand, 0, 48, points=points, epsabs=1e-12)[0]

    loss = expected_loss(-1, 1 - 1 / ratio) + expected_loss(1, ratio - 1)
    assert result.continuous_mutual_information == pytest.approx(
        1 - loss / (2 * np.log(2)), abs=1e-8
    )
