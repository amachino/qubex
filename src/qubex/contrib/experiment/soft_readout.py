"""Calibrate finite-bit readout scores from existing Gaussian classifiers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import pairwise
from numbers import Integral
from typing import TYPE_CHECKING, Literal

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike, NDArray
from plotly.subplots import make_subplots
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, ndtr, roots_hermitenorm, roots_legendre, xlog1py
from scipy.stats import ncx2

from qubex import visualization as viz
from qubex.measurement.classifiers import StateClassifierGMM

if TYPE_CHECKING:
    from qubex.experiment import Experiment

_MAX_WORKING_BYTES = 256 * 1024**2
_MAX_DP_TRANSITIONS = 1_300_000_000
_LOG_2 = np.log(2.0)
_NORMALIZATION = np.sqrt(2 * np.pi)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SoftReadoutCalibrationResult:
    """
    Store a Gaussian soft readout quantizer in measurement IQ coordinates.

    Export coefficients follow `[I, Q, 1]` or `[I², IQ, Q², I, Q, 1]` in
    the original IQ coordinates. Calibrated coefficients are read-only. Thresholds
    are ordered from low to high, and equality selects the upper bin.
    `conditional_probabilities` has columns `[g, e]`. LUT entries are natural
    log likelihood ratios, positive in favor of g. Information is in bits.
    When preserving hard decisions, codes below the midpoint mean e, and
    codes at or above it mean g, even if the corresponding LUT sign differs.
    """

    degree: Literal[1, 2]
    n_bits: int
    preserve_hard_decision: bool
    coefficients: FloatArray
    thresholds: FloatArray
    llr_values: FloatArray
    conditional_probabilities: FloatArray
    mutual_information: float
    hard_mutual_information: float
    continuous_mutual_information: float
    figure: go.Figure | None = None
    _iq_origin: complex = field(default=0j, repr=False, compare=False)
    _centered_coefficients: FloatArray | None = field(
        default=None, repr=False, compare=False
    )

    def compute_llr(self, iq: ArrayLike) -> FloatArray:
        """
        Evaluate the score on finite, integrated complex IQ with arbitrary shape.

        Degree 1 gives an approximate LLR when the component covariances differ.
        Calibrated results use a centered polynomial to retain precision at
        large common IQ offsets.
        """
        values = np.asarray(iq, dtype=np.complex128)
        if not np.isfinite(values).all():
            raise ValueError("IQ samples must be finite.")
        coefficients = self.coefficients
        if self._centered_coefficients is not None:
            values = values - self._iq_origin
            coefficients = self._centered_coefficients
        i, q = values.real, values.imag
        a_i, a_q, b = coefficients[-3:]
        if self.degree == 1:
            score = a_i * i + a_q * q + b
        else:
            a_ii, a_iq, a_qq = coefficients[:3]
            score = ((a_ii * i + a_iq * q + a_i) * i) + (a_qq * q + a_q) * q + b
        if not np.isfinite(score).all():
            raise ValueError(
                "IQ samples exceed the numerical range of the LLR polynomial."
            )
        return np.asarray(score)

    def quantize(self, iq: ArrayLike) -> NDArray[np.intp]:
        """Return score-order bin indices for finite, integrated complex IQ."""
        return np.asarray(
            np.searchsorted(self.thresholds, self.compute_llr(iq), side="right")
        )


def _gaussians_from_classifier(
    classifier: StateClassifierGMM,
) -> tuple[FloatArray, FloatArray]:
    """Map fitted component parameters into the original measurement IQ coordinates."""
    model = classifier.model
    labels = classifier.label_map
    components = set(range(model.n_components))
    if (
        model.n_components < 2
        or set(labels) != components
        or set(labels.values()) != components
    ):
        raise ValueError(
            "GMM components must map one-to-one to state labels, including g and e."
        )
    inverse_labels = {state: component for component, state in labels.items()}
    indices = [inverse_labels[0], inverse_labels[1]]
    try:
        means = np.asarray(model.means_, dtype=float)
        covariances = np.asarray(model.covariances_, dtype=float)
    except AttributeError as exc:
        raise ValueError(
            "The GMM classifier must contain fitted Gaussian parameters."
        ) from exc
    if means.shape != (model.n_components, 2):
        raise ValueError("The fitted GMM must have two IQ features per component.")
    if model.covariance_type == "spherical" and covariances.shape == (
        model.n_components,
    ):
        covariances = covariances[indices, None, None] * np.eye(2)
    elif model.covariance_type == "diag" and covariances.shape == (
        model.n_components,
        2,
    ):
        covariances = np.array([np.diag(covariances[index]) for index in indices])
    elif model.covariance_type == "full" and covariances.shape == (
        model.n_components,
        2,
        2,
    ):
        covariances = covariances[indices]
    elif model.covariance_type == "tied" and covariances.shape == (2, 2):
        covariances = np.stack((covariances, covariances))
    else:
        raise ValueError("Unsupported GMM covariance type or shape.")
    scale, phase = classifier.scale, classifier.phase
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(phase):
        raise ValueError(
            "The GMM IQ transform must have finite phase and positive finite scale."
        )
    cos, sin = np.cos(phase), np.sin(phase)
    rotation = np.array([[cos, -sin], [sin, cos]])
    means = means[indices] @ rotation.T / scale
    if model.covariance_type == "spherical":
        # Preserve isotropy exactly through the coordinate transformation.
        covariances = covariances / scale / scale
    else:
        covariances = (rotation @ covariances @ rotation.T) / scale / scale
    return means, covariances


def _validate_options(degree: int, n_bits: int) -> tuple[int, int]:
    if (
        isinstance(degree, bool)
        or not isinstance(degree, Integral)
        or degree not in (1, 2)
    ):
        raise ValueError("degree must be 1 or 2.")
    if isinstance(n_bits, bool) or not isinstance(n_bits, Integral) or n_bits < 1:
        raise ValueError("n_bits must be a positive integer.")
    if n_bits >= _MAX_WORKING_BYTES.bit_length():
        raise ValueError("n_bits exceeds the quantizer resource budget.")
    levels = 1 << int(n_bits)
    resolution = max(256, levels)
    candidates = 3 * (resolution + 1) + 3
    if (
        12 * candidates**2 * 8 > _MAX_WORKING_BYTES
        or levels * candidates**2 > _MAX_DP_TRANSITIONS
    ):
        raise ValueError(
            "n_bits exceeds the quantizer resource budget for DP memory or transitions."
        )
    return levels, resolution


def _log_interval(
    lower_cdf: FloatArray,
    upper_cdf: FloatArray,
    lower_sf: FloatArray,
    upper_sf: FloatArray,
) -> FloatArray:
    """Subtract the smaller pair of cumulative tails in log space."""
    use_cdf = upper_cdf <= lower_sf
    high = np.where(use_cdf, upper_cdf, lower_sf)
    low = np.where(use_cdf, lower_cdf, upper_sf)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(low < high, high + np.log(-np.expm1(low - high)), -np.inf)


def _real_roots(a: float, b: float, c: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return ordered roots, using infinity when real roots are absent."""
    if a == 0:
        root = -c / b if b != 0 else np.full_like(c, np.inf)
        return root, root
    discriminant = b**2 - 4 * a * c
    q = -0.5 * (b + np.copysign(np.sqrt(np.maximum(discriminant, 0)), b))
    with np.errstate(divide="ignore", invalid="ignore"):
        first = q / a
        second = np.where(q != 0, c / q, -b / (2 * a))
    return (
        np.where(discriminant >= 0, np.minimum(first, second), np.inf),
        np.where(discriminant >= 0, np.maximum(first, second), np.inf),
    )


@dataclass(frozen=True)
class _ScoreDistribution:
    """Represent a score as a polynomial of two independent standard normals."""

    quadratic: FloatArray
    linear: FloatArray
    constant: float

    @property
    def is_linear(self) -> bool:
        """Indicate an exactly linear score."""
        return bool(np.all(self.quadratic == 0))

    @property
    def mean(self) -> float:
        """Return the conditional mean score."""
        return float(self.constant + self.quadratic.sum())

    @property
    def stddev(self) -> float:
        """Return the conditional standard deviation of the score."""
        return float(np.linalg.norm(np.r_[self.linear, np.sqrt(2) * self.quadratic]))

    def log_tails(self, thresholds: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return log CDF and log survival probabilities at the thresholds."""
        if self.is_linear:
            z = (thresholds - self.constant) / self.stddev
            return log_ndtr(z), log_ndtr(-z)

        a, b = self.quadratic
        if a != 0 and abs(a - b) <= 8 * np.finfo(float).eps * abs(a):
            # Complete the square for a spherical quadratic. Use the general
            # integral when a distant vertex makes this transform ill-conditioned.
            shift = self.linear / (2 * a)
            noncentrality = float(shift @ shift)
            if noncentrality <= 5_000:
                vertex = self.constant - a * noncentrality
                distance = (thresholds - vertex) / a
                log_cdf = ncx2.logcdf(distance, 2, noncentrality)
                log_sf = ncx2.logsf(distance, 2, noncentrality)
                return (log_cdf, log_sf) if a > 0 else (log_sf, log_cdf)

        cdf = np.empty_like(thresholds)
        sf = np.empty_like(thresholds)
        for start in range(0, len(thresholds), 128):
            section = slice(start, start + 128)
            cdf[section], sf[section] = self._integrate_tails(thresholds[section])
        with np.errstate(divide="ignore"):
            return np.log(np.minimum(cdf, 1.0)), np.log(np.minimum(sf, 1.0))

    def _integrate_tails(self, thresholds: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Use Gauss–Legendre quadrature between changes in the root structure."""
        a, b = self.quadratic
        linear_a, linear_b = self.linear
        crossings = list(_real_roots(a, linear_a, self.constant - thresholds))
        if b != 0:
            crossings.extend(
                _real_roots(
                    a, linear_a, self.constant - thresholds - linear_b**2 / (4 * b)
                )
            )
        standard = np.broadcast_to([-12, -8, -4, 0, 4, 8, 12], (len(thresholds), 7))
        breaks = np.sort(
            np.column_stack([standard, *np.clip(crossings, -12, 12)]), axis=1
        )
        starts = breaks[:, :-1, None]
        widths = np.diff(breaks, axis=1)[..., None]

        previous = np.full((2, len(thresholds)), -1.0)
        for order in (16, 32, 64, 128, 256):
            nodes, weights = roots_legendre(order)
            # The sine transform smooths square-root behavior at double roots.
            angle = np.pi * (nodes + 1) / 2
            z = starts + widths * (1 - np.cos(angle)) / 2
            jacobian = (np.pi / 4) * widths * np.sin(angle)
            measure = weights * jacobian * np.exp(-0.5 * z**2) / _NORMALIZATION
            lower, upper, interior = self._conditional_roots(
                thresholds[:, None, None], z
            )
            inside = np.exp(
                _log_interval(
                    log_ndtr(lower), log_ndtr(upper), log_ndtr(-lower), log_ndtr(-upper)
                )
            )
            outside = ndtr(lower) + ndtr(-upper)
            cdf, sf = (inside, outside) if interior else (outside, inside)
            integrated = np.stack(
                ((cdf * measure).sum(axis=(1, 2)), (sf * measure).sum(axis=(1, 2)))
            )
            if np.max(np.abs(integrated - previous)) <= 5e-11:
                return integrated[0], integrated[1]
            previous = integrated
        raise ValueError("Quadratic score quadrature did not converge.")

    def _conditional_roots(
        self, thresholds: FloatArray, z: float | FloatArray
    ) -> tuple[FloatArray, FloatArray, bool]:
        """Return the interval between roots and whether it is the CDF region."""
        a, b = self.quadratic
        linear_a, linear_b = self.linear
        remaining = self.constant + z * (linear_a + a * z) - thresholds
        if b == 0:
            root = -remaining / linear_b
            if linear_b > 0:
                return np.full_like(root, -np.inf), root, True
            return root, np.full_like(root, np.inf), True
        lower, upper = _real_roots(b, linear_b, remaining)
        # A point at zero represents an empty interior when roots do not exist.
        return (
            np.where(np.isfinite(lower), lower, 0.0),
            np.where(np.isfinite(upper), upper, 0.0),
            bool(b > 0),
        )

    def direct_log_interval(self, lower: float, upper: float) -> float:
        """Integrate an interval directly after conditioning on one normal variable."""
        thresholds = np.array([lower, upper])
        finite = np.isfinite(thresholds)
        a, b = self.quadratic
        linear_a, linear_b = self.linear
        points = list(np.arange(-36.0, 37.0, 3.0))
        for threshold in thresholds[finite]:
            # Split where the conditional roots appear, disappear, or cross zero.
            for height in (
                (threshold, threshold + linear_b**2 / (4 * b))
                if b != 0
                else (threshold,)
            ):
                roots = np.roots([a, linear_a, self.constant - height])
                points.extend(
                    float(root.real)
                    for root in roots
                    if np.isreal(root) and abs(root.real) < 40
                )

        def log_integrand(z: float) -> float:
            low, high, interior = self._conditional_roots(thresholds[finite], z)
            if not np.all(finite):
                inside = _log_interval(
                    log_ndtr(low), log_ndtr(high), log_ndtr(-low), log_ndtr(-high)
                )[0]
                outside = np.logaddexp(log_ndtr(low), log_ndtr(-high))[0]
                log_probability = inside if interior == np.isneginf(lower) else outside
            else:
                # Subtract the smaller root interval from the larger one.
                if not interior:
                    low, high = low[::-1], high[::-1]
                left = np.clip(low[0], low[1], high[1])
                right = np.clip(high[0], low[1], high[1])
                lo = np.array([low[1], right])
                hi = np.array([left, high[1]])
                log_probability = np.logaddexp.reduce(
                    _log_interval(
                        log_ndtr(lo), log_ndtr(hi), log_ndtr(-lo), log_ndtr(-hi)
                    )
                )
            return float(log_probability - 0.5 * z**2 - np.log(_NORMALIZATION))

        points = sorted({-40.0, *points, 40.0})
        midpoints = [(left + right) / 2 for left, right in pairwise(points)]
        offset = max(map(log_integrand, points + midpoints))
        if not np.isfinite(offset):
            return -np.inf
        integral, error = quad(
            lambda z: np.exp(log_integrand(z) - offset),
            -40.0,
            40.0,
            points=points[1:-1],
            limit=500,
            epsabs=1e-13,
            epsrel=1e-8,
        )
        if integral <= 0:
            return -np.inf
        log_mass = float(offset + np.log(integral))
        # Bound the contribution omitted by truncating the conditioning normal.
        log_omitted_mass = log_ndtr(-40.0) + np.log(2.0)
        if error > 1e-7 * integral or log_mass < log_omitted_mass - np.log(1e-7):
            raise ValueError(
                "A quadratic bin probability is below reliable integration precision."
            )
        return log_mass

    def expected_information(self, order: int) -> float:
        """Integrate the posterior information for an exact LLR."""
        nodes, weights = roots_hermitenorm(order)
        weights = weights / _NORMALIZATION
        terms = nodes * (self.linear[:, None] + self.quadratic[:, None] * nodes)
        score = terms[0, :, None] + terms[1] + self.constant
        information = _binary_posterior_information(np.tanh(score / 2))
        return float(weights @ information @ weights)


def _polynomial(
    means: FloatArray,
    covariances: FloatArray,
    degree: Literal[1, 2],
) -> tuple[
    FloatArray, FloatArray, complex, tuple[_ScoreDistribution, _ScoreDistribution]
]:
    if means.shape != (2, 2) or covariances.shape != (2, 2, 2):
        raise ValueError(
            "Expected means of shape (2, 2) and covariances of shape (2, 2, 2) in [g, e] order."
        )
    if not np.isfinite(means).all() or not np.isfinite(covariances).all():
        raise ValueError("Gaussian parameters must be finite.")
    transposed = covariances.swapaxes(-1, -2)
    if not np.allclose(covariances, transposed, rtol=1e-12, atol=0):
        raise ValueError("Gaussian covariances must be symmetric.")
    covariances = covariances / 2 + transposed / 2
    try:
        cholesky = np.linalg.cholesky(covariances)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Gaussian covariances must be positive definite.") from exc

    origin = means[0] / 2 + means[1] / 2
    centered = means - origin
    if degree == 1 or np.array_equal(covariances[0], covariances[1]):
        matrix = np.zeros((2, 2))
        linear = np.linalg.solve(
            covariances[0] / 2 + covariances[1] / 2, centered[0] - centered[1]
        )
        constant = float(-0.5 * (linear @ (centered[0] + centered[1])))
    else:
        precision = np.stack(
            [np.linalg.solve(covariance, np.eye(2)) for covariance in covariances]
        )
        matrix = (precision[1] - precision[0]) / 2
        matrix = (matrix + matrix.T) / 2
        terms = (precision @ centered[..., None])[..., 0]
        linear = terms[0] - terms[1]
        log_scales = np.log(np.diagonal(cholesky, axis1=1, axis2=2)).sum(axis=1)
        constant = float(
            0.5 * (centered[1] @ terms[1] - centered[0] @ terms[0])
            + log_scales[1]
            - log_scales[0]
        )

    raw_linear = linear - 2 * (matrix @ origin)
    raw_constant = constant + origin @ (matrix @ origin - linear)
    coefficients = np.r_[raw_linear, raw_constant]
    centered_coefficients = np.r_[linear, constant]
    if degree == 2:
        quadratic = [matrix[0, 0], 2 * matrix[0, 1], matrix[1, 1]]
        coefficients = np.r_[quadratic, coefficients]
        centered_coefficients = np.r_[quadratic, centered_coefficients]
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Gaussian parameters produce non-finite LLR coefficients.")
    if not np.any(matrix) and not np.any(linear):
        raise ValueError("A constant score cannot be split into nonempty intervals.")

    def distribution(mean: FloatArray, chol: FloatArray) -> _ScoreDistribution:
        eigenvalues, eigenvectors = np.linalg.eigh(chol.T @ matrix @ chol)
        projected = eigenvectors.T @ chol.T @ (2 * matrix @ mean + linear)
        # Prefer a linear conditional slice when available. Otherwise choose
        # the coordinate with the more distant quadratic turning point.
        with np.errstate(divide="ignore", invalid="ignore"):
            turning_distances = np.abs(projected / eigenvalues)
        if np.any(projected):
            order = np.argsort(np.nan_to_num(turning_distances, nan=-1.0))
        else:
            order = np.argsort(np.abs(eigenvalues))
        offset = float(mean @ (matrix @ mean + linear) + constant)
        return _ScoreDistribution(eigenvalues[order], projected[order], offset)

    return (
        coefficients,
        centered_coefficients,
        complex(float(origin[0]), float(origin[1])),
        (
            distribution(centered[0], cholesky[0]),
            distribution(centered[1], cholesky[1]),
        ),
    )


def _binary_posterior_information(contrast: FloatArray) -> FloatArray:
    """Return posterior KL divergence from equal priors in bits."""
    square = contrast**2
    # The Taylor expansion avoids subtracting nearly equal O(contrast) terms
    # when the states differ only slightly.
    small = square * (0.5 + square * (1 / 12 + square / 30))
    regular = (xlog1py(1 + contrast, contrast) + xlog1py(1 - contrast, -contrast)) / 2
    return np.where(square < 1e-6, small, regular) / _LOG_2


def _information_contribution(g: FloatArray, e: FloatArray) -> FloatArray:
    total = g + e
    contrast = np.divide(g - e, total, out=np.zeros_like(total), where=total > 0)
    return (total / 2) * _binary_posterior_information(contrast)


def _optimal_partition(
    log_cdf: FloatArray, log_sf: FloatArray, bins: int
) -> NDArray[np.intp]:
    """Return the indices of the optimal ordered partition of the candidate grid."""
    size = len(log_cdf)
    if bins == 1:
        return np.array([0, size - 1], dtype=np.intp)
    if size <= bins:
        raise ValueError(
            "Score resolution is insufficient for the requested number of nonempty bins."
        )
    probs = [
        np.exp(
            _log_interval(
                log_cdf[:, s, None],
                log_cdf[None, :, s],
                log_sf[:, s, None],
                log_sf[None, :, s],
            )
        )
        for s in range(2)
    ]
    costs = _information_contribution(*probs)
    costs[(probs[0] == 0) & (probs[1] == 0)] = -np.inf
    del probs

    # Kurkoski and Yagi, arXiv:1107.5637v2, Sec. IV-B. After placing
    # r bins we need room for bins - r more, so the r-th boundary can
    # only be at indices r through size - 1 - (bins - r), inclusive.
    width = size - bins
    previous = costs[0, 1 : width + 1]
    parents = np.empty((bins - 2, width), dtype=np.intp)
    columns = np.arange(width)
    work = np.empty((width, width)) if bins > 2 else None
    for placed, predecessors in enumerate(parents, start=2):
        start = placed - 1
        transitions = costs[start : start + width, placed : placed + width]
        scores = np.add(transitions.T, previous[None, :], out=work)
        np.argmax(scores, axis=1, out=predecessors)
        previous = scores[columns, predecessors]

    final = previous + costs[bins - 1 : -1, -1]
    best = int(np.argmax(final))
    if not np.isfinite(final[best]):
        raise ValueError(
            "Score resolution is insufficient for the requested number of nonempty bins."
        )
    edges = np.empty(bins + 1, dtype=np.intp)
    edges[0], edges[-1] = 0, size - 1
    edges[-2] = bins - 1 + best
    for placed in range(bins - 2, 0, -1):
        best = parents[placed - 1, best]
        edges[placed] = placed + best
    return edges


def _candidate_edges(
    distributions: tuple[_ScoreDistribution, _ScoreDistribution], resolution: int
) -> FloatArray:
    # Resolve both conditional distributions and the region near the hard
    # boundary, even when the means are separated by many standard deviations.
    deviations = [score.stddev for score in distributions]
    if min(deviations) <= 0 or not np.isfinite(deviations).all():
        raise ValueError("The score variance is outside numerical resolution.")
    locations = [score.mean for score in distributions]
    intervals = [
        np.linspace(mean - 8 * std, mean + 8 * std, resolution + 1)
        for mean, std in zip(locations, deviations, strict=True)
    ]
    intervals.append(
        np.linspace(-6 * min(deviations), 6 * min(deviations), resolution + 1)
    )
    if not all(np.isfinite(grid).all() for grid in intervals):
        raise ValueError("The score range is outside numerical resolution.")
    return np.unique(np.concatenate([[-np.inf, 0.0, np.inf], *intervals]))


def _log_tails(
    distributions: tuple[_ScoreDistribution, _ScoreDistribution], edges: FloatArray
) -> tuple[FloatArray, FloatArray]:
    pairs = [score.log_tails(edges[1:-1]) for score in distributions]
    log_cdf = np.vstack(
        ([-np.inf, -np.inf], np.column_stack([pair[0] for pair in pairs]), [0, 0])
    )
    log_sf = np.vstack(
        ([0, 0], np.column_stack([pair[1] for pair in pairs]), [-np.inf, -np.inf])
    )
    cdf, sf = np.exp(log_cdf), np.exp(log_sf)
    if (
        np.any(np.diff(cdf, axis=0) < -2e-10)
        or np.any(np.diff(sf, axis=0) > 2e-10)
        or not np.allclose(cdf + sf, 1, rtol=0, atol=2e-10)
    ):
        raise ValueError(
            "Score integration returned inconsistent cumulative probabilities."
        )
    return np.maximum.accumulate(log_cdf, axis=0), np.minimum.accumulate(log_sf, axis=0)


def _refine_two_bit_edges(
    distributions: tuple[_ScoreDistribution, _ScoreDistribution],
    candidates: FloatArray,
    indices: NDArray[np.intp],
    cdf: FloatArray,
    sf: FloatArray,
) -> FloatArray:
    """Refine each independently optimized boundary inside its adjacent grid points."""
    edges = candidates[indices].copy()
    for position in (1, 3):
        index = indices[position]
        lower = candidates[index - 1]
        upper = candidates[index + 1]
        if not np.isfinite([lower, upper]).all():
            continue
        left, right = indices[position - 1], indices[position + 1]

        def objective(threshold: float, left: int, right: int) -> float:
            pairs = [score.log_tails(np.array([threshold])) for score in distributions]
            mid_cdf = np.array([pair[0][0] for pair in pairs])
            mid_sf = np.array([pair[1][0] for pair in pairs])
            left_probs = np.exp(_log_interval(cdf[left], mid_cdf, sf[left], mid_sf))
            right_probs = np.exp(_log_interval(mid_cdf, cdf[right], mid_sf, sf[right]))
            return -float(
                _information_contribution(*left_probs)
                + _information_contribution(*right_probs)
            )

        optimum = minimize_scalar(
            objective,
            bounds=(lower, upper),
            args=(int(left), int(right)),
            method="bounded",
            options={"xatol": 1e-8 * (upper - lower)},
        )
        if optimum.success and optimum.fun < objective(
            edges[position], int(left), int(right)
        ):
            edges[position] = optimum.x
    return edges


def _log_softplus_difference(lower: FloatArray, upper: FloatArray) -> FloatArray:
    """Compute log(softplus(upper) - softplus(lower)) for ordered logits."""
    # The difference itself is softplus(t). This form retains information
    # when the logits are far into a tail or are very close together.
    t = (upper - np.maximum(lower, 0)) - np.logaddexp(0, -np.abs(lower))
    t += np.log(-np.expm1(lower - upper))
    return np.where(t < -40, t, np.log(np.logaddexp(0, np.maximum(t, -40))))


def _bin_log_loss(log_probabilities: FloatArray) -> float:
    """Return conditional entropy in bits directly from log bin probabilities."""
    llrs = log_probabilities[:, 0] - log_probabilities[:, 1]
    loss = np.logaddexp(0, np.column_stack((-llrs, llrs)))
    return float(np.sum(np.exp(log_probabilities) * loss) / (2 * _LOG_2))


def _refine_exact_llr_quantizer(
    distributions: tuple[_ScoreDistribution, _ScoreDistribution],
    edges: FloatArray,
    probabilities: FloatArray,
    logs: FloatArray,
    preserve_hard_decision: bool,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Improve a grid solution with continuous, alternating LLR updates."""
    initial_loss = loss = _bin_log_loss(logs)
    best_edges = edges
    current_logs = logs
    best_tails = None
    for _ in range(48):
        llrs = current_logs[:, 0] - current_logs[:, 1]
        lower, upper = llrs[:-1], llrs[1:]
        if not np.all(upper > lower):
            break

        # Winkelbauer and Matz, Eq. (20). At a free boundary the adjacent
        # bins have equal expected log loss under the posterior at that score.
        updated = best_edges.copy()
        updated[1:-1] = _log_softplus_difference(
            lower, upper
        ) - _log_softplus_difference(-upper, -lower)
        if preserve_hard_decision:
            updated[len(updated) // 2] = 0.0
        if not np.all(np.isfinite(updated[1:-1])) or not np.all(np.diff(updated) > 0):
            break
        try:
            candidate_cdf, candidate_sf = _log_tails(distributions, updated)
        except ValueError:
            # A valid grid solution is available if this proposal is unresolved.
            break
        candidate_logs = _log_interval(
            candidate_cdf[:-1], candidate_cdf[1:], candidate_sf[:-1], candidate_sf[1:]
        )
        if not np.isfinite(candidate_logs).all():
            break
        updated_loss = _bin_log_loss(candidate_logs)
        gain = loss - updated_loss
        if gain <= 1e-13:
            break
        best_edges, current_logs, loss = updated, candidate_logs, updated_loss
        best_tails = candidate_cdf, candidate_sf

    if best_tails is not None:
        try:
            refined_probabilities, refined_logs = _bin_probabilities(
                distributions, best_edges, *best_tails
            )
        except ValueError:
            return edges, probabilities, logs
        if _bin_log_loss(refined_logs) < initial_loss:
            return best_edges, refined_probabilities, refined_logs
    return edges, probabilities, logs


def _bin_probabilities(
    distributions: tuple[_ScoreDistribution, _ScoreDistribution],
    edges: FloatArray,
    log_cdf: FloatArray,
    log_sf: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    logs = _log_interval(log_cdf[:-1], log_cdf[1:], log_sf[:-1], log_sf[1:])
    for state, distribution in enumerate(distributions):
        if not distribution.is_linear:
            for index in np.flatnonzero(logs[:, state] < np.log(1e-11)):
                logs[index, state] = distribution.direct_log_interval(
                    float(edges[index]), float(edges[index + 1])
                )
    probabilities = np.exp(logs)
    if not np.allclose(probabilities.sum(axis=0), 1, rtol=0, atol=2e-9):
        raise ValueError("Integrated bin probabilities do not sum to one.")
    if not np.isfinite(logs).all():
        raise ValueError("Quantizer bins lack resolvable likelihoods for both states.")
    return probabilities, logs


def _continuous_information(
    distributions: tuple[_ScoreDistribution, _ScoreDistribution],
) -> float:
    if all(score.is_linear for score in distributions):
        means = np.array([score.mean for score in distributions])
        deviations = np.array([score.stddev for score in distributions])

        def contribution(z: float, state: int) -> float:
            other = 1 - state
            delta = (means[state] - means[other]) / deviations[other]
            relative = (deviations[state] - deviations[other]) / deviations[other]
            ratio = deviations[state] / deviations[other]
            log_scale_ratio = (
                np.log1p(relative) if abs(relative) < 0.5 else np.log(ratio)
            )
            log_ratio = (
                log_scale_ratio
                - 0.5 * relative * (1 + ratio) * z**2
                - delta * ratio * z
                - 0.5 * delta**2
            )
            information = _binary_posterior_information(np.tanh(log_ratio / 2))
            return float(information * np.exp(-0.5 * z**2) / _NORMALIZATION)

        return 0.5 * sum(
            quad(contribution, -12, 12, args=(state,), epsabs=0, epsrel=1e-10)[0]
            for state in range(2)
        )

    previous = -1.0
    for order in (32, 64, 128, 256, 512, 1024):
        information = (
            sum(score.expected_information(order) for score in distributions) / 2
        )
        if abs(information - previous) <= 1e-8 * information:
            return information
        previous = information
    return _continuous_information_from_tails(distributions)


def _continuous_information_from_tails(
    distributions: tuple[_ScoreDistribution, _ScoreDistribution],
) -> float:
    """Integrate exact-LLR posterior information via absolute score tails."""
    # Posterior information is an increasing function of |LLR|. Integrate
    # its derivative times P(|LLR| > t) when IQ-space quadrature misses a
    # narrow transition. The contribution beyond t=48 is below 1e-18 bit.
    boundaries = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 48.0]
    for score in distributions:
        nonzero = score.quadratic != 0
        if np.any(score.linear[~nonzero]):
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            critical = abs(
                score.constant
                - np.sum(score.linear[nonzero] ** 2 / (4 * score.quadratic[nonzero]))
            )
        if 0 < critical < 48:
            boundaries.append(float(critical))
    boundaries = np.unique(boundaries)
    starts = boundaries[:-1, None]
    widths = np.diff(boundaries)[:, None]

    previous = -1.0
    for order in (16, 32, 64, 128, 256):
        nodes, weights = roots_legendre(order)
        points = (starts + widths * (nodes + 1) / 2).ravel()
        cdf, sf = _log_tails(
            distributions, np.r_[-np.inf, -points[::-1], points, np.inf]
        )
        negative = cdf[1 : len(points) + 1][::-1]
        positive = sf[len(points) + 1 : -1]
        tail_mass = (np.exp(negative) + np.exp(positive)).mean(axis=1)
        decay = np.exp(-points)
        derivative = points * decay / ((1 + decay) ** 2 * _LOG_2)
        information = float(
            np.sum((derivative * tail_mass).reshape(-1, order) * widths * weights / 2)
        )
        if abs(information - previous) <= 1e-8 * information:
            return information
        previous = information
    raise ValueError(
        "Continuous mutual information did not converge at the supported quadrature orders."
    )


def analyze_soft_readout(
    means: ArrayLike,
    covariances: ArrayLike,
    *,
    degree: Literal[1, 2] = 2,
    n_bits: int = 2,
    preserve_hard_decision: bool = True,
    plot: bool = False,
) -> SoftReadoutCalibrationResult:
    """
    Calibrate a soft quantizer from two Gaussian components with equal priors.

    Parameters
    ----------
    means
        Gaussian IQ means of shape `(2, 2)`, in state order `[g, e]`.
    covariances
        IQ covariance matrices of shape `(2, 2, 2)`, in the same order.
    degree
        Use a shared covariance for the linear score or the two original
        covariances for the quadratic score. Bin probabilities always use the
        original covariances.
    n_bits
        Total bits, including hard decision when preserved. The candidate-grid
        memory and transition budgets determine feasible sizes.
    preserve_hard_decision
        Fix the middle threshold at zero, assigning zero scores to g.
    plot
        Create and return a diagnostic figure without displaying it.

    Returns
    -------
    SoftReadoutCalibrationResult
        Polynomial, quantization thresholds and LUT in the supplied IQ coordinates.

    Raises
    ------
    ValueError
        Gaussian parameters or options are invalid, or quantization cannot be
        resolved within the numerical or resource budgets.
    TypeError
        `preserve_hard_decision` is not a boolean.

    Notes
    -----
    Dynamic programming chooses the best partition of the score grid. For
    exact LLRs, continuous refinement also updates free boundaries from
    the adjacent bins' LLR values to reduce conditional entropy.
    """
    levels, resolution = _validate_options(degree, n_bits)
    if not isinstance(preserve_hard_decision, bool):
        raise TypeError("preserve_hard_decision must be a bool.")
    if np.iscomplexobj(means) or np.iscomplexobj(covariances):
        raise ValueError("Gaussian means and covariances must be real IQ coordinates.")
    means = np.asarray(means, dtype=float)
    covariances = np.asarray(covariances, dtype=float)
    coefficients, centered_coefficients, origin, distributions = _polynomial(
        means, covariances, degree
    )
    if preserve_hard_decision and levels == 2:
        candidates = np.array([-np.inf, 0.0, np.inf])
    else:
        candidates = _candidate_edges(distributions, resolution)
    cdf, sf = _log_tails(distributions, candidates)
    zero = int(np.searchsorted(candidates, 0.0))
    if preserve_hard_decision:
        left = _optimal_partition(cdf[: zero + 1], sf[: zero + 1], levels // 2)
        right = _optimal_partition(cdf[zero:], sf[zero:], levels // 2)
        indices = np.r_[left[:-1], zero + right]
    else:
        indices = _optimal_partition(cdf, sf, levels)
    edges = candidates[indices]
    exact_llr = degree == 2 or np.array_equal(covariances[0], covariances[1])
    if not exact_llr and preserve_hard_decision and levels == 4:
        edges = _refine_two_bit_edges(distributions, candidates, indices, cdf, sf)
        selected_cdf, selected_sf = _log_tails(distributions, edges)
    else:
        selected_cdf, selected_sf = cdf[indices], sf[indices]
    probabilities, logs = _bin_probabilities(
        distributions, edges, selected_cdf, selected_sf
    )
    if exact_llr and not (preserve_hard_decision and levels == 2):
        edges, probabilities, logs = _refine_exact_llr_quantizer(
            distributions, edges, probabilities, logs, preserve_hard_decision
        )
    if preserve_hard_decision:
        half = levels // 2
        hard_probabilities = np.stack(
            (probabilities[:half].sum(axis=0), probabilities[half:].sum(axis=0))
        )
    else:
        hard_cdf, hard_sf = cdf[[0, zero, -1]], sf[[0, zero, -1]]
        hard_probabilities = np.exp(
            _log_interval(hard_cdf[:-1], hard_cdf[1:], hard_sf[:-1], hard_sf[1:])
        )
    information = float(_information_contribution(*probabilities.T).sum())
    hard_information = float(_information_contribution(*hard_probabilities.T).sum())
    continuous_information = _continuous_information(distributions)
    if information > continuous_information + 2e-8 or (
        preserve_hard_decision and information < hard_information - 2e-9
    ):
        raise ValueError(
            "Integrated mutual information violates the expected quantization bounds."
        )
    llr_values = logs[:, 0] - logs[:, 1]
    thresholds = edges[1:-1]
    # Keep the export coefficients consistent with the centered evaluator.
    coefficients.setflags(write=False)
    centered_coefficients.setflags(write=False)
    result = SoftReadoutCalibrationResult(
        degree,
        int(n_bits),
        preserve_hard_decision,
        coefficients,
        thresholds,
        llr_values,
        probabilities,
        information,
        hard_information,
        continuous_information,
        _iq_origin=origin,
        _centered_coefficients=centered_coefficients,
    )
    if plot:
        return replace(
            result, figure=_make_figure(result, means, covariances, distributions)
        )
    return result


def calibrate_soft_readout(
    exp: Experiment,
    target: str,
    *,
    degree: Literal[1, 2] = 2,
    n_bits: int = 2,
    preserve_hard_decision: bool = True,
    plot: bool = True,
) -> SoftReadoutCalibrationResult:
    """
    Calibrate soft readout for a qubit using its active GMM classifier.

    Parameters
    ----------
    exp
        Experiment with a fitted or loaded GMM classifier.
    target
        Qubit label in `exp.classifiers`.
    degree
        Polynomial degree of the score, 1 or 2.
    n_bits
        Total bits in each quantized output.
    preserve_hard_decision
        Preserve the sign of this calibration's score in the bin index.
    plot
        Display and return a diagnostic figure.

    Returns
    -------
    SoftReadoutCalibrationResult
        In-memory parameters for the original integrated measurement IQ.

    Raises
    ------
    ValueError
        The target has no fitted GMM with valid g/e components, or its score
        cannot be quantized using the requested parameters.

    Notes
    -----
    This uses the g and e Gaussian components with equal priors and requires
    no measurements or fitting. A third component is excluded. The score
    models the fitted Gaussians and does not correct readout-induced transitions.
    """
    classifier = exp.classifiers.get(target)
    if not isinstance(classifier, StateClassifierGMM):
        raise ValueError(f"Target {target!r} needs a fitted GMM classifier.")  # noqa: TRY004
    means, covariances = _gaussians_from_classifier(classifier)
    result = analyze_soft_readout(
        means,
        covariances,
        degree=degree,
        n_bits=n_bits,
        preserve_hard_decision=preserve_hard_decision,
        plot=plot,
    )
    if result.figure is not None:
        viz.show_figure(result.figure, filename=f"soft_readout_{target}")
    return result


def _make_figure(
    result: SoftReadoutCalibrationResult,
    means: FloatArray,
    covariances: FloatArray,
    distributions: tuple[_ScoreDistribution, _ScoreDistribution],
) -> go.Figure:
    thresholds = result.thresholds
    llr_values = result.llr_values
    probabilities = result.conditional_probabilities
    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "IQ Gaussian contours",
            "Conditional score CDF",
            "Quantized LLR",
            "Conditional bin probabilities",
        ),
    )
    spreads = 4 * np.sqrt(np.diagonal(covariances, axis1=1, axis2=2))
    i = np.linspace(
        np.min(means[:, 0] - spreads[:, 0]), np.max(means[:, 0] + spreads[:, 0]), 121
    )
    q = np.linspace(
        np.min(means[:, 1] - spreads[:, 1]), np.max(means[:, 1] + spreads[:, 1]), 121
    )
    # Include both Gaussian modes so their relative peak density is sampled.
    i = np.unique(np.r_[i, means[:, 0]])
    q = np.unique(np.r_[q, means[:, 1]])
    grid_i, grid_q = np.meshgrid(i, q)
    points = np.stack((grid_i, grid_q), axis=-1)
    sampled = np.linspace(0, len(thresholds) - 1, min(15, len(thresholds)), dtype=int)
    score_min = min(
        float(thresholds[0]), *(d.mean - 4 * d.stddev for d in distributions)
    )
    score_max = max(
        float(thresholds[-1]), *(d.mean + 4 * d.stddev for d in distributions)
    )
    scores = np.linspace(score_min, score_max, 241)
    for state, (label, color, distribution) in enumerate(
        zip(("g", "e"), ("#1769aa", "#d35729"), distributions, strict=True)
    ):
        covariance = covariances[state]
        chol = np.linalg.cholesky(covariance / 2 + covariance.T / 2)
        offsets = (points - means[state]).reshape(-1, 2)
        whitened = np.linalg.solve(chol, offsets.T)
        relative_density = np.exp(-0.5 * np.sum(whitened**2, axis=0)).reshape(
            grid_i.shape
        )
        figure.add_trace(
            go.Contour(
                x=i,
                y=q,
                z=relative_density,
                contours=dict(start=0.15, end=0.9, size=0.25, coloring="none"),
                line=dict(color=color),
                showscale=False,
                name=label,
                showlegend=True,
            ),
            row=1,
            col=1,
        )
        log_cdf, _ = distribution.log_tails(scores)
        figure.add_trace(
            go.Scatter(
                x=scores,
                y=np.exp(log_cdf),
                name=label,
                line=dict(color=color),
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        figure.add_trace(
            go.Bar(
                x=np.arange(len(llr_values)),
                y=probabilities[:, state],
                marker_color=color,
                name=label,
                showlegend=False,
            ),
            row=2,
            col=2,
        )
    score_grid = result.compute_llr(grid_i + 1j * grid_q)
    for threshold in np.unique(np.r_[thresholds[sampled], 0]):
        color = "black" if threshold == 0 else "gray"
        figure.add_trace(
            go.Contour(
                x=i,
                y=q,
                z=score_grid,
                contours=dict(type="constraint", operation="=", value=threshold),
                line=dict(color=color, width=2 if threshold == 0 else 1),
                showscale=False,
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        figure.add_shape(
            type="line",
            xref="x2",
            yref="y2 domain",
            x0=threshold,
            x1=threshold,
            y0=0,
            y1=1,
            line=dict(color=color, dash="solid" if threshold == 0 else "dot"),
        )
    figure.add_trace(
        go.Scatter(
            x=np.r_[score_min, thresholds, score_max],
            y=np.r_[llr_values, llr_values[-1]],
            line=dict(shape="hv"),
            name="LLR LUT",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    figure.update_xaxes(title_text="I", row=1, col=1)
    figure.update_yaxes(title_text="Q", row=1, col=1, scaleanchor="x")
    figure.update_xaxes(title_text="Score", row=1, col=2)
    figure.update_xaxes(title_text="Score", row=2, col=1)
    figure.update_yaxes(title_text="Quantized LLR", row=2, col=1)
    figure.update_xaxes(title_text="Bin index", row=2, col=2)
    figure.update_yaxes(title_text="Probability", row=2, col=2)
    figure.update_layout(
        title=f"Mutual information (bit) · quantized {result.mutual_information:.5f} · hard {result.hard_mutual_information:.5f} · continuous {result.continuous_mutual_information:.5f}",
        height=740,
        barmode="group",
    )
    return figure
