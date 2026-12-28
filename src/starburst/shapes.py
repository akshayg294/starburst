"""What a star and a streak look like in a frame, and filters made from these shapes.

A star is a point, but the lens and the air spread its light over a few pixels, in the form of a
two-dimensional Gaussian. A streak is a point that moved during the exposure: a line segment
blurred by the same Gaussian. The lens stretches stars more towards the edge of the frame, so the
Gaussian depends on the position. The class ``Psf`` holds this dependence. (PSF stands for point
spread function, the usual name for the shape of a point of light.)
"""

from typing import NamedTuple

import cv2
import numpy as np
import polars as pl
from scipy.special import ndtr

from starburst.config import Shape

FWHM = 2.3548


def trail(
    dx: np.ndarray, dy: np.ndarray, angle: float, length: float, cov: np.ndarray
) -> np.ndarray:
    """Brightness of a line segment blurred by the shape of a star, at the given offsets from its
    middle.

    The result can be written down exactly. Across the line it is a Gaussian. Along the line it is
    the difference of two Gaussian cumulative distributions, one for each end. The covariance
    matrix ``cov`` gives the shape of the star, which may be stretched in any direction. The peak
    is scaled to 1. A segment of length 0 is a star.

    ``dx`` and ``dy`` are offsets in pixels, in arrays of any shape. ``angle`` is in radians.
    """
    inverse, axis = np.linalg.inv(cov), np.array([np.cos(angle), np.sin(angle)])
    offset = np.stack([dx, dy], -1)
    along = axis @ inverse @ axis
    cross = offset @ inverse @ axis
    root, half = np.sqrt(along), max(length / 2, 0.01)
    ends = ndtr(root * (half - cross / along)) - ndtr(root * (-half - cross / along))
    square = ((offset @ inverse) * offset).sum(-1) - cross**2 / along
    return np.exp(-square / 2) * ends / (2 * ndtr(root * half) - 1)


def trail_snr(
    snr: np.ndarray, x: float, y: float, angle: float, length: float, cov: np.ndarray
) -> float:
    """Measure the SNR of a trail at a given place, with a filter of exactly its shape.

    Every pixel near the trail is weighted by the brightness that the trail should have there.
    The weighted sum, divided by the length of the weight vector, has a noise of 1. That makes
    it the highest SNR that any weighting can reach.
    """
    reach = length / 2 + 4 * np.sqrt(np.diag(cov).max())
    left, top = max(0, int(x - reach)), max(0, int(y - reach))
    window = snr[top : int(y + reach) + 2, left : int(x + reach) + 2]
    rows, columns = np.indices(window.shape)
    template = trail(columns + left - x, rows + top - y, angle, length, cov)
    return (window * template).sum() / np.linalg.norm(template)


def distance_to(points: np.ndarray, x: float, y: float, angle: float, length: float) -> np.ndarray:
    """Distance in pixels from each point to a line segment with its middle at (``x``, ``y``).

    Beyond an end of the segment, the distance to that end counts. ``points`` has one row per
    point.
    """
    axis, offset = np.array([np.cos(angle), np.sin(angle)]), points - (x, y)
    along = np.clip(offset @ axis, -length / 2, length / 2)
    return np.hypot(*(offset - along[:, None] * axis).T)


def polynomial(points: np.ndarray, order: int) -> np.ndarray:
    """All products u^i v^j with i + j <= ``order`` for the points (u, v), one row per point.

    These are the terms of a polynomial of two variables. A least-squares fit on them describes
    anything that changes smoothly over the frame.
    """
    u, v = points.T
    return np.stack([u**i * v**j for i in range(order + 1) for j in range(order + 1 - i)], 1)


def star_filter(snr: np.ndarray, sigma: float) -> np.ndarray:
    """Matched filter for stars: how much does the surrounding of each pixel look like a star?

    Each pixel becomes the sum of its neighbours, weighted by the shape of a star with the width
    ``sigma``. The weights are scaled so that noise with a standard deviation of 1 still has 1
    afterwards. The result is therefore the SNR of a star at each place, with all of its light
    added up, instead of the SNR of a single pixel.
    """
    kernel = cv2.getGaussianKernel(2 * int(np.ceil(4 * sigma)) + 1, sigma, cv2.CV_32F)
    kernel /= np.linalg.norm(kernel)
    return cv2.sepFilter2D(snr, -1, kernel, kernel)


def find_peaks(image: np.ndarray, threshold: float, radius: int) -> np.ndarray:
    """Positions (x, y) of all pixels above the threshold that are the largest within ``radius``
    pixels.
    """
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return np.argwhere((image > threshold) & (image >= cv2.dilate(image, disc)))[:, ::-1]


def measure_shapes(
    snr: np.ndarray, peaks: np.ndarray, radius: int, rounds: int
) -> tuple[np.ndarray, np.ndarray]:
    """Measure the exact middle and the shape of the light at each peak.

    The middle and the spread of the light could be computed as plain averages over the pixels, but
    then the noise far from the star would dominate. So each pixel is weighted with a Gaussian that
    sits on the star. The first weighted average gives a better Gaussian, which gives a better
    average. After ``rounds`` rounds the Gaussian has the position and the shape of the star.

    ``peaks`` are whole pixels (x, y), and the light is taken from a square of ``radius`` pixels
    around each. Returns the middle and the covariance matrix of each star. Both are NaN where the
    Gaussian became too large, too small or moved away, which happens on noise.
    """
    steps = np.arange(-radius, radius + 1)
    grid = np.stack(np.meshgrid(steps, steps), -1).astype(float)
    last = np.array(snr.shape[::-1])[:, None, None] - 1
    columns, rows = np.clip(peaks.T[:, :, None] + steps, 0, last)
    stamps = snr[rows[:, :, None], columns[:, None, :]].astype(float)
    shift, cov = np.zeros((len(peaks), 2)), np.tile(2.5 * np.eye(2), (len(peaks), 1, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(rounds):
            offset = grid - shift[:, None, None]
            square = np.einsum("nija,nab,nijb->nij", offset, np.linalg.inv(cov), offset)
            weight = stamps * np.exp(-square / 2)
            weight /= weight.sum((1, 2), keepdims=True)
            shift = shift + 2 * np.einsum("nij,nija->na", weight, offset)
            cov = 2 * np.einsum("nij,nija,nijb->nab", weight, offset, offset)
            size = np.trace(cov, axis1=1, axis2=2)
            fine = (np.linalg.det(cov) > 0.09) & (size > 0) & (size < 60)
            fine &= np.abs(shift).max(1) < radius / 2
            shift[~fine], cov[~fine] = np.nan, np.nan
    return peaks + shift, cov


class Psf(NamedTuple):
    """The shape of a star at every place of one frame.

    ``size`` is (width, height) of the frame in pixels. ``coefficients`` are those of three
    polynomials of the given ``order`` over the frame, one for each number of the covariance
    matrix: the spread along x, the product term, and the spread along y.
    """

    size: np.ndarray
    order: int
    coefficients: np.ndarray

    def cov(self, points: np.ndarray) -> np.ndarray:
        """Covariance matrix of a star at each point (x, y), in square pixels."""
        unit = 2 * np.atleast_2d(points) / self.size - 1
        terms = polynomial(unit, int(self.order)) @ self.coefficients
        return terms[:, [0, 1, 1, 2]].reshape(-1, 2, 2)

    def fwhm(self, points: np.ndarray) -> np.ndarray:
        """Width of a star at each point: the diameter at half of the peak brightness, in
        pixels.
        """
        return FWHM * np.linalg.det(self.cov(points)) ** 0.25

    def stretch(self, objects: pl.DataFrame) -> pl.Series:
        """Length of each object in star widths. A streak shorter than about two is hard to tell
        apart.
        """
        return objects["length"] / pl.Series(self.fwhm(objects.select("x", "y").to_numpy()))

    @property
    def sigma(self) -> float:
        """Typical standard deviation of a star in this frame, in pixels: the median over a
        grid.
        """
        x, y = np.meshgrid(np.linspace(0, self.size[0], 13), np.linspace(0, self.size[1], 9))
        return float(np.median(self.fwhm(np.column_stack([x.ravel(), y.ravel()]))) / FWHM)


def fit_psf(snr: np.ndarray, cfg: Shape) -> Psf:
    """Measure how the shape of a star depends on its position in one frame.

    Bright stars are measured one by one, and a polynomial is fitted through their shapes. Stars
    that may be saturated or cut off by the edge are left out. Double stars and streaks have
    unusual shapes. They are removed in four rounds, each of which drops what is far from the last
    fit.
    """
    size = np.array(snr.shape[::-1])
    peaks = find_peaks(star_filter(snr, cfg.first_sigma), cfg.star_snr[0], cfg.stamp_radius)
    value = snr[peaks[:, 1], peaks[:, 0]]
    inside = ((peaks > cfg.border_px) & (peaks < size - cfg.border_px)).all(1)
    peaks = peaks[inside & (value > cfg.star_snr[0] / 4) & (value < cfg.star_snr[1])]
    centres, cov = measure_shapes(snr, peaks, cfg.stamp_radius, cfg.rounds)
    good = np.isfinite(cov).all((1, 2))
    terms, values = polynomial(2 * centres / size - 1, cfg.order), cov.reshape(-1, 4)[:, [0, 1, 3]]
    coefficients = np.empty(0)
    for _ in range(4):
        coefficients = np.linalg.lstsq(terms[good], values[good])[0]
        error = np.abs(values - terms @ coefficients)
        good = (error < 3 * 1.4826 * np.median(error[good], 0)).all(1)
    return Psf(size, cfg.order, coefficients)
