"""From raw counts to an image in units of the noise.

A raw pixel value says little by itself: 9 counts can be plain sky in one frame and a star in
another. After this module every pixel holds a signal-to-noise ratio (SNR), the distance from the
local sky level divided by the local noise. A value of 5 then means the same in every part of every
frame, so one threshold works everywhere and a network sees similar inputs in all frames.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from astropy.io import fits
from scipy.ndimage import distance_transform_edt, median_filter
from scipy.special import ndtr, ndtri

from starburst.config import Sky as SkyConfig


class Sky(NamedTuple):
    """Level and noise of the empty sky on a coarse mesh, one value per cell.

    ``mean`` and ``sigma`` describe the light before the camera rounds it to whole numbers and cuts
    it off at zero. ``level`` and ``noise`` describe the stored pixel values after that. All are in
    counts. The first pair is needed to add synthetic light, the second to compute the SNR.
    """

    mean: np.ndarray
    sigma: np.ndarray
    level: np.ndarray
    noise: np.ndarray


def read_header(path: Path) -> tuple[str, datetime]:
    """Read the serial number of the camera and the start of the exposure (UTC) of one frame.

    These are the only header fields that are used. The fields for the pointing hold placeholders.
    """
    header = fits.getheader(path)
    return header["SERIAL"], datetime.fromisoformat(header["DATE-OBS"]).replace(tzinfo=UTC)


def read_pixels(path: Path) -> np.ndarray:
    """Read the pixels of one frame as 16-bit whole numbers, with rows first.

    Raises an error if the file holds anything else, because the noise measurement relies on whole
    numbers.
    """
    pixels = np.ascontiguousarray(fits.getdata(path))
    if pixels.dtype != np.uint16 or pixels.ndim != 2:
        raise ValueError(f"{path.name}: expected a 16-bit image, got {pixels.dtype}")
    return pixels


def fit_sky(pixels: np.ndarray, cfg: SkyConfig) -> Sky:
    """Measure the level and the noise of the sky in every mesh cell.

    In most of these frames the noise is smaller than one count. Nearly all sky pixels then hold
    one of three whole numbers, and the usual robust estimate (the median absolute deviation)
    returns 0 or 1.5 whatever the true noise is.

    The shares of the pixels at or below each number k still hold the answer. If the light has a
    Gaussian distribution before it is rounded, the probit of that share (the inverse of the
    Gaussian cumulative distribution) is a straight line in k + 0.5. One over its slope is the
    noise, and the line crosses zero at the mean.

    The shares are computed for ``cfg.steps`` values of k. The line is fitted in every cell, and
    the values of k that are measured best get the highest weight. Cells without a usable line, for
    example under a very bright star, take the values of the nearest good cell. A median over 3 x 3
    cells removes single outliers. The last step works out what rounding and the cut at zero do to
    the mean and the noise.
    """
    height, width = pixels.shape
    cells = (round(width / cfg.mesh_px), round(height / cfg.mesh_px))
    top = max(2, np.quantile(pixels[::7, ::7], cfg.top_quantile))
    steps = np.unique(np.linspace(0, top, cfg.steps).astype(int))
    below = np.stack(
        [
            cv2.resize((pixels <= k).astype(np.float32), cells, interpolation=cv2.INTER_AREA)
            for k in steps
        ]
    )
    usable = (below > cfg.usable_share[0]) & (below < cfg.usable_share[1])
    below, edge = np.where(usable, below, 0.5), steps[:, None, None] + 0.5
    probit = ndtri(below)
    weight = usable * np.exp(-(probit**2)) / (below * (1 - below))
    with np.errstate(invalid="ignore", divide="ignore"):
        weight /= weight.sum(0)
        x, y = (weight * edge).sum(0), (weight * probit).sum(0)
        sigma = (weight * (edge - x) ** 2).sum(0) / (weight * (edge - x) * (probit - y)).sum(0)
    bad = (usable.sum(0) < 2) | ~(sigma > 0)
    nearest = distance_transform_edt(bad, return_distances=False, return_indices=True)
    mean, sigma = (
        cv2.medianBlur(mesh[tuple(nearest)].astype(np.float32), 3)
        for mesh in (x - y * sigma, sigma)
    )
    counts = np.arange((mean + 8 * sigma).max())[:, None, None]
    above = ndtr((mean - counts - 0.5) / sigma)
    level = above.sum(0)
    noise = np.sqrt(((2 * counts + 1) * above).sum(0) - level**2)
    return Sky(mean, sigma, level.astype(np.float32), noise.astype(np.float32))


def to_snr(pixels: np.ndarray, cfg: SkyConfig, sky: Sky | None = None) -> np.ndarray:
    """Turn raw counts into an SNR image.

    1. Subtract the sky level and divide by the noise, both interpolated between the mesh cells.
    2. Remove stripes. The electronics add a small offset to whole rows and columns. The offset is
       the mean of a row or column, compared with the median of its neighbours. Bright pixels are
       cut at ``cfg.stripe_clip`` before, so that stars do not count.
    3. Replace hot pixels by the median of their neighbourhood. A hot pixel is bright but has dark
       neighbours. Light from the sky is always spread over several pixels.

    ``sky`` can be given if it has been measured already.
    """
    sky = sky or fit_sky(pixels, cfg)
    level, noise = (cv2.resize(mesh, pixels.shape[::-1]) for mesh in (sky.level, sky.noise))
    snr = (pixels - level) / noise
    for axis in (1, 0):
        offset = np.clip(snr, -cfg.stripe_clip, cfg.stripe_clip).mean(axis)
        snr -= np.expand_dims(offset - median_filter(offset, cfg.stripe_window), axis)
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32) / 4
    hot = (snr > cfg.hot_snr) & (cv2.filter2D(snr, -1, cross) < cfg.hot_ratio * snr)
    snr[hot] = cv2.medianBlur(snr, 3)[hot]
    return snr
