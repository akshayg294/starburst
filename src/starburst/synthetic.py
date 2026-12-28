"""Synthetic stars and streaks, recorded the way the camera would have recorded them.

They serve two purposes. The networks see far more streaks in training than the frames contain. And
because place and brightness of each synthetic object are known, they show how many faint streaks a
detector misses, which real frames without labels cannot show.
"""

import numpy as np
import polars as pl
from scipy.spatial import KDTree
from scipy.special import ndtr, ndtri

from starburst.config import Synthetic
from starburst.preprocess import Sky, cv2
from starburst.shapes import Psf, trail


def draw_objects(
    psf: Psf, occupied: np.ndarray, cfg: Synthetic, rng: np.random.Generator
) -> pl.DataFrame:
    """Choose random places, brightness and shapes for the synthetic objects of one frame.

    The objects keep ``cfg.min_gap_px`` pixels away from each other and from the points
    ``occupied`` by real objects, so that every synthetic object can be found on its own. SNR
    values are spread evenly on a logarithmic scale, which gives as many objects between 5 and 10
    as between 50 and 100.

    Returns one row per object with ``label``, ``x``, ``y``, ``snr``, ``length``, ``angle``, and
    two properties of streaks only: ``blur``, the width compared with a star, and ``slope``, how
    much brighter one end is than the other.
    """
    count, points = cfg.blobs + cfg.streaks, np.empty((0, 2))
    while len(points) < count:
        fresh = rng.uniform(cfg.border_px, psf.size - cfg.border_px, (2 * count, 2))
        fresh = fresh[KDTree(np.vstack([occupied, points])).query(fresh)[0] > cfg.min_gap_px]
        clash = KDTree(fresh).query_pairs(cfg.min_gap_px, output_type="ndarray")
        points = np.vstack([points, np.delete(fresh, np.unique(clash[:, 1]), 0)])[:count]
    streak = np.arange(count) >= cfg.blobs
    streak_snr, blob_snr = (
        np.exp(rng.uniform(*np.log(limits), count)) for limits in (cfg.streak_snr, cfg.blob_snr)
    )
    return pl.DataFrame(
        {
            "label": np.where(streak, "streak", "blob"),
            "x": points[:, 0],
            "y": points[:, 1],
            "snr": np.where(streak, streak_snr, blob_snr),
            "length": streak * rng.uniform(*cfg.length_px, count),
            "angle": streak * np.radians(rng.uniform(0, 180, count)),
            "blur": np.where(streak, rng.uniform(*cfg.blur, count), 1),
            "slope": streak * rng.uniform(-cfg.slope, cfg.slope, count),
        }
    )


def add_objects(
    pixels: np.ndarray, sky: Sky, objects: pl.DataFrame, psf: Psf, rng: np.random.Generator
) -> np.ndarray:
    """Add the objects to a raw frame and return the changed frame, again in whole counts.

    The light cannot simply be added to the stored pixels, because these were rounded and cut off
    at zero. A sky pixel of 2 may have been 1.6 or 2.4, and a faint object can decide which way it
    is rounded. So for each pixel under an object the function

    1. draws the value that the pixel may have had before rounding, from the measured distribution
       of the sky at that place,
    2. adds the light of the object, and random noise for that light. Light arrives as single
       photons, so more light brings more noise. How much is read off the frame itself: the noise
       of the sky grows with its level in the same way.
    3. rounds to whole counts and cuts off at zero and at the highest count in the frame.

    ``objects`` comes from ``draw_objects`` and ``sky`` from ``preprocess.fit_sky``.
    """
    signal = np.zeros(pixels.shape, np.float32)
    blur = objects["blur"].to_numpy()[:, None, None]
    shapes = psf.cov(objects.select("x", "y").to_numpy()) * blur**2
    for item, cov in zip(objects.iter_rows(named=True), shapes, strict=True):
        centre, half = np.array([item["x"], item["y"]]), item["length"] / 2
        reach = half + 4.5 * np.sqrt(np.diag(cov).max())
        left, top = np.maximum(centre - reach, 0).astype(int)
        right, bottom = np.minimum((centre + reach).astype(int) + 2, psf.size)
        dy, dx = np.mgrid[top:bottom, left:right] - centre[::-1, None, None]
        light = trail(dx, dy, item["angle"], item["length"], cov)
        if half:
            along = dx * np.cos(item["angle"]) + dy * np.sin(item["angle"])
            light *= 1 + item["slope"] * np.clip(along / half, -1, 1)
        signal[top:bottom, left:right] += item["snr"] * light / np.linalg.norm(light)

    lit = signal > 0.01
    mean, sigma, noise = (
        cv2.resize(mesh, pixels.shape[::-1])[lit].astype(float)
        for mesh in (sky.mean, sky.sigma, sky.noise)
    )
    counts, light = pixels[lit].astype(float), signal[lit] * noise
    low = np.where(counts == 0, 0, ndtr((counts - 0.5 - mean) / sigma))
    high, chance = ndtr((counts + 0.5 - mean) / sigma), rng.random(len(counts))
    value = mean + sigma * ndtri(np.clip(low + chance * (high - low), 1e-300, 1 - 1e-16))
    value = np.where(high - low > 1e-9, value, counts + chance - 0.5)
    noise_per_count = max(np.polyfit(sky.mean.ravel(), sky.sigma.ravel() ** 2, 1)[0], 0)
    value += light + np.sqrt(noise_per_count * light) * rng.standard_normal(len(light))
    result = pixels.copy()
    result[lit] = np.clip(np.rint(value), 0, max(pixels.max(), 1)).astype(pixels.dtype)
    return result
