"""Which stars must be in a frame, where they must be, and how bright they must look.

The frames come without labels, but the sky is known: the Gaia and Hipparcos catalogues list
every star that these cameras can see. This module turns that into an answer key in four steps.

1. ``download_catalogue`` fetches the stars once and stores them in one file.
2. ``measure_camera`` finds out where each camera looks. The headers do not say it: they give
   0 for right ascension and declination. The cameras do not move, so the drift of the stars
   from frame to frame reveals it.
3. ``solve_plate`` places every catalogue star on the pixels of one frame, to about half a pixel.
4. ``expected_stars`` predicts how bright each of these stars must look in that frame.
"""

import io
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import pairwise, product
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import polars as pl
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from starburst.config import Stars
from starburst.shapes import Psf, polynomial

TURN_PER_DAY = 360.98564736629
GAIA = """SELECT ra, dec, pmra, pmdec, phot_g_mean_mag AS magnitude, bp_rp AS colour
FROM gaiadr3.gaia_source WHERE phot_g_mean_mag < {faintest}
AND ra >= {west} AND ra < {east} AND dec >= {south} AND dec < {north}"""
HIPPARCOS = """SELECT ra, dec, pm_ra AS pmra, pm_de AS pmdec, hp_mag AS magnitude, b_v AS colour
FROM public.hipparcos_newreduction WHERE hp_mag < {faintest} AND dec >= {south}"""


class Camera(NamedTuple):
    """Direction and orientation of a camera that is fixed to the ground.

    ``hour_angle`` is the angle in degrees between the meridian and the point of the sky in the
    middle of the image. It is constant for a camera that does not move, whereas the right
    ascension grows with time. ``dec`` is the declination of that point in degrees. ``east`` is
    the direction of east on the image, as a unit vector (x, y). ``scale`` is the size of a pixel
    on the sky in arcseconds.
    """

    hour_angle: float
    dec: float
    east: tuple[float, float]
    scale: float


def _query(text: str, epoch: float, cfg: Stars) -> pl.DataFrame:
    """Send one query to the Gaia archive and return its rows.

    ``epoch`` is the year for which the catalogue gives its positions. It is added as a column,
    because stars move a little and the two catalogues use different years.

    The archive is often busy and then answers with an error, so a failed query is repeated after
    each of the waits in ``cfg.retry_s``. It also cuts long answers off without saying so. An
    answer that reaches the row limit therefore raises an error here.
    """
    fields = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": text}
    for wait in (*cfg.retry_s, None):
        try:
            with urlopen(cfg.archive, urlencode(fields).encode(), timeout=300) as answer:
                table = pl.read_csv(io.BytesIO(answer.read()), infer_schema=False)
            break
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)
    if len(table) >= cfg.max_rows:
        raise ValueError(f"the archive returned {len(table)} rows and may have left some out")
    return table.cast(pl.Float64).with_columns(epoch=pl.lit(epoch))


def download_catalogue(path: Path, cfg: Stars) -> None:
    """Download all stars that the cameras can see and write them to ``path``.

    Gaia is complete for faint stars but lacks some of the brightest, so Hipparcos fills those in.
    A Hipparcos star is added only if no bright Gaia star lies within ``same_star_deg`` of it.
    Gaia is queried in boxes of right ascension and declination to stay below the row limit.

    The file has one row per star: position ``ra`` and ``dec`` in degrees, yearly motion ``pmra``
    and ``pmdec`` in thousandths of an arcsecond, ``magnitude`` (smaller is brighter), ``colour``
    (larger is redder) and the ``epoch`` of the position. Unknown motions and colours become 0.
    """
    boxes = product(range(0, 360, cfg.box_deg), pairwise(cfg.dec_edges))
    texts = [
        GAIA.format(faintest=cfg.faintest, west=ra, east=ra + cfg.box_deg, south=low, north=high)
        for ra, (low, high) in boxes
    ]
    with ThreadPoolExecutor(4) as threads:
        gaia = pl.concat(threads.map(lambda text: _query(text, 2016.0, cfg), texts))
    text = HIPPARCOS.format(faintest=cfg.bright, south=cfg.dec_edges[0])
    hipparcos = _query(text, 1991.25, cfg)

    squeeze = np.cos(np.radians(np.mean(cfg.dec_edges)))
    flat = [pl.col("ra") * squeeze, "dec"]
    bright = gaia.filter(pl.col("magnitude") < cfg.bright + 1)
    distance, _ = KDTree(bright.select(flat)).query(hipparcos.select(flat))
    stars = pl.concat([gaia, hipparcos.filter(distance > cfg.same_star_deg)])
    path.parent.mkdir(parents=True, exist_ok=True)
    stars.fill_nan(0).fill_null(0).write_parquet(path)
    print(f"{len(stars)} catalogue stars written to {path}")


def _on_sky(stars: pl.DataFrame, year: float, centre: tuple[float, float]) -> np.ndarray:
    """Project the stars onto a plane that touches the sky at ``centre`` (right ascension, dec).

    A camera maps the sky onto its flat sensor in the same way, so plane and pixels differ only
    by a shift, a rotation, a scale and the distortion of the lens. The stars are first moved to
    where they are in ``year``. Returns one (east, north) pair per star, in radians, and NaN for
    stars more than about 10 degrees away.
    """
    ra, dec, pmra, pmdec, epoch = (
        stars[c].to_numpy() for c in ("ra", "dec", "pmra", "pmdec", "epoch")
    )
    moved = (year - epoch) / 3.6e6
    ra, dec0 = np.radians(ra + pmra * moved / np.cos(np.radians(dec)) - centre[0]), centre[1]
    dec, dec0 = np.radians(dec + pmdec * moved), np.radians(dec0)
    depth = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra)
    east = np.cos(dec) * np.sin(ra)
    north = np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra)
    plane = np.stack([east, north], 1) / np.where(depth > 0.8, depth, np.nan)[:, None]
    return np.where(np.hypot(*plane.T)[:, None] < 0.18, plane, np.nan)


def _first_guess(
    stars: pl.DataFrame, camera: Camera, when: datetime, size: np.ndarray, cfg: Stars
) -> tuple[np.ndarray, np.ndarray]:
    """Rough pixel positions of the stars at the time ``when``, from the camera's direction alone.

    The right ascension in the middle of the image is the local sidereal time minus the hour
    angle. The sidereal time follows from the clock and the longitude of the site. Returns the
    positions on the plane of ``_on_sky`` and on the image. ``size`` is (width, height).
    """
    days = (when - datetime(2000, 1, 1, 12, tzinfo=UTC)).total_seconds() / 86400
    sidereal = 280.46061837 + TURN_PER_DAY * days + cfg.longitude_deg
    year = when.year + when.timetuple().tm_yday / 365.25
    plane = _on_sky(stars, year, ((sidereal - camera.hour_angle) % 360, camera.dec))
    c, s = camera.east
    turned = plane @ np.array([[c, s], [-s, c]])
    return plane, turned / np.radians(camera.scale / 3600) + size / 2


def _vote(
    found: np.ndarray, expected: np.ndarray, reach: float, step: float
) -> tuple[float, np.ndarray]:
    """Shift that brings the most ``expected`` points onto ``found`` points.

    Every pair of points votes for the shift between them. Wrong pairs spread their votes over
    all shifts, whereas right pairs agree on one. Shifts are counted in squares of ``step`` pixels
    up to ``reach`` pixels. Returns the number of votes for the winner, and the winning shift.
    """
    gaps = (found[:, None] - expected).reshape(-1, 2)
    gaps = gaps[(np.abs(gaps) < reach).all(1)]
    edges = np.arange(-reach, reach + 1, step)
    votes, *_ = np.histogram2d(*gaps.T, bins=(edges, edges))
    winner = np.unravel_index(votes.argmax(), votes.shape)
    return votes.max(), edges[np.array(winner)] + step / 2


def _measure_drift(
    seconds: np.ndarray, points: list[np.ndarray], size: np.ndarray, cfg: Stars
) -> tuple[complex, float]:
    """How the stars move across the image of a fixed camera, from several frames of it.

    ``seconds`` holds the time of each frame and ``points`` its brightest stars. The frame that
    is followed by most others within ``drift_s`` seconds is the start. The first of the later
    frames gives a rough shift by vote. Each further frame then sharpens the result, since the
    same error in pixels matters less over a longer time.

    Positions are written as complex numbers x + iy, counted from the middle of the image, so
    that "turn by an angle and shift" is one multiplication and one addition. Returns the speed
    in the middle of the image in pixels per second (a complex number) and the rate of the turn
    in radians per second.
    """
    later = (seconds > seconds[:, None]) & (seconds < seconds[:, None] + cfg.drift_s)
    start = later.sum(1).argmax()
    if not later[start].any():
        raise ValueError(f"needs two frames of one camera within {cfg.drift_s} s")
    places = [(p - size / 2) @ np.array([1, 1j]) for p in points]
    old, speed, turn = places[start], None, 0.0
    for index in sorted(np.flatnonzero(later[start]), key=lambda i: seconds[i]):
        gap = seconds[index] - seconds[start]
        if speed is None:
            shift = _vote(points[index], points[start], cfg.first_drift_px, 4)[1]
            speed = shift @ np.array([1, 1j]) / gap
        new = places[index]
        tree = KDTree(np.column_stack([new.real, new.imag]))
        for tolerance in (15, 5):
            half = np.exp(0.5j * turn * gap)
            expected = speed * gap * half + old * half**2
            distance, match = tree.query(np.column_stack([expected.real, expected.imag]))
            ok = distance < tolerance
            terms = np.column_stack([np.ones(ok.sum()), old[ok]])
            shift, factor = np.linalg.lstsq(terms, new[match[ok]])[0]
            turn = np.angle(factor) / gap
            speed = shift * np.exp(-0.5j * turn * gap) / gap
    return speed, turn


def measure_camera(
    times: list[datetime],
    points: list[np.ndarray],
    stars: pl.DataFrame,
    size: np.ndarray,
    cfg: Stars,
) -> Camera:
    """Find out where a fixed camera looks, from the drift of the stars through its frames.

    The sky turns around the pole at a known rate w, so a camera at declination d sees the
    stars turn at the rate w sin(d) while they shift west by w cos(d). The turn gives the
    declination to about a degree, the direction of the shift gives east, and the speed in pixels
    gives the scale. Only the hour angle is left. It is found by trying all of them, together
    with a few declinations around the measured one, and by counting how many bright catalogue
    stars land on bright detected stars.

    ``times`` and ``points`` hold, for each frame of the camera, the exposure time and the
    positions of its brightest stars, brightest first. ``size`` is (width, height) in pixels.
    """
    seconds = np.array([time.timestamp() for time in times])
    speed, turn = _measure_drift(seconds, points, size, cfg)
    rate = np.radians(TURN_PER_DAY) / 86400
    dec = np.degrees(np.arcsin(min(abs(turn) / rate, 1)))
    east = (float(-speed.real / abs(speed)), float(-speed.imag / abs(speed)))
    bright = stars.filter(pl.col("magnitude") < cfg.bright)
    best, winner = 0, None
    for tried in dec + np.arange(-1.5, 1.6, 0.5):
        scale = np.degrees(rate * np.cos(np.radians(tried)) / abs(speed)) * 3600
        for hour_angle in np.arange(-180, 180, 0.5):
            camera = Camera(float(hour_angle), float(tried), east, float(scale))
            places = _first_guess(bright, camera, times[0], size, cfg)[1]
            places = places[((places > -cfg.vote_px) & (places < size + cfg.vote_px)).all(1)]
            votes = _vote(points[0][:100], places, cfg.vote_px, 60)[0] if len(places) else 0
            if votes > best:
                best, winner = votes, camera
    return winner


def solve_plate(
    found: np.ndarray,
    stars: pl.DataFrame,
    size: np.ndarray,
    camera: Camera,
    when: datetime,
    cfg: Stars,
) -> tuple[np.ndarray, float]:
    """Place every catalogue star on the pixels of one frame.

    The camera's direction gives positions that are off by up to a few hundred pixels. A vote
    between bright catalogue stars and bright detections removes the common shift. The rest is a
    polynomial from the sky to the pixels, fitted to matched stars again and again. Each round of
    ``cfg.fit_steps`` allows a smaller distance and a more flexible polynomial, which takes up
    the distortion of the lens, and the last rounds include fainter stars.

    ``found`` holds the positions of the detected stars, brightest first. Returns the position of
    every catalogue star, NaN if it is far outside the frame, and the root mean square distance
    in pixels between matched stars. Raises an error if too few stars match, which means that the
    direction of the camera is wrong or that clouds hide the stars.
    """
    plane, places = _first_guess(stars, camera, when, size, cfg)
    magnitude = stars["magnitude"].to_numpy()

    def inside(faintest: float) -> np.ndarray:
        """Stars inside the frame that are brighter than a magnitude."""
        return ((places >= 0) & (places < size)).all(1) & (magnitude < faintest)

    anchors = found[: 2 * inside(cfg.solve_magnitude).sum()]
    near = np.isfinite(places).all(1) & (magnitude < cfg.solve_magnitude)
    places += _vote(anchors[:100], places[near], cfg.vote_px, 60)[1]
    error = np.inf
    for faintest, tolerance, order in cfg.fit_steps:
        targets = anchors if faintest <= cfg.solve_magnitude else found
        used = np.flatnonzero(inside(faintest))
        distance, match = KDTree(targets).query(places[used], distance_upper_bound=tolerance)
        used, match = used[np.isfinite(distance)], match[np.isfinite(distance)]
        if len(used) < cfg.min_matches:
            raise ValueError(f"only {len(used)} stars matched, the plate is not solved")
        terms = polynomial(plane / 0.1, order)
        places = terms @ np.linalg.lstsq(terms[used], targets[match])[0]
        error = float(np.sqrt(((places[used] - targets[match]) ** 2).mean()))
    return places, error


def expected_stars(
    places: np.ndarray, stars: pl.DataFrame, blobs: pl.DataFrame, psf: Psf, cfg: Stars
) -> pl.DataFrame:
    """Stars inside the frame, with the SNR that their catalogue brightness predicts.

    How much SNR a star of a given magnitude yields depends on its place in the frame (the lens
    is darker towards the corners) and on its colour (the sensor and Gaia see colours
    differently). Both are fitted to detected stars of medium brightness, which are neither
    saturated nor lost in the noise. Outliers are removed in five rounds.

    Stars closer together than one star width look like one star. They are merged into one row
    with the sum of their SNR, at their brightness-weighted middle.

    ``places`` and ``stars`` are the result and the input of ``solve_plate``. ``blobs`` are the
    stars that the classical detector found. Returns ``x``, ``y``, ``snr``, and ``ra`` and
    ``dec`` of the brightest member, which identify a star across frames.
    """
    ok = ((places > cfg.border_px) & (places < psf.size - 1 - cfg.border_px)).all(1)
    places, stars = places[ok], stars.filter(ok)
    magnitude, colour = stars["magnitude"].to_numpy(), stars["colour"].to_numpy()
    distance, match = KDTree(blobs.select("x", "y")).query(places)
    used = (distance < 1.5) & (magnitude > cfg.scale_magnitudes[0])
    used &= magnitude < cfg.scale_magnitudes[1]
    offset = -2.5 * np.log10(blobs["snr"].to_numpy()[match]) - magnitude
    field = polynomial(2 * places / psf.size - 1, 3)
    terms, fitted = np.column_stack([field, colour, colour**2]), np.zeros(len(places))
    for _ in range(5):
        fitted = terms @ np.linalg.lstsq(terms[used], offset[used])[0]
        used &= np.abs(offset - fitted) < 3 * 1.4826 * np.median(np.abs(offset - fitted)[used])
    snr = 10 ** (-0.4 * (magnitude + fitted))

    width = psf.fwhm(places)
    pairs = KDTree(places).query_pairs(width.max(), output_type="ndarray")
    pairs = pairs[np.hypot(*(places[pairs[:, 0]] - places[pairs[:, 1]]).T) < width[pairs[:, 0]]]
    links = coo_array((np.ones(len(pairs)), pairs.T), (len(places),) * 2)
    blend = connected_components(links, directed=False)[1]
    total = np.bincount(blend, snr)
    x, y = (np.bincount(blend, snr * axis) / total for axis in places.T)
    first = np.lexsort([magnitude, blend])
    first = first[np.unique(blend[first], return_index=True)[1]]
    merged = pl.DataFrame({"x": x, "y": y, "snr": total}).with_columns(stars[first]["ra", "dec"])
    return merged.filter(pl.col("snr") > cfg.min_snr)
