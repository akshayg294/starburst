"""The classical detector: filters propose objects, and fits decide what they are.

Stars are peaks in an image that was filtered with the shape of a star. Streaks are harder, because
two or three stars in a row look much like a short streak. So the detector works in two steps. A
permissive first step proposes everything that might be a trail. In the second step, each proposal
is fitted twice, as one trail and as a group of one, two or three stars, always with the star shape
of that place in the frame. It counts as a streak only if the trail explains the pixels clearly
better.

A trail is described by four numbers, listed in ``SEGMENT``: the middle ``x`` and ``y`` in pixels,
the ``angle`` in radians from +x towards +y, and the ``length`` in pixels between its two ends.
"""

from collections.abc import Callable

import cv2
import numpy as np
import polars as pl
from scipy.optimize import least_squares
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from starburst.config import Classical
from starburst.shapes import (
    Psf,
    distance_to,
    find_peaks,
    fit_psf,
    measure_shapes,
    star_filter,
    trail,
)

SEGMENT = ["x", "y", "angle", "length"]
FIT = [*SEGMENT, "width", "snr", "one_star", "two_stars", "three_stars"]


def _solve(values: np.ndarray, templates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the best brightness of each template, together with a constant background.

    With the shapes fixed, the brightness values follow from a small system of linear equations.
    The fits below therefore only have to search for positions and shapes.

    ``values`` are the pixels and ``templates`` has one row per object, with its shape on the same
    pixels. Returns the brightness values, with the background last, and the difference between the
    pixels and the model.
    """
    design = np.vstack([templates, np.ones_like(values)])
    gram = design @ design.T + 1e-9 * len(values) * np.eye(len(design))
    amplitudes = np.linalg.solve(gram, design @ values)
    return amplitudes, values - amplitudes @ design


def _brightest(values: np.ndarray, points: np.ndarray, cov: np.ndarray, count: int) -> np.ndarray:
    """Find the most likely positions of ``count`` stars, as a start for the fit of a group of
    stars.

    A star is tried at every pixel. The one that explains the most light is subtracted, and the
    search is repeated on what remains. ``points`` holds the pixel positions that belong to
    ``values``.
    """
    x, y = points.T
    stars = trail(x[:, None] - x, y[:, None] - y, 0, 0, cov)
    norm, rest, places = (stars**2).sum(1), values - np.median(values), []
    for _ in range(count):
        flux = (stars @ rest / norm).clip(0)
        places.append(np.argmax(flux**2 * norm))
        rest = rest - flux[places[-1]] * stars[places[-1]]
    return points[places]


def fit_trail(job: tuple) -> list[float] | None:
    """Fit a trail and groups of one, two and three stars to the same pixels, and compare them.

    A model with more free numbers always fits a little better. The Bayesian information criterion
    (BIC) charges for each number, so that models of different size can be compared. It is a
    difference of 0 if both explain the pixels equally well, and each step of 2 multiplies the odds
    by about 2.7.

    ``job`` is the result of ``cut_out``. The width of the shape may differ from that of a star by
    a factor within ``cfg.log_width_limit``, because focus and satellites vary.

    Returns the values named in ``FIT``: the four numbers of the trail, its width compared with a
    star, its SNR, and by how much its BIC is better than that of one, two and three stars. Returns
    None if a single star explains the pixels almost as well. This saves the other fits for most
    proposals.
    """
    values, points, start, cov, cfg = job
    (x, y), size, width = points.T, len(values), cfg.log_width_limit
    reach = max(start[3], cfg.min_reach_px)
    low, high = start[:2] - reach, start[:2] + reach

    def one_trail(p: np.ndarray) -> np.ndarray:
        """Shape of a trail with the numbers x, y, angle, half length, log width."""
        return trail(x - p[0], y - p[1], p[2], 2 * p[3], cov * np.exp(2 * p[4]))[None]

    def some_stars(p: np.ndarray) -> np.ndarray:
        """Shapes of several stars. The numbers are x and y of each, then the log width."""
        shape = cov * np.exp(2 * p[-1])
        return np.stack([trail(x - a, y - b, 0, 0, shape) for a, b in p[:-1].reshape(-1, 2)])

    def fit(model: Callable, first: list, lower: list, upper: list) -> tuple[np.ndarray, float]:
        """Search for the numbers of a model that leave the smallest squared difference to the
        pixels.
        """
        first, lower, upper = map(np.hstack, (first, lower, upper))
        found = least_squares(
            lambda p: _solve(values, model(p))[1],
            np.clip(first, lower + 1e-6, upper - 1e-6),
            bounds=(lower, upper),
            x_scale=(upper - lower) / 20,
            max_nfev=40,
            ftol=1e-4,
            xtol=1e-4,
            gtol=1e-4,
        )
        return found.x, 2 * found.cost

    def gain(places: np.ndarray) -> float:
        """How much better the trail is than a group of stars that starts at these places."""
        count = len(places)
        lower, upper = [*[low] * count, -width], [*[high] * count, width]
        rest = fit(some_stars, [places.ravel(), 0], lower, upper)[1]
        return size * np.log(rest / unexplained) + (3 * count - 5) * np.log(size)

    turn = np.pi / 2
    best, unexplained = fit(
        one_trail,
        [start[:3], start[3] / 2, 0],
        [low, start[2] - turn, 0, -width],
        [high, start[2] + turn, cfg.max_length_px / 2, width],
    )
    one_star = gain(best[None, :2])
    if one_star < cfg.min_star_evidence:
        return None
    places, template = _brightest(values, points, cov, 3), one_trail(best)
    snr = _solve(values, template)[0][0] * np.linalg.norm(template)
    shape = [*best[:2], best[2] % np.pi, 2 * best[3], np.exp(best[4])]
    return [*shape, snr, one_star, gain(places[:2]), gain(places)]


def cut_out(
    snr: np.ndarray, start: np.ndarray, stars: np.ndarray, psf: Psf, cfg: Classical
) -> tuple | None:
    """Cut out the pixels around a proposed trail that the fits need.

    Only pixels close to the proposed line are used, and the surroundings of unrelated stars are
    left out. ``start`` is the proposal (x, y, angle, length) and ``stars`` are the positions of
    all stars that do not belong to a stretched patch of light. Returns the arguments of
    ``fit_trail``, or None if too few pixels remain. The cut-out is made here so that worker
    processes receive a few hundred numbers instead of a whole frame.
    """
    centre, length = start[:2], min(start[3], cfg.max_length_px)
    reach, clear = length / 2 + cfg.margin_px, cfg.star_reach_fwhm * psf.fwhm(start[:2])[0]
    low = np.maximum(centre - reach, 0).astype(int)
    high = np.minimum(np.trunc(centre + reach).astype(int) + 2, psf.size)
    points = np.stack(np.meshgrid(*map(np.arange, low, high)), -1).reshape(-1, 2).astype(float)
    start = np.array([*start[:3], length])
    used = distance_to(points, *start) < cfg.margin_px
    near = stars[(np.abs(stars - centre) < reach + clear / cfg.star_reach_fwhm).all(1)]
    for star in near[distance_to(near, *start) > clear]:
        used &= np.hypot(*(points - star).T) > clear
    if used.sum() < cfg.min_pixels:
        return None
    values = snr[low[1] : high[1], low[0] : high[0]].ravel()[used].astype(float)
    return values, points[used], start, psf.cov(centre)[0], cfg


def _line_filter(snr: np.ndarray, sigma: float, cfg: Classical) -> np.ndarray:
    """Find faint trails with matched filters for lines of many directions and a few lengths.

    A trail can be too faint to show up in any single pixel and still be clear once the light along
    the whole line is added up. The filter for each direction and length is a trail of that shape.
    For each pixel the best filter is kept, and peaks above ``cfg.line_snr`` become proposals.

    Two shortcuts make this fast. The image is halved in size first. And a filter of twice the
    length is the sum of two shifted copies of the shorter one, so only the shortest filters are
    computed directly. ``pulse`` is an image with a single bright pixel that goes through the same
    steps. It shows the effective shape of each filter, which is needed to scale the noise to 1.

    Returns one row (x, y, angle, length) per proposal.
    """

    def double(image: np.ndarray, length: float, angle: float) -> np.ndarray:
        """Join two copies of a filter result that are shifted along the line."""
        dx, dy = round(length / 2 * np.cos(angle)), round(length / 2 * np.sin(angle))
        moves = [np.array([[1, 0, s * dx], [0, 1, s * dy]], np.float32) for s in (1, -1)]
        return cv2.add(
            *(cv2.warpAffine(image, m, image.shape[::-1], flags=cv2.INTER_NEAREST) for m in moves)
        )

    small = 2 * cv2.resize(snr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    best, winner = np.full(small.shape, -np.inf, np.float32), np.zeros(small.shape, np.uint8)
    base, sigma, templates = cfg.line_length_px / 2, sigma / 2, []
    radius = int(np.ceil(base / 2 + 2.5 * sigma))
    dy, dx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    pulse = np.zeros((cfg.line_length_px * 2**cfg.line_doublings + 21,) * 2, np.float32)
    pulse[len(pulse) // 2, len(pulse) // 2] = 1
    for angle in np.pi * np.arange(cfg.line_angles) / cfg.line_angles:
        kernel = trail(dx, dy, angle, base, np.eye(2) * sigma**2).astype(np.float32)
        response, effective = (
            cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_CONSTANT)
            for image in (small, pulse)
        )
        for level in range(cfg.line_doublings + 1):
            if level:
                half = base * 2 ** (level - 1)
                response, effective = (double(i, half, angle) for i in (response, effective))
            scaled = cv2.multiply(response, 1 / float(np.sqrt((effective**2).sum())))
            winner[scaled > best] = len(templates)
            cv2.max(best, scaled, dst=best)
            templates.append((angle, cfg.line_length_px * 2**level))
    peaks = find_peaks(best, cfg.line_snr, cfg.line_length_px // 2)
    return np.column_stack([2 * peaks + 0.5, np.array(templates)[winner[*peaks.T[::-1]]]])


def _merge_pieces(pieces: np.ndarray, cfg: Classical) -> np.ndarray:
    """Join pieces that belong to one trail.

    A long or uneven trail is often found in several pieces. Two pieces are joined if they have
    nearly the same direction, lie on the same line and have only a small gap between them. The
    joined trail reaches from the first end to the last. ``pieces`` and the result have rows (x, y,
    angle, length).
    """
    reach = pieces[:, 3].max() + cfg.merge_gap_px
    first, second = KDTree(pieces[:, :2]).query_pairs(reach, output_type="ndarray").T
    longer = np.where(pieces[first, 3] >= pieces[second, 3], first, second)
    axis = np.column_stack([np.cos(pieces[longer, 2]), np.sin(pieces[longer, 2])])
    offset = pieces[second, :2] - pieces[first, :2]
    across = np.abs(offset[:, 1] * axis[:, 0] - offset[:, 0] * axis[:, 1])
    gap = np.abs((offset * axis).sum(1)) - (pieces[first, 3] + pieces[second, 3]) / 2
    turn = np.abs((pieces[first, 2] - pieces[second, 2] + np.pi / 2) % np.pi - np.pi / 2)
    joined = (gap < cfg.merge_gap_px) & (across < cfg.merge_offset_px)
    joined &= turn < np.radians(cfg.merge_angle_deg)
    links = coo_array((joined[joined], (first[joined], second[joined])), (len(pieces),) * 2)
    group, merged = connected_components(links, directed=False)[1], []
    for number in np.unique(group):
        part = pieces[group == number]
        angle = part[part[:, 3].argmax(), 2]
        axis = np.array([np.cos(angle), np.sin(angle)])
        origin = np.average(part[:, :2], axis=0, weights=np.maximum(part[:, 3], 1))
        along = (part[:, :2] - origin) @ axis
        low, high = (along - part[:, 3] / 2).min(), (along + part[:, 3] / 2).max()
        merged.append([*(origin + axis * (low + high) / 2), angle, high - low])
    return np.array(merged)


def _find_candidates(
    snr: np.ndarray, matched: np.ndarray, capped: np.ndarray, peaks: np.ndarray, psf: Psf, cfg
) -> tuple[np.ndarray, np.ndarray]:
    """Propose everything that might be a trail.

    There are two sources. The first are patches of connected bright pixels that are longer than a
    star at the same place would be. The size and direction of a patch follow from the spread of
    its pixels. The second is the line filter, for trails too faint to form a patch. Bright stars
    and the patches are blanked out before, since they would trigger the line filter everywhere
    around them.

    ``matched`` is the image after the star filter, and ``capped`` the same with bright pixels cut
    off before the filter. ``peaks`` are the star peaks in it. Returns the proposals with rows (x,
    y, angle, length), and the peaks that do not belong to a stretched patch.
    """
    mask = (capped > cfg.patch_snr).astype(np.uint8)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rows, columns = np.nonzero(mask)
    owner, area = labels[rows, columns], stats[:, cv2.CC_STAT_AREA].astype(float)
    dx, dy = columns - centres[owner, 0], rows - centres[owner, 1]
    xx, xy, yy = (np.bincount(owner, d, count) / area for d in (dx * dx, dx * dy, dy * dy))
    local = psf.cov(centres) + psf.sigma**2 * np.eye(2)
    spread = np.linalg.solve(local, np.stack([xx, xy, xy, yy], 1).reshape(-1, 2, 2))
    trace, determinant = np.trace(spread, axis1=1, axis2=2), np.linalg.det(spread)
    stretch = np.sqrt((trace**2 - 4 * determinant).clip(0)) * np.sqrt(np.linalg.det(local))
    stretched = np.sqrt(12 * stretch) > cfg.min_stretch_fwhm * psf.fwhm(centres)
    stretched &= area >= cfg.min_patch_px
    stretched[0] = False
    length, angle = np.sqrt(24 * np.hypot((xx - yy) / 2, xy)), np.arctan2(2 * xy, xx - yy) / 2

    home, known = labels[*peaks.T[::-1]], stretched.copy()
    known[home[matched[*peaks.T[::-1]] > cfg.bright_star_snr]] = True
    known[0] = False
    hidden = cv2.dilate(known[labels].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    faint = _line_filter(np.where(hidden, 0, snr.clip(-cfg.cap, cfg.cap)), psf.sigma, cfg)
    patches = np.column_stack([centres, angle, length])[stretched]
    return _merge_pieces(np.vstack([patches, faint]), cfg), peaks[~stretched[home]].astype(float)


def _weigh(fits: list[list[float]], strength: np.ndarray, psf: Psf) -> pl.DataFrame:
    """Turn the results of the fits into a table with one value of evidence per candidate.

    The evidence says by how much the trail beats the best group of stars. Two corrections are
    made. First, bright stars rarely stand in a row by chance. From the number of stars of that
    brightness in the frame follows how likely it is that another one lies so close. The rarer, the
    more this speaks for a trail. Second, among many candidates some look like trails by luck, so
    the number of candidates in the frame counts against all of them.

    ``strength`` holds the filtered SNR of all star peaks. The result has the columns of ``FIT``,
    ``fwhm`` (width of a star at that place, in pixels) and ``evidence``.
    """
    table = pl.DataFrame(np.reshape(fits, (-1, len(FIT))), schema=FIT)
    fwhm = psf.fwhm(table.select("x", "y").to_numpy())
    rivals = (strength[:, None] >= table["snr"].to_numpy() / 2).sum(0)
    area = np.pi * np.maximum(table["length"].to_numpy(), fwhm) ** 2 / np.prod(psf.size)
    rarity = pl.Series(-2 * np.log(np.minimum((rivals + 1) * area, 1)))
    groups = pl.min_horizontal(
        "one_star", pl.col("two_stars") + rarity, pl.col("three_stars") + 2 * rarity
    )
    evidence = groups - 2 * np.log(max(len(table), 1))
    return table.with_columns(fwhm=pl.Series(fwhm), evidence=evidence)


def accept(candidates: pl.DataFrame, cfg: Classical) -> pl.DataFrame:
    """Keep the candidates that are streaks according to the classical detector.

    A streak must be bright enough, clearly longer than a star is wide, about as wide as a star,
    and its evidence must be positive by a margin. The limits are ``trail_snr``,
    ``min_length_fwhm``, ``width_range`` and ``min_evidence`` in the settings.
    """
    width = pl.max_horizontal(1.0, "width") * pl.col("fwhm")
    return candidates.filter(
        pl.col("snr") > cfg.trail_snr,
        pl.col("length") > cfg.min_length_fwhm * width,
        pl.col("evidence") > cfg.min_evidence,
        pl.col("width").is_between(*cfg.width_range),
    )


def _find_blobs(
    snr: np.ndarray, matched: np.ndarray, peaks: np.ndarray, trails: pl.DataFrame, cfg: Classical
) -> pl.DataFrame:
    """Turn star peaks into detections with an exact position.

    Peaks on accepted trails are dropped. So are peaks in the halo of a much brighter star, where
    the filter reacts to the uneven light around it. The exact position is the weighted middle of
    the light. If that moves far away from the peak, which happens on very faint stars, the peak
    itself is used.

    The evidence compares two explanations: a star, which spreads its light over several pixels,
    and a single noisy pixel. A positive value speaks for a star.
    """
    strength, tree = matched[*peaks.T[::-1]], KDTree(peaks)
    keep = np.ones(len(peaks), bool)
    for index in np.flatnonzero(strength > cfg.star_snr * (1 + cfg.halo_scale_px**-2)):
        near = np.array(tree.query_ball_point(peaks[index], cfg.halo_reach_px))
        distance = np.hypot(*(peaks[near] - peaks[index]).T) / cfg.halo_scale_px
        keep[near] &= strength[near] >= strength[index] * (1 + distance**2) ** -cfg.halo_power
    for one in trails.iter_rows(named=True):
        clear = cfg.star_reach_fwhm * one["fwhm"] * max(1, one["width"])
        keep &= distance_to(peaks, *(one[name] for name in SEGMENT)) > clear
    peaks, strength = peaks[keep], strength[keep]
    centres, _ = measure_shapes(snr, peaks, cfg.centroid_radius_px, cfg.centroid_rounds)
    steady = np.hypot(*(centres - peaks).T) < cfg.peak_radius_px
    x, y = np.where(steady[:, None], centres, peaks).T
    spike = cv2.dilate(star_filter(snr, cfg.spike_sigma_px), np.ones((3, 3)))[*peaks.T[::-1]]
    return pl.DataFrame({"x": x, "y": y, "snr": strength, "evidence": strength**2 - spike**2})


def detect(
    snr: np.ndarray, cfg: Classical, run: Callable = map
) -> tuple[pl.DataFrame, pl.DataFrame, Psf]:
    """Run the classical detector on the SNR image of one frame.

    ``run`` applies the fit to every proposal. It can be ``map``, or the ``map`` of a process pool
    to use several cores.

    Returns three things. The detections, with ``label`` (``blob`` or ``streak``), the columns of
    ``SEGMENT``, ``snr``, ``evidence`` and ``stretch`` (length in star widths). All fitted
    candidates, also those that were not accepted, which the training labels and the truth are made
    from. And the star shape of the frame.
    """
    psf = fit_psf(snr, cfg.psf)
    matched = star_filter(snr, psf.sigma)
    capped = star_filter(snr.clip(-cfg.cap, cfg.cap), psf.sigma)
    peaks = find_peaks(matched, cfg.star_snr, cfg.peak_radius_px)
    peaks = peaks[capped[*peaks.T[::-1]] > cfg.star_snr]
    starts, stars = _find_candidates(snr, matched, capped, peaks, psf, cfg)
    jobs = [cut_out(snr, start, stars, psf, cfg) for start in starts]
    fits = [fit for fit in run(fit_trail, filter(None, jobs)) if fit]
    distinct = []
    for fit in sorted(fits, key=lambda fit: -fit[5]):
        if all(distance_to(np.array([fit[:2]]), *k[:4])[0] > cfg.duplicate_px for k in distinct):
            distinct.append(fit)
    candidates = _weigh(distinct, matched[*peaks.T[::-1]], psf)
    trails = accept(candidates, cfg)
    found = pl.concat(
        [
            trails.select(pl.lit("streak").alias("label"), *SEGMENT, "snr", "evidence"),
            _find_blobs(snr, matched, peaks, trails, cfg).with_columns(label=pl.lit("blob")),
        ],
        how="diagonal_relaxed",
    ).fill_null(0)
    found = found.with_columns(stretch=psf.stretch(found))
    edge = cfg.border_px
    inside = [pl.col(c).is_between(edge, n - 1 - edge) for c, n in zip("xy", psf.size, strict=True)]
    return found.filter(inside), candidates, psf
