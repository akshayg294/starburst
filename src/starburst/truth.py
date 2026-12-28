"""The truth for scoring: which streaks and stars are really in a frame.

The frames have no labels, and a detector must not be scored against its own output. Stars are
easy, because the catalogue lists them. For streaks, the other frames of the same star field
decide. A star or a galaxy is still at the same place among the stars in every other frame. A
satellite has left. So for everything that might be a streak, this module looks up the same piece
of sky in the other frames and measures how much of the light is still there.

A proposal counts as a streak if

* its SNR is above 10,
* it is longer than 1.5 star widths, and about as wide as a star,
* catalogue stars explain less than 30% of its light, and
* less than 25% of its light is left in the other frames.

A proposal that meets only a part of this may still be a streak. It is marked as not sure, and
the scores ignore it: finding it is not rewarded and missing it is not punished. Everything else
is no streak, and a detector that reports a streak there gets a false alarm.

The rule only sees what the first, permissive pass of the classical detector proposes. A streak
that leaves no trace there is missing from the truth. The synthetic streaks, whose places are
known, show how often that happens.
"""

from collections.abc import Iterable

import numpy as np
import polars as pl
from scipy.spatial import KDTree

from starburst.classical import SEGMENT
from starburst.config import Classical, Truth
from starburst.labels import label_table, light_from_stars
from starburst.shapes import Psf, distance_to, trail_snr


def find_proposals(
    candidates: pl.DataFrame, blobs: pl.DataFrame, stars: pl.DataFrame, psf: Psf, cfg: Truth
) -> pl.DataFrame:
    """Collect everything in one frame that might be a streak.

    That is every trail that the classical detector fitted, whether it accepted the trail or
    not, and every bright blob without a catalogue star. Such a blob gets the length 0. It can
    never count as a streak, but it may be a satellite that moved less than one star width, so
    ``judge`` can mark it as not sure.

    ``candidates`` and ``blobs`` come from the classical detector, ``stars`` from
    ``stars.expected_stars``. Returns the columns of ``SEGMENT`` and ``snr``, ``width`` and
    ``fwhm`` (the width of the proposal in star widths, and of a star in pixels), ``evidence``
    for a trail, and ``share``, the part of the light that catalogue stars explain.
    """
    points = blobs.select("x", "y").to_numpy()
    width = psf.fwhm(points)
    alone = KDTree(stars.select("x", "y")).query(points)[0] > cfg.star_reach_fwhm * width
    lone = blobs.with_columns(
        angle=pl.lit(0.0),
        length=pl.lit(0.0),
        width=pl.lit(1.0),
        fwhm=pl.Series(width),
        evidence=pl.lit(0.0),
    ).filter(pl.Series(alone) & (pl.col("snr") > cfg.streak_snr))
    columns = [*SEGMENT, "snr", "width", "fwhm", "evidence"]
    proposals = pl.concat([candidates.select(columns), lone.select(columns)])
    return proposals.with_columns(share=light_from_stars(proposals, stars))


def _carry_over(
    segments: np.ndarray, stars: pl.DataFrame, other_stars: pl.DataFrame, cfg: Truth
) -> tuple[np.ndarray, np.ndarray]:
    """Find the same pieces of sky in another frame.

    Between two frames the stars drift across the image. Near each segment, a linear map from the
    old to the new star positions describes this drift, and the segment is moved by the same map.
    Stars are recognised by their catalogue position.

    ``segments`` has one row (x, y, angle, length) per proposal. Returns the moved segments and,
    for each, the median factor by which the nearby stars changed their SNR, for example because
    the sky was brighter. Segments with too few common stars nearby become NaN: the other frame
    does not show that piece of sky.
    """
    common = stars.join(other_stars, on=["ra", "dec"])
    old, new = common.select("x", "y").to_numpy(), common.select("x_right", "y_right").to_numpy()
    change = (common["snr_right"] / common["snr"]).to_numpy()
    moved, factor = np.full_like(segments, np.nan), np.full(len(segments), np.nan)
    for row, (x, y, angle, length) in enumerate(segments):
        offset = old - (x, y)
        near = (np.abs(offset) < cfg.neighbour_px).all(1)
        if near.sum() < cfg.min_neighbours:
            continue
        terms = np.column_stack([offset[near], np.ones(near.sum())])
        slope_x, slope_y, place = np.linalg.lstsq(terms, new[near])[0]
        direction = np.cos(angle) * slope_x + np.sin(angle) * slope_y
        moved[row] = *place, np.arctan2(direction[1], direction[0]), length
        factor[row] = np.median(change[near])
    return moved, factor


def _light_at(snr: np.ndarray, segments: np.ndarray, psf: Psf) -> np.ndarray:
    """SNR of a trail at each segment of an image, NaN where the segment is outside."""
    values = np.full(len(segments), np.nan)
    for row, (x, y, angle, length) in enumerate(segments):
        if 0 <= x < psf.size[0] and 0 <= y < psf.size[1]:
            values[row] = trail_snr(snr, x, y, angle, length, psf.cov([x, y])[0])
    return values


def add_light_left(
    proposals: pl.DataFrame,
    frame: tuple[np.ndarray, Psf, pl.DataFrame],
    others: Iterable[tuple[np.ndarray, Psf, pl.DataFrame]],
    cfg: Truth,
) -> pl.DataFrame:
    """Measure how much light of each proposal the other frames still show at the same place.

    ``frame`` and each of ``others`` are an SNR image, its star shape and its catalogue stars.
    The light in another frame is divided by the light in this one, and by the change of the
    nearby stars. A star gives about 1 and a satellite about 0.

    Returns the proposals with two more columns: ``left``, the median over the other frames, and
    ``seen_again``, the number of other frames that show the place.
    """
    segments = proposals.select(SEGMENT).to_numpy()
    snr, psf, stars = frame
    own, ratios = _light_at(snr, segments, psf), [np.full(len(segments), np.nan)]
    for other_snr, other_psf, other_stars in others:
        moved, factor = _carry_over(segments, stars, other_stars, cfg)
        ratios.append(_light_at(other_snr, moved, other_psf) / own / factor)
    seen = np.isfinite(ratios).sum(0)
    left = np.nanmedian(np.where(seen > 0, ratios, 0), 0)
    return proposals.with_columns(left=pl.Series(left), seen_again=pl.Series(seen))


def judge(
    proposals: pl.DataFrame, size: np.ndarray, cfg: Truth, classical: Classical
) -> pl.DataFrame:
    """Decide for every proposal whether it is a streak, using the rule at the top of this file.

    Where no other frame shows the place, the shape has to decide alone: the fit of a trail must
    then clearly beat the fit of one, two or three stars, as in the classical detector.

    Returns only the proposals that are streaks (``sure`` is true) or may be (``sure`` is false).
    Proposals at the very edge of the frame are left out, as in the detectors. ``size`` is
    (width, height) in pixels.
    """
    edge, unseen = classical.border_px, pl.col("seen_again") == 0
    inside = [pl.col(c).is_between(edge, n - 1 - edge) for c, n in zip("xy", size, strict=True)]
    trail = (pl.col("length") > classical.min_length_fwhm * pl.col("fwhm")) & pl.col(
        "width"
    ).is_between(*classical.width_range)
    bright = pl.col("snr") > cfg.streak_snr
    shape_decides = pl.col("evidence") > classical.min_evidence
    gone = pl.when(unseen).then(shape_decides).otherwise(pl.col("left") < cfg.max_left)
    maybe_gone = unseen | (pl.col("left") < cfg.doubtful_left)
    return proposals.filter(
        *inside,
        pl.col("share") < cfg.star_share,
        pl.col("snr") > classical.trail_snr,
        maybe_gone,
        trail | (bright & gone),
    ).with_columns(sure=trail & bright & gone)


def truth_table(judged: pl.DataFrame, stars: pl.DataFrame, cfg: Truth) -> pl.DataFrame:
    """Join the streaks and the catalogue stars of one frame into one table of true objects.

    A star must be found if its predicted SNR is above ``cfg.required_star_snr``. Fainter stars
    are marked as not sure. So are stars under a streak, since nobody can see them.

    ``judged`` is the result of ``judge``, ``stars`` that of ``stars.expected_stars``. The result
    has the columns of a label table, see the module ``labels``.
    """
    places, hidden = stars.select("x", "y").to_numpy(), np.zeros(len(stars), bool)
    for one in judged.iter_rows(named=True):
        reach = cfg.star_reach_fwhm * one["fwhm"]
        hidden |= distance_to(places, *(one[name] for name in SEGMENT)) < reach
    required = (stars["snr"] > cfg.required_star_snr) & ~pl.Series(hidden)
    return pl.concat(
        [
            label_table("streak", judged["sure"], judged),
            label_table("blob", required, stars),
        ]
    )
