"""Training labels, made without a person.

A network learns from examples, and here nobody has drawn any. The classical detector supplies
them, but its mistakes would be learned too. The star catalogue catches many of these mistakes,
and doubtful objects are marked as not sure, so that the training ignores them.

A label table has one row per object and these columns:

* ``label``: ``blob`` for a star, ``streak`` for a satellite trail
* ``sure``: false if the object is doubtful and must be ignored
* ``x``, ``y``: middle of the object in pixels of the full frame. (0, 0) is the middle of the
  first pixel of the array, x runs along a row and y counts the rows
* ``snr``: total signal-to-noise ratio
* ``length``: distance between the ends of a streak in pixels, 0 for a star
* ``angle``: direction of a streak in radians, from +x towards +y, between 0 and pi
* ``width``: width of the box around the object in pixels
"""

import numpy as np
import polars as pl
from scipy.spatial import KDTree

from starburst.classical import SEGMENT, accept
from starburst.config import Classical, Labels
from starburst.shapes import FWHM, Psf, distance_to

COLUMNS = ["label", "sure", "x", "y", "snr", "length", "angle", "width"]
YOLO_CONFIG = """# Training labels in the oriented-box format of Ultralytics YOLO, one file a frame.
# YOLO looks for the pictures beside the labels. They are not included because of their size.
# Save each raw frame as images/train/<frame>.png or images/val/<frame>.png to use the labels.
train: images/train
val: images/val
names: {0: blob, 1: streak}
"""


def label_table(
    label: str, sure: bool | pl.Series, source: pl.DataFrame, width: np.ndarray | float = 0.0
) -> pl.DataFrame:
    """Bring a table of objects of one class into the form of a label table.

    ``source`` needs ``x``, ``y`` and ``snr``. Without ``length`` and ``angle`` its objects are
    stars and get 0 for both. ``sure`` and ``width`` are one value for all rows or one per row.
    """
    if "length" not in source.columns:
        source = source.with_columns(length=pl.lit(0.0), angle=pl.lit(0.0))
    return source.with_columns(
        label=pl.lit(label),
        sure=pl.lit(sure),
        width=pl.Series(np.broadcast_to(width, len(source)), dtype=pl.Float64),
    ).select(COLUMNS)


def as_labels(objects: pl.DataFrame, psf: Psf, cfg: Labels) -> pl.DataFrame:
    """Take a table of objects at face value: every row becomes a sure label.

    This is right for synthetic objects, whose places are known. For the detections of the
    classical detector it gives the unchecked labels, which serve as the starting point of the
    comparison between training recipes. The box is ``cfg.box_fwhm`` star widths wide.
    """
    width = cfg.box_fwhm * psf.fwhm(objects.select("x", "y").to_numpy())
    return objects.with_columns(sure=pl.lit(True), width=pl.Series(width)).select(COLUMNS)


def light_from_stars(candidates: pl.DataFrame, stars: pl.DataFrame) -> pl.Series:
    """Share of the light of each streak candidate that catalogue stars account for.

    A chain of faint stars can look like a trail. If the stars under a candidate are together as
    bright as the candidate, there is no trail. The expected SNR of all stars within one star
    width of the candidate is added up and divided by the SNR of the candidate.

    One correction is needed. The filter for a long trail collects more noise than the filter
    for a star, so the same star has a lower SNR in the longer filter. The square root in the
    code converts one into the other.

    ``candidates`` needs the columns of ``SEGMENT``, ``snr`` and ``fwhm``. The result is about 0
    for a satellite and about 1 for a group of stars. It can exceed 1.
    """
    places, snr, shares = stars.select("x", "y").to_numpy(), stars["snr"].to_numpy(), []
    for one in candidates.iter_rows(named=True):
        under = distance_to(places, *(one[name] for name in SEGMENT)) < one["fwhm"]
        star = 2 * np.sqrt(np.pi) * one["fwhm"] / FWHM
        shares.append(snr[under].sum() * np.sqrt(star / (one["length"] + star)) / one["snr"])
    return pl.Series(shares, dtype=pl.Float64)


def checked_labels(
    found: pl.DataFrame,
    candidates: pl.DataFrame,
    stars: pl.DataFrame,
    psf: Psf,
    cfg: Labels,
    classical: Classical,
) -> pl.DataFrame:
    """Check the detections of the classical detector against the star catalogue.

    * A streak is sure if the classical detector accepts it, its SNR is above
      ``cfg.streak_snr``, and catalogue stars explain less than ``cfg.star_share[0]`` of its
      light. Other candidates that stars do not fully explain are not sure.
    * A star is sure if the catalogue predicts an SNR above ``cfg.star_snr[1]`` and the detector
      found something there. Fainter stars, and bright ones that were not found, are not sure.
    * A blob without a catalogue star is not sure. It may be a galaxy, a slow satellite or noise.

    ``found`` holds the detections, ``candidates`` all fitted trails and ``stars`` the result of
    ``stars.expected_stars``.
    """
    candidates = candidates.with_columns(share=light_from_stars(candidates, stars))
    trusted = accept(candidates, classical).filter(
        pl.col("snr") > cfg.streak_snr, pl.col("share") < cfg.star_share[0]
    )
    doubtful = candidates.join(trusted, on=["x", "y"], how="anti").filter(
        pl.col("snr") > classical.trail_snr, pl.col("share") < cfg.star_share[1]
    )
    blobs, places = found.filter(label="blob"), stars.select("x", "y").to_numpy()
    reach, points = psf.fwhm(places), blobs.select("x", "y").to_numpy()
    detected = KDTree(points).query(places)[0] < reach
    sure = pl.Series(detected) & (stars["snr"] > cfg.star_snr[1])
    unknown = KDTree(places).query(points)[0] > reach.max()
    parts = [
        ("streak", True, trusted),
        ("streak", False, doubtful),
        ("blob", True, stars.filter(sure)),
        ("blob", False, stars.filter(~sure & (stars["snr"] > cfg.star_snr[0]))),
        ("blob", False, blobs.filter(unknown)),
    ]
    return pl.concat(
        label_table(label, sure, part, cfg.box_fwhm * psf.fwhm(part.select("x", "y").to_numpy()))
        for label, sure, part in parts
    )


def yolo_rows(labels: pl.DataFrame, size: np.ndarray) -> str:
    """Write the sure labels of one frame in the oriented-box format of Ultralytics YOLO.

    Each line holds the class (0 for a blob, 1 for a streak) and then the four corners of the
    box as x1 y1 x2 y2 x3 y3 x4 y4. Coordinates are fractions of the width and the height of the
    frame, ``size``. The box of a streak is longer than the streak by one box width, so that the
    blurred ends lie inside. The box of a star is a square.
    """
    sure = labels.filter("sure")
    angle, width = sure["angle"].to_numpy(), sure["width"].to_numpy()[:, None]
    along = np.stack([np.cos(angle), np.sin(angle)], 1)
    across = along[:, ::-1] * [-1, 1] * width / 2
    along = along * (sure["length"].to_numpy()[:, None] + width) / 2
    centre = sure.select("x", "y").to_numpy()
    corners = [centre + a * along + b * across for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    boxes = (np.stack(corners, 1) / size).clip(0, 1).reshape(-1, 8)
    kinds = (sure["label"] == "streak").to_numpy().astype(int)
    return "".join(
        f"{kind} {' '.join(f'{v:.6f}' for v in box)}\n"
        for kind, box in zip(kinds, boxes, strict=True)
    )
