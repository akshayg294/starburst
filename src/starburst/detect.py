"""Running a network on a full frame, and combining it with the classical detector."""

from collections.abc import Callable
from itertools import batched, product

import cv2
import numpy as np
import polars as pl
import torch
from scipy.spatial import KDTree
from scipy.special import expit, logit

from starburst.classical import SEGMENT, cut_out, fit_trail
from starburst.config import Classical, Combine, Tiling
from starburst.network import CHANNELS, Detector, split_maps
from starburst.shapes import Psf, distance_to, find_peaks, star_filter, trail_snr


@torch.inference_mode()
def predict_maps(model: Detector, snr: np.ndarray, cfg: Tiling) -> dict[str, np.ndarray]:
    """Compute the output maps of a whole frame.

    The frame is cut into square tiles of ``cfg.tile_px`` pixels. Near the edge of a tile the
    network lacks the surroundings, so neighbouring tiles overlap and the outer part of each is not
    used. Several tiles go through the network together, which uses the processor better.
    """
    (height, width), size, margin = snr.shape, cfg.tile_px, cfg.overlap_px // 2
    step = size - cfg.overlap_px
    maps = torch.empty(sum(CHANNELS.values()), height // 2, width // 2)
    corners = product(*([*range(0, n - size, step), n - size] for n in snr.shape))
    for batch in batched(corners, cfg.batch):
        tiles = np.stack([snr[top : top + size, left : left + size] for top, left in batch])
        outputs = model(torch.from_numpy(tiles)[:, None].to(memory_format=torch.channels_last))
        for (top, left), output in zip(batch, outputs, strict=True):
            up, back = margin // 2 * (top > 0), margin // 2 * (left > 0)
            rows = slice(top // 2 + up, (top + size) // 2)
            columns = slice(left // 2 + back, (left + size) // 2)
            maps[:, rows, columns] = output[:, up:, back:]
    return {name: part.numpy().astype(float) for name, part in split_maps(maps).items()}


def read_maps(
    maps: dict[str, np.ndarray], psf: Psf, length_scale: float, cfg: Tiling
) -> pl.DataFrame:
    """Turn the maps of a network into objects.

    A peak in a centre map is an object, and the height of the peak is its ``score``. The other
    maps are read at the same pixel. A map pixel covers 2 x 2 pixels of the frame, which the factor
    2 and the 0.5 account for. The length was learned as a logarithm in units of ``length_scale``.
    """
    tables = []
    for kind, (label, radius) in enumerate(
        (("blob", cfg.peak_cells[0]), ("streak", cfg.peak_cells[1]))
    ):
        score = expit(maps["centre"][kind])
        at = find_peaks(score, cfg.min_score, radius)
        column, row = at.T
        x, y = 2 * (at + maps["offset"][:, row, column].T).T + 0.5
        table = pl.DataFrame({"x": x, "y": y, "score": score[row, column]})
        cos, sin = maps["direction"][:, row, column]
        length = length_scale * np.expm1(maps["length"][0, row, column].clip(0))
        table = table.with_columns(
            label=pl.lit(label),
            length=pl.Series(length * kind),
            angle=pl.Series((np.arctan2(sin, cos) / 2 % np.pi) * kind),
        )
        tables.append(table)
    blobs, streaks = tables
    return _without_doubles(streaks.sort("score", descending=True), blobs, psf)


def _without_doubles(streaks: pl.DataFrame, blobs: pl.DataFrame, psf: Psf) -> pl.DataFrame:
    """Remove detections that claim the same light as a better one.

    The streak map and the blob map are read separately, so one object can appear in both, and a
    long streak can have two peaks. In the order of their score, each streak removes weaker streaks
    and weaker blobs that lie on it. A streak is dropped if a stronger blob sits at its middle.
    """
    middles, points = streaks.select("x", "y").to_numpy(), blobs.select("x", "y").to_numpy()
    reach, score = psf.fwhm(middles), blobs["score"].to_numpy()
    keep_streak, keep_blob = np.ones(len(streaks), bool), np.ones(len(blobs), bool)
    tree = KDTree(points)
    for index, one in enumerate(streaks.iter_rows(named=True)):
        rivals = tree.query_ball_point(middles[index], reach[index])
        if not keep_streak[index] or (score[rivals] > one["score"]).any():
            keep_streak[index] = False
            continue
        segment = [one[name] for name in SEGMENT]
        covered = distance_to(middles, *segment) < reach[index]
        covered[: index + 1] = False
        keep_streak &= ~covered
        near = np.array(
            tree.query_ball_point(middles[index], one["length"] / 2 + reach[index]), int
        )
        inside = near[distance_to(points[near], *segment) < reach[index]]
        keep_blob[inside[score[inside] <= one["score"]]] = False
    return pl.concat([streaks.filter(keep_streak), blobs.filter(keep_blob)], how="diagonal")


def _measure(found: pl.DataFrame, snr: np.ndarray, psf: Psf) -> pl.Series:
    """Measure the SNR of each detection on the image, with a filter of its own shape.

    The score of a network says how sure it is, not how bright the object is. The value measured
    here means the same as the SNR of the classical detector.
    """
    points = found.select("x", "y").to_numpy()
    matched = cv2.dilate(star_filter(snr, psf.sigma), np.ones((3, 3)))
    column, row = np.clip(np.rint(points).astype(int), 0, psf.size - 1).T
    values, shapes = matched[row, column].astype(float), psf.cov(points)
    for index in np.flatnonzero((found["label"] == "streak").to_numpy()):
        values[index] = trail_snr(snr, *found.select(SEGMENT).row(int(index)), shapes[index])
    return pl.Series(values)


def read_objects(
    maps: dict[str, np.ndarray], snr: np.ndarray, psf: Psf, length_scale: float, cfg: Tiling
) -> pl.DataFrame:
    """Turn the maps of a network into a table of detections like that of the classical detector.

    The columns are ``label``, those of ``SEGMENT``, ``snr`` measured on the image, ``evidence``
    (the log odds of the network's own score) and ``stretch`` (length in star widths).
    """
    found = read_maps(maps, psf, length_scale, cfg)
    evidence = pl.Series(logit(found["score"].to_numpy().clip(max=1 - 1e-6)))
    found = found.with_columns(
        snr=_measure(found, snr, psf), evidence=evidence, stretch=psf.stretch(found)
    )
    return found.select("label", *SEGMENT, "snr", "evidence", "stretch")


def combine(
    classical: pl.DataFrame,
    network: pl.DataFrame,
    snr: np.ndarray,
    psf: Psf,
    cfg: Combine,
    fit: Classical,
    run: Callable = map,
) -> pl.DataFrame:
    """Combine the classical detector with the streaks of a network.

    All detections of the classical detector are kept. The network often sees short streaks that
    the classical detector misses, but it also takes stretched stars for streaks. So each of its
    streaks has to pass the first test of the classical detector: a trail must explain the pixels
    clearly better than a single star. The fitted position and length replace those of the network.

    If both found the same streak, it is kept once, with the higher confidence. Blobs on an
    accepted streak are removed.

    ``classical`` and ``network`` need a column ``confidence``. ``fit`` holds the settings of the
    classical detector, and ``run`` works as in ``classical.detect``. The ``evidence`` of the
    result is the logarithm of the odds of its confidence, from which a confidence model of its own
    is fitted.
    """

    def distance(points: np.ndarray, one: dict) -> np.ndarray:
        """Distance of the points to a streak given as a row of a table."""
        return distance_to(points, *(one[name] for name in SEGMENT))

    streaks = classical.filter(label="streak").to_dicts()
    proposed = network.filter(
        pl.col("label") == "streak", pl.col("confidence") > cfg.min_confidence
    ).sort("confidence", descending=True)
    starts, nothing = proposed.select(SEGMENT).to_numpy(), np.empty((0, 2))
    jobs = [cut_out(snr, start, nothing, psf, fit) for start in starts]
    fits = run(fit_trail, filter(None, jobs))
    kept = proposed.filter([job is not None for job in jobs]).iter_rows(named=True)
    for one, fitted in zip(kept, fits, strict=True):
        if fitted is None:
            continue
        one |= dict(zip(SEGMENT, fitted[:4], strict=True)) | {"snr": fitted[5]}
        middle = np.array([[one["x"], one["y"]]])
        reach = fit.star_reach_fwhm * psf.fwhm(middle)[0]
        twin = next((s for s in streaks if distance(middle, s)[0] < reach), None)
        if twin:
            twin["confidence"] = max(twin["confidence"], one["confidence"])
        else:
            streaks.append(one)
    blobs = classical.filter(label="blob")
    points, free = blobs.select("x", "y").to_numpy(), np.ones(len(blobs), bool)
    for one in streaks:
        if one["confidence"] >= cfg.accept:
            free &= (
                distance(points, one) > fit.star_reach_fwhm * psf.fwhm([[one["x"], one["y"]]])[0]
            )
    merged = pl.concat([pl.DataFrame(streaks, schema=classical.schema), blobs.filter(free)])
    odds = pl.Series(logit(merged["confidence"].to_numpy().clip(max=1 - 1e-6)))
    return merged.drop("confidence").with_columns(evidence=odds, stretch=psf.stretch(merged))
