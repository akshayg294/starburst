"""Scores: matching detections to the truth, fitting confidences, and counting."""

from itertools import pairwise

import numpy as np
import polars as pl
from scipy.spatial import KDTree
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from starburst.config import Evaluation
from starburst.shapes import Psf


def _near(centres: np.ndarray, points: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Find all pairs of a centre and a point that are closer than the radius of the centre.

    Returns two rows: the numbers of the centres and the numbers of the points.
    """
    lists = KDTree(points).query_ball_point(centres, radius)
    owner = np.repeat(np.arange(len(centres)), [len(near) for near in lists])
    return np.stack([owner, np.concatenate([*lists, []]).astype(int)])


def _split_offset(found: np.ndarray, true: np.ndarray, angle: np.ndarray) -> tuple:
    """Distance from the true to the found position, along and across the direction of the true
    object.
    """
    (dx, dy), cos, sin = (found - true).T, np.cos(angle), np.sin(angle)
    return np.abs(dx * cos + dy * sin), np.abs(dy * cos - dx * sin)


def match(
    found: pl.DataFrame, truth: pl.DataFrame, psf: Psf, cfg: Evaluation
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compare detections with the truth and add an ``outcome`` to every row of both tables.

    First, detections and true objects of the same class are paired one to one, closest pairs
    first. A detected star must be within 1.5 star widths of the true one. A detected streak must
    also be parallel to the true one within 10 degrees, or more if it is very short. It may be
    shifted along its own line by up to half its length, because the ends of a faint streak are
    hard to see.

    Paired objects are a ``hit``. For the rest there are these outcomes:

    * ``confused``: the detection lies on a missed object of the other class. This applies to both.
    * ``ignored``: the detection lies on something that is not sure, or the true object is not
      sure.
    * ``false``: a detection with nothing underneath. A second detection of the same object is also
      false. This is how a streak that is broken into pieces is punished.
    * ``missed``: a true object that nothing was matched to.

    ``truth`` has the columns of a label table. Returns the detections and the true objects.
    """
    at, places = found.select("x", "y").to_numpy(), truth.select("x", "y").to_numpy()
    is_streak, was_streak = ((t["label"] == "streak").to_numpy() for t in (found, truth))
    sure, length, angle = (truth[c].to_numpy() for c in ("sure", "length", "angle"))
    width, found_angle = psf.fwhm(places), found["angle"].to_numpy()
    limit = cfg.match_fwhm * width
    outcome = np.full(len(found), "false", object)
    fate = np.where(sure, "missed", "ignored").astype(object)

    for streak in (False, True):
        rows, columns = (
            np.flatnonzero(sure & (was_streak == streak)),
            np.flatnonzero(is_streak == streak),
        )
        if not len(rows) or not len(columns):
            continue
        slide = np.maximum(limit, cfg.match_slide * length)
        i, j = _near(places[rows], at[columns], (slide + limit * streak)[rows])
        i, j = rows[i], columns[j]
        along, across = _split_offset(at[j], places[i], angle[i])
        if streak:
            turn = np.abs((found_angle[j] - angle[i] + np.pi / 2) % np.pi - np.pi / 2)
            max_turn = np.maximum(np.radians(cfg.match_turn_deg), np.arctan2(width[i], length[i]))
            fits = (across < limit[i]) & (along < slide[i]) & (turn < max_turn)
            i, j, along, across = i[fits], j[fits], along[fits], across[fits]
        for pair in np.argsort(np.hypot(along, across)):
            if fate[i[pair]] == "missed" and outcome[j[pair]] == "false":
                fate[i[pair]] = outcome[j[pair]] = "hit"

    reach = np.maximum(limit, truth["width"].to_numpy() / 2)
    i, j = _near(places, at, length / 2 + reach)
    along, across = _split_offset(at[j], places[i], angle[i])
    on_top = np.hypot((along - length[i] / 2).clip(0), across) < reach[i]
    i, j = i[on_top & (outcome[j] == "false")], j[on_top & (outcome[j] == "false")]
    same = is_streak[j] == was_streak[i]
    mixed_up = ~same & (fate[i] == "missed")
    outcome[j[mixed_up]] = fate[i[mixed_up]] = "confused"
    outcome[j[~sure[i] & (same | was_streak[i])]] = "ignored"
    return (
        found.with_columns(outcome=pl.Series(outcome, dtype=pl.String)),
        truth.with_columns(outcome=pl.Series(fate, dtype=pl.String)),
    )


def _features(found: pl.DataFrame) -> np.ndarray:
    """The three numbers that the confidence is based on: SNR, evidence and length."""
    snr, evidence, stretch = (found[c].to_numpy() for c in ("snr", "evidence", "stretch"))
    return np.stack([np.log(snr.clip(0.1)), np.arcsinh(evidence), np.log1p(stretch)], 1)


def fit_confidence(real: pl.DataFrame, synthetic: pl.DataFrame) -> dict[str, list[float]]:
    """Fit a model that turns a detection into the probability that it is real.

    It is a logistic regression on the SNR, the evidence and the length in star widths, with one
    model per class. It is fitted on the validation frames, which the detectors were not trained
    on.

    False alarms can only be learned from the real objects. For the hits, the synthetic objects are
    added, because real frames have too few faint streaks. Together the synthetic hits weigh as
    much as the real ones, so their number does not matter.

    Returns the coefficients and the constant of each model.
    """
    models = {}
    for label in ("blob", "streak"):
        judged = real.filter(pl.col("label") == label, pl.col("outcome") != "ignored")
        extra, hit = synthetic.filter(label=label, outcome="hit"), judged["outcome"] == "hit"
        weight = [np.where(hit, 0.5, 1), np.full(len(extra), hit.sum() / 2 / len(extra))]
        model = LogisticRegression().fit(
            _features(pl.concat([judged, extra])),
            np.append(hit, np.ones(len(extra), bool)),
            np.concatenate(weight),
        )
        models[label] = [*model.coef_[0], *model.intercept_]
    return models


def add_confidence(found: pl.DataFrame, models: dict[str, list[float]]) -> pl.DataFrame:
    """Add the column ``confidence``, between 0 and 1, with fitted models."""
    chance = np.zeros(len(found))
    for label, (*slope, start) in models.items():
        rows = (found["label"] == label).to_numpy()
        chance[rows] = expit(_features(found)[rows] @ slope + start)
    return found.with_columns(confidence=pl.Series(chance))


def share(hits: float, total: float) -> list[float]:
    """A proportion with its 95% interval, as a list [value, lower limit, upper limit].

    The Wilson interval is used, which stays correct for small numbers and near 0 and 1.
    """
    if not total:
        return [float("nan"), 0, 1]
    z, p = norm.ppf(0.975), hits / total
    middle, spread = p + z**2 / 2 / total, z * np.sqrt(p * (1 - p) / total + (z / 2 / total) ** 2)
    low, high = ((middle + s * spread) / (1 + z**2 / total) for s in (-1, 1))
    return [p, float(max(low, 0)), float(min(high, 1))]


def score(found: pl.DataFrame, truth: pl.DataFrame, frames: int, cfg: Evaluation) -> dict:
    """Compute all scores of one method on one split.

    ``found`` and ``truth`` are results of ``match``, and ``frames`` is the number of frames. For
    each class the result holds the counts, precision, recall and F1, the false alarms per frame,
    the entries of the confusion matrix, and the recall in steps of SNR. Objects with the outcome
    ``ignored`` do not count.
    """
    result = {}
    for label, other in (("streak", "blob"), ("blob", "streak")):
        claimed = found.filter(pl.col("label") == label, pl.col("outcome") != "ignored")
        real = truth.filter(pl.col("label") == label, "sure")
        hits, snr = (real["outcome"] == "hit").to_numpy(), real["snr"].to_numpy()
        count = int(hits.sum())
        result[label] = {
            "true": len(real),
            "found": count,
            "false": len(claimed) - count,
            "precision": share(count, len(claimed)),
            "recall": share(count, len(real)),
            "f1": 2 * count / max(len(claimed) + len(real), 1),
            "false_per_frame": (len(claimed) - count) / frames,
            "called_" + other: real.filter(outcome="confused").height,
            "missed": real.filter(outcome="missed").height,
            "false_on_nothing": claimed.filter(outcome="false").height,
            "recall_by_snr": [
                [low, high, *share(hits[inside].sum(), inside.sum())]
                for low, high in pairwise(cfg.snr_steps[label])
                if (inside := (snr >= low) & (snr < high)).any()
            ],
        }
    result["streak"]["by_length"] = _recall_by_length(truth, cfg)
    return result


def _recall_by_length(truth: pl.DataFrame, cfg: Evaluation) -> list[list[float]]:
    """Recall of streaks by length in star widths (rows) and by SNR (columns)."""
    streaks = truth.filter(pl.col("label") == "streak", "sure")
    return [
        [
            streaks.filter(
                pl.col("stretch").is_between(*lengths, closed="left"),
                pl.col("snr").is_between(*snrs, closed="left"),
            )["outcome"]
            .eq("hit")
            .mean()
            for snrs in pairwise(cfg.length_snr_steps)
        ]
        for lengths in pairwise([0, *cfg.length_steps, 1e9])
    ]
