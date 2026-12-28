"""Streaks that prove themselves by moving.

A satellite that draws a streak of L pixels during an exposure of t seconds moves L / t pixels per
second, along the direction of the streak. If the next frame has a second streak where this speed
predicts it, both belong to one satellite. This test uses nothing but geometry and time. It is not
part of the detector. It is an independent check of the streaks that the scores rely on.
"""

import numpy as np
import polars as pl
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from starburst.config import Motion


def link_streaks(streaks: pl.DataFrame, cfg: Motion) -> np.ndarray:
    """Find all pairs of streaks that fit the motion of one satellite.

    A pair must come from the same camera within ``cfg.max_gap_s`` seconds, have about the same
    direction, lie on one line, and be as far apart as the length of the first streak predicts. The
    ends of a streak are uncertain by about ``cfg.end_error_px``, and for a short streak this turns
    into a large error of the direction. Short streaks therefore get wider limits.

    ``streaks`` needs ``x``, ``y``, ``angle``, ``length``, ``camera`` and ``seconds``. Returns one
    row per pair with the row numbers of the earlier and the later streak.
    """
    x, y, angle, length, seconds = (
        streaks[c].to_numpy() for c in ("x", "y", "angle", "length", "seconds")
    )
    camera, (first, second) = streaks["camera"].to_numpy(), np.indices((len(x), len(x)))
    gap = seconds[second] - seconds[first]
    near = (camera[first] == camera[second]) & (gap > 0) & (gap <= cfg.max_gap_s)
    first, second, gap = first[near], second[near], gap[near]
    dx, dy = x[second] - x[first], y[second] - y[first]
    cos, sin = np.cos(angle[first]), np.sin(angle[first])
    along, across = np.abs(dx * cos + dy * sin), np.abs(dy * cos - dx * sin)
    turn = np.abs((angle[second] - angle[first] + np.pi / 2) % np.pi - np.pi / 2)
    tilt = cfg.end_error_px / length
    max_turn = np.maximum(np.radians(cfg.max_turn_deg), np.hypot(tilt[first], tilt[second]))
    max_across = cfg.drift_px + np.maximum(cfg.drift, tilt[first]) * along
    error = np.abs(along * cfg.exposure_s / gap - length[first])
    fits = (turn < max_turn) & (across < max_across)
    fits &= error < cfg.length_error * length[first] + cfg.length_error_px
    return np.stack([first[fits], second[fits]], 1)


def satellites(count: int, links: np.ndarray) -> np.ndarray:
    """Give every streak the number of its satellite.

    Streaks that are linked directly or through others get the same number. A streak without a link
    counts as a satellite of its own. ``count`` is the number of streaks.
    """
    graph = coo_array((np.ones(len(links)), links.T), (count, count))
    return connected_components(graph, directed=False)[1]


def chance_links(streaks: pl.DataFrame, size: tuple[int, int], cfg: Motion) -> list[int]:
    """How many links would appear by chance.

    All streaks are moved to random places in the frame and linked again, 20 times. Returns the
    number of links of each attempt. If it is far below the real number, the real links mean
    something. ``size`` is (width, height) in pixels.
    """
    rng, count = np.random.default_rng(cfg.seed), len(streaks)
    return [
        len(link_streaks(streaks.with_columns(x=pl.Series(x), y=pl.Series(y)), cfg))
        for x, y in ((rng.uniform(0, side, count) for side in size) for _ in range(20))
    ]
