"""Checks on small made-up frames where the right answer is known.

None of them needs the raw data or trained weights, so they run anywhere in under a minute.
"""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch
from scipy.special import logit

from starburst.classical import detect
from starburst.config import load_config
from starburst.detect import predict_maps, read_maps
from starburst.evaluate import match, share
from starburst.labels import yolo_rows
from starburst.motion import link_streaks
from starburst.network import Detector
from starburst.preprocess import fit_sky, to_snr
from starburst.shapes import Psf, star_filter, trail
from starburst.stars import Camera, _first_guess, measure_camera, solve_plate
from starburst.synthetic import add_objects
from starburst.training import draw_targets
from starburst.truth import add_light_left, find_proposals, judge, truth_table

CFG = load_config()
ROUND = Psf(np.array([1024, 768]), 0, np.array([[1.8, 0.0, 1.8]]))
LABEL = {"snr": 50.0, "length": 0.0, "angle": 0.0, "width": 0.0, "sure": True}


@pytest.fixture
def rng():
    """Random numbers that are the same in every run."""
    return np.random.default_rng(0)


@pytest.fixture
def noise(rng):
    """Empty sky as the camera stores it, mean 2.5 and noise 0.65 counts, and one full pixel."""
    pixels = np.rint(rng.normal(2.5, 0.65, (768, 1024)).clip(0)).astype(np.uint16)
    pixels[0, 0] = 4095
    return pixels


def objects(*rows: dict) -> pl.DataFrame:
    """A label table of the given objects. What is not given comes from ``LABEL``."""
    return pl.DataFrame([LABEL | row for row in rows])


def scene(noise, rng, *rows):
    """SNR image of the empty sky with the given objects in it."""
    drawn = objects(*rows).with_columns(blur=pl.lit(1.0), slope=pl.lit(0.0))
    return to_snr(add_objects(noise, fit_sky(noise, CFG.sky), drawn, ROUND, rng), CFG.sky)


def test_noise_is_measured_below_one_count(noise):
    """The noise is found although most pixels hold one of three whole numbers."""
    sky = fit_sky(noise, CFG.sky)
    assert np.median(sky.sigma) == pytest.approx(0.65, abs=0.01)
    assert np.median(sky.mean) == pytest.approx(2.5, abs=0.01)
    assert to_snr(noise, CFG.sky)[9:].std() == pytest.approx(1, abs=0.02)


def test_noise_is_measured_when_half_the_sky_is_cut_at_zero(rng):
    """The noise is found although nearly half of the pixels were cut off at zero."""
    dark = np.rint(rng.normal(0.5, 3, (768, 1024)).clip(0)).astype(np.uint16)
    assert np.median(fit_sky(dark, CFG.sky).sigma) == pytest.approx(3, abs=0.1)


def test_filter_keeps_unit_noise(rng):
    """Noise of 1 is still 1 after the star filter, so its output is an SNR."""
    image = rng.normal(size=(500, 500)).astype(np.float32)
    assert star_filter(image, 1.3).std() == pytest.approx(1, abs=0.03)


def test_trail_of_length_zero_is_a_star():
    """A trail without length has the shape of a star."""
    dy, dx = np.mgrid[-9:10, -9:10]
    star = np.exp(-(dx**2 + dy**2) / (2 * 1.8))
    np.testing.assert_allclose(trail(dx, dy, 0.3, 0, 1.8 * np.eye(2)), star, atol=1e-4)


def test_added_star_has_the_requested_snr(noise, rng):
    """A synthetic star that is recorded and pre-processed has the SNR it was given."""
    snr = scene(noise, rng, {"label": "blob", "x": 500, "y": 400, "snr": 60.0})
    assert star_filter(snr, 1.8**0.5)[400, 500] == pytest.approx(60, rel=0.08)


def test_classical_detector_tells_a_trail_from_two_stars(noise, rng):
    """A trail is found with the right shape, and a close pair of stars is not taken for one."""
    places = rng.uniform([40, 40], [984, 340], (150, 2))
    stars = [{"label": "blob", "x": x, "y": y, "snr": 80.0} for x, y in places]
    pair = [{"label": "blob", "x": x, "y": 600, "snr": 80.0} for x in (300, 305)]
    one = {"label": "streak", "x": 700, "y": 600, "snr": 60.0, "length": 25.0, "angle": 0.5}
    found = detect(scene(noise, rng, *stars, *pair, one), CFG.classical)[0]
    streaks = found.filter(pl.col("label") == "streak", pl.col("y") > 500)
    assert len(streaks) == 1
    shape = streaks.select("x", "y", "length", "angle").row(0)
    assert shape == pytest.approx((700, 600, 25, 0.5), rel=0.1)


def test_targets_decode_to_the_labels_they_came_from():
    """Drawing the training maps and reading them back returns the same objects."""
    labels = objects(
        {"label": "streak", "x": 80.3, "y": 60.8, "length": 30.0, "angle": 1.1, "width": 6.0},
        {"label": "blob", "x": 180.6, "y": 200.2, "width": 6.0},
    )
    arrays = {name: labels[name].to_numpy() for name in ("sure", "length", "angle", "width")}
    arrays |= {"streak": np.array([True, False]), "points": labels.select("x", "y").to_numpy()}
    target = {
        k: v.numpy().astype(float) for k, v in draw_targets(arrays, 256, CFG.training).items()
    }
    maps = target | {"centre": logit(target["centre"].clip(1e-6, 1 - 1e-6))}
    found = read_maps(maps, ROUND, CFG.training.length_scale_px, CFG.tiling)
    columns = ["x", "y", "length", "angle"]
    np.testing.assert_allclose(found.select(columns), labels.select(columns), atol=1e-4)
    assert found["label"].to_list() == ["streak", "blob"]


@pytest.mark.parametrize("kind", ["cnn", "transformer"])
def test_network_covers_the_whole_frame(kind, rng):
    """The tiles cover a frame whose size does not fit the size of the tiles."""
    torch.manual_seed(0)
    model = Detector(CFG.network, kind).eval()
    maps = predict_maps(model, rng.normal(size=(1100, 1030)).astype(np.float32), CFG.tiling)
    assert maps["centre"].shape == (2, 550, 515)
    assert all(np.isfinite(part).all() for part in maps.values())


def test_matching_outcomes():
    """Every kind of outcome: hit, confused, a second detection of one star, and ignored."""
    truth = objects(
        {"label": "streak", "x": 100, "y": 100, "length": 30.0},
        {"label": "streak", "x": 300, "y": 100, "length": 30.0},
        {"label": "blob", "x": 500, "y": 100},
        {"label": "blob", "x": 700, "y": 100, "sure": False},
    )
    found = objects(
        {"label": "streak", "x": 104, "y": 101, "length": 26.0, "angle": 0.05},
        {"label": "blob", "x": 300, "y": 100},
        {"label": "blob", "x": 501, "y": 100},
        {"label": "blob", "x": 502, "y": 100},
        {"label": "blob", "x": 700, "y": 100},
    )
    detections, objects_ = match(found, truth, ROUND, CFG.evaluation)
    assert detections["outcome"].to_list() == ["hit", "confused", "hit", "false", "ignored"]
    assert objects_["outcome"].to_list() == ["hit", "confused", "hit", "ignored"]


def test_wilson_interval():
    """The interval for 85 of 86 agrees with the published formula."""
    assert share(85, 86) == pytest.approx([0.9884, 0.9370, 0.9979], abs=1e-4)


def test_yolo_box_of_a_streak():
    """The box is longer than the streak by its own width, and has class 1."""
    row = yolo_rows(
        objects({"label": "streak", "x": 512, "y": 384, "length": 20.0, "width": 4.0}), ROUND.size
    )
    kind, *corners = map(float, row.split())
    x, y = np.reshape(corners, (4, 2)).T * ROUND.size[:, None]
    assert kind == 1
    assert (np.ptp(x), np.ptp(y)) == pytest.approx((24, 4), abs=1e-2)


def test_motion_links_only_what_the_length_predicts():
    """A streak of 40 px in 0.2 s moves 2,000 px in 10 s. Another distance is no match."""
    row = {"camera": "a", "length": 40.0, "angle": 0.0, "y": 100.0}
    streaks = pl.DataFrame(
        [
            row | {"x": 100.0, "seconds": 0.0},
            row | {"x": 2100.0, "seconds": 10.0},
            row | {"x": 3000.0, "seconds": 10.0},
        ]
    )
    assert link_streaks(streaks, CFG.motion).tolist() == [[0, 1]]


def test_camera_direction_follows_from_the_drift(rng):
    """The direction of a made-up camera is recovered from the drift of the stars alone."""
    size, start = np.array([9568, 6380]), datetime(2026, 1, 1, tzinfo=UTC)
    stars = pl.DataFrame(
        {"ra": rng.uniform(0, 360, 9000), "dec": np.degrees(np.arcsin(rng.uniform(0.8, 1, 9000)))}
    ).with_columns(pmra=0.0, pmdec=0.0, epoch=2026.0, magnitude=pl.Series(rng.uniform(3, 7, 9000)))
    camera = Camera(hour_angle=-40.3, dec=66.2, east=(-0.6, 0.8), scale=6.0)
    times, points = [start + timedelta(seconds=30 * i) for i in range(4)], []
    order = stars["magnitude"].arg_sort().to_numpy()
    for when in times:
        places = _first_guess(stars, camera, when, size, CFG.stars)[1][order]
        places = places[((places > 0) & (places < size)).all(1)]
        points.append(places + rng.normal(0, 0.1, places.shape))
    measured = measure_camera(times, points, stars, size, CFG.stars)
    assert measured[:2] == pytest.approx((-40.3, 66.2), abs=1)
    assert solve_plate(points[1], stars, size, measured, times[1], CFG.stars)[1] < 0.2


def test_truth_keeps_what_moved_and_drops_what_stayed(noise, rng):
    """Of two trails without a catalogue star, only the one that left is a streak."""
    places = rng.uniform([40, 40], [900, 340], (150, 2))
    row = {"label": "streak", "snr": 60.0, "length": 25.0, "angle": 0.5, "y": 600}
    moving, resting, shift = row | {"x": 300}, row | {"x": 700}, 40

    def view(offset, *trails):
        """A frame of the same sky, shifted sideways, as SNR image, star shape and stars."""
        points = [{"label": "blob", "x": x + offset, "y": y, "snr": 80.0} for x, y in places]
        corner = [
            {"label": "blob", "x": x + offset, "y": 660, "snr": 80.0} for x in range(100, 900, 60)
        ]
        stars = objects(*points, *corner)
        moved = [trail | {"x": trail["x"] + offset} for trail in trails]
        known = stars.select("x", "y", "snr", ra=pl.col("x") - offset, dec=pl.col("y"))
        known = known.with_columns(pl.col("ra", "dec").round(3))
        return scene(noise, rng, *stars.to_dicts(), *moved), ROUND, known

    first, second = view(0, moving, resting), view(shift, resting)
    found, candidates, psf = detect(first[0], CFG.classical)
    blobs = found.filter(label="blob")
    proposals = find_proposals(candidates, blobs, first[2], psf, CFG.truth)
    proposals = add_light_left(proposals, first, [second], CFG.truth)
    judged = judge(proposals, psf.size, CFG.truth, CFG.classical)
    truth = truth_table(judged, first[2], CFG.truth).filter(pl.col("sure"), label="streak")
    assert truth["x"].to_list() == pytest.approx([300], abs=1)
    left = proposals.filter((pl.col("x") - 700).abs() < 3, (pl.col("y") - 600).abs() < 3)["left"]
    assert left.max() == pytest.approx(1, abs=0.15)
