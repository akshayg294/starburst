"""The command line: ``uv run starburst <stage>``.

The pipeline is a chain of stages. Each stage reads what earlier stages wrote, so any stage can be
repeated alone. Intermediate results go to ``data/work/``, and results to hand over to
``outputs/``:

=========  ==================================================  ====================================
stage      what it does                                        what it writes
=========  ==================================================  ====================================
classical  pre-processing and the classical detector           work: snr, psf, candidates,
                                                               detections/classical
labels     star positions, training labels, synthetic objects  work: cameras.json, stars, labels
                                                               outputs: labels_yolo
truth      which streaks are real, for scoring only            work: truth
train      trains the networks                                 outputs: weights
detect     runs the networks on every frame                    work: detections/<network>
evaluate   confidences, the combined detector and all scores   work: detections/combined, outcomes
                                                               outputs: weights/confidence.json,
                                                               metrics.json
predict    runs the final detector on raw frames               outputs: detections_all30.csv,
                                                               overlays
=========  ==================================================  ====================================

Most stages work on several frames in parallel. The functions that do the work for one frame
start with an underscore and take the name of the frame and the settings.
"""

import argparse
import json
import multiprocessing
import os
import time
import zlib
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch

from starburst.classical import detect
from starburst.config import Config, load_config
from starburst.detect import combine, predict_maps, read_objects
from starburst.evaluate import add_confidence, fit_confidence, match, score, share
from starburst.labels import YOLO_CONFIG, as_labels, checked_labels, yolo_rows
from starburst.motion import chance_links, link_streaks, satellites
from starburst.network import Detector
from starburst.overlay import save_overlay
from starburst.preprocess import fit_sky, read_header, read_pixels, to_snr
from starburst.shapes import Psf
from starburst.stars import (
    Camera,
    download_catalogue,
    expected_stars,
    measure_camera,
    solve_plate,
)
from starburst.synthetic import add_objects, draw_objects
from starburst.training import load_network, train
from starburst.truth import add_light_left, find_proposals, judge, truth_table


def pool(workers: int, threads: int = 1) -> ProcessPoolExecutor:
    """Start worker processes, each limited to a number of threads.

    Without the limit, every worker would use all cores and they would slow each other down. The
    workers are fresh processes instead of copies of this one, because Polars and PyTorch can
    hang in a copy.
    """
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    spawn = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(workers, spawn, cv2.setNumThreads, (threads,))


def for_each(work: Callable, items: Iterable, cfg: Config, workers: int = 0) -> list:
    """Run ``work(item, cfg)`` for all items in parallel and return the results in order.

    Without ``workers``, the number in the settings is used.
    """
    with pool(workers or cfg.runtime.workers, cfg.runtime.threads) as processes:
        return list(processes.map(partial(work, cfg=cfg), items))


def at(cfg: Config, *parts: str) -> Path:
    """Path of an intermediate file. Its folder is created if it does not exist."""
    path = cfg.paths.work.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def output(cfg: Config, *parts: str) -> Path:
    """Path of a file to hand over. Its folder is created if it does not exist."""
    path = cfg.paths.outputs.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def raw(cfg: Config, frame: str) -> Path:
    """Path of the raw FITS file of a frame."""
    return cfg.paths.raw / f"{frame}.fits"


def load(cfg: Config, *parts: str) -> pl.DataFrame:
    """Read an intermediate table."""
    return pl.read_parquet(at(cfg, *parts))


def load_psf(cfg: Config, frame: str) -> Psf:
    """Read the star shape of a frame."""
    with np.load(at(cfg, "psf", f"{frame}.npz")) as stored:
        return Psf(**stored)


def load_snr(cfg: Config, frame: str, copy: str) -> np.ndarray:
    """Read the SNR image of a frame.

    ``copy`` is ``real`` for the frame itself, or ``synthetic0`` and so on for a copy of it with
    synthetic objects.
    """
    return np.load(at(cfg, "snr", f"{frame}.{copy}.npy")).astype(np.float32)


def rounded(snr: np.ndarray) -> np.ndarray:
    """Reduce an SNR image to 16 bits per pixel, half the size it has in memory."""
    return snr.clip(-6e4, 6e4).astype(np.float16)


def load_streaks(cfg: Config) -> pl.DataFrame:
    """All true streaks of all frames, with the camera and the time of their frame in seconds."""
    tables = []
    for frame in cfg.split.frames:
        camera, when = read_header(raw(cfg, frame))
        streaks = load(cfg, "truth", f"{frame}.parquet").filter(pl.col("sure"), label="streak")
        tables.append(
            streaks.with_columns(
                frame=pl.lit(frame),
                camera=pl.lit(camera),
                seconds=pl.lit(when.timestamp()),
            )
        )
    return pl.concat(tables)


def save_json(table: dict, path: Path) -> None:
    """Write a dictionary as JSON with one line per entry."""
    lines = (f"{json.dumps(key)}: {json.dumps(value)}" for key, value in table.items())
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def with_confidence(found: pl.DataFrame, cfg: Config, method: str) -> pl.DataFrame:
    """Add the confidence to detections, using the model that ``evaluate`` fitted for a method."""
    models = json.loads(output(cfg, "weights", "confidence.json").read_text())
    return add_confidence(found, models[method])


def open_network(cfg: Config, name: str) -> Detector:
    """Read a trained network. Its recipe says whether it is a CNN or a Transformer."""
    kind = cfg.training.recipes[name[:-2]].kind
    return load_network(output(cfg, "weights", f"{name}.pt"), cfg.network, kind)


def classical_stage(cfg: Config, _: list[str]) -> None:
    """Turn every raw frame into an SNR image and run the classical detector on it."""
    for_each(_classical_frame, cfg.split.frames, cfg)


def _classical_frame(frame: str, cfg: Config) -> None:
    """Pre-process one frame, run the classical detector and store what both produce."""
    snr = to_snr(read_pixels(raw(cfg, frame)), cfg.sky)
    with pool(cfg.runtime.threads) as fits:
        found, candidates, psf = detect(snr, cfg.classical, partial(fits.map, chunksize=16))
    np.save(at(cfg, "snr", f"{frame}.real.npy"), rounded(snr))
    np.savez(at(cfg, "psf", f"{frame}.npz"), **psf._asdict())
    candidates.write_parquet(at(cfg, "candidates", f"{frame}.parquet"))
    found.write_parquet(at(cfg, "detections", "classical", f"{frame}.real.parquet"))


def _bright_first(cfg: Config, frame: str) -> pl.DataFrame:
    """Stars that the classical detector found in a frame, brightest first."""
    found = load(cfg, "detections", "classical", f"{frame}.real.parquet")
    return found.filter(label="blob").sort("snr", descending=True)


def labels_stage(cfg: Config, _: list[str]) -> None:
    """Make the training labels.

    The star catalogue is downloaded if it is not there yet. Then the direction of each camera is
    measured, and every frame gets its star positions, its labels and its synthetic copies.
    """
    if not cfg.paths.catalogue.exists():
        download_catalogue(cfg.paths.catalogue, cfg.stars)
    names = sorted({read_header(raw(cfg, frame))[0] for frame in cfg.split.frames})
    cameras = dict(zip(names, for_each(_find_camera, names, cfg), strict=True))
    for name, camera in cameras.items():
        print(f"{name}: hour angle {camera.hour_angle:.1f}, declination {camera.dec:.1f}")
    stored = {name: camera._asdict() for name, camera in cameras.items()}
    at(cfg, "cameras.json").write_text(json.dumps(stored, indent=1))
    for_each(_label_frame, cfg.split.frames, cfg)
    output(cfg, "labels_yolo", "data.yaml").write_text(YOLO_CONFIG)


def _find_camera(name: str, cfg: Config) -> Camera:
    """Measure where one camera looks, from the brightest stars in all of its frames."""
    times, points = [], []
    for frame in cfg.split.frames:
        camera, when = read_header(raw(cfg, frame))
        if camera == name:
            times.append(when)
            points.append(_bright_first(cfg, frame).select("x", "y").head(500).to_numpy())
    size = load_psf(cfg, cfg.split.frames[0]).size
    return measure_camera(times, points, pl.read_parquet(cfg.paths.catalogue), size, cfg.stars)


def _label_frame(frame: str, cfg: Config) -> None:
    """Find the catalogue stars in one frame, make its labels, and make its synthetic copies.

    The random numbers depend only on the name of the frame and the number of the copy, so a
    second run gives the same copies.
    """
    pixels, psf = read_pixels(raw(cfg, frame)), load_psf(cfg, frame)
    catalogue, blobs = pl.read_parquet(cfg.paths.catalogue), _bright_first(cfg, frame)
    name, when = read_header(raw(cfg, frame))
    camera = Camera(**json.loads(at(cfg, "cameras.json").read_text())[name])
    points = blobs.select("x", "y").to_numpy()
    places, error = solve_plate(points, catalogue, psf.size, camera, when, cfg.stars)
    print(f"{frame}: stars placed to {error:.2f} px", flush=True)
    stars = expected_stars(places, catalogue, blobs, psf, cfg.stars)
    stars.write_parquet(at(cfg, "stars", f"{frame}.parquet"))

    found = load(cfg, "detections", "classical", f"{frame}.real.parquet")
    candidates = load(cfg, "candidates", f"{frame}.parquet")
    checked = checked_labels(found, candidates, stars, psf, cfg.labels, cfg.classical)
    tables = {"real.checked": checked, "real.classical": as_labels(found, psf, cfg.labels)}
    for split in ("train", "val"):
        if frame in getattr(cfg.split, split):
            yolo = output(cfg, "labels_yolo", "labels", split, f"{frame}.txt")
            yolo.write_text(yolo_rows(checked, psf.size))

    sky, occupied = fit_sky(pixels, cfg.sky), checked.select("x", "y").to_numpy()
    for copy in (f"synthetic{i}" for i in range(cfg.synthetic.copies)):
        rng = np.random.default_rng([zlib.crc32(frame.encode()), int(copy[-1])])
        objects = draw_objects(psf, occupied, cfg.synthetic, rng)
        changed = add_objects(pixels, sky, objects, psf, rng)
        np.save(at(cfg, "snr", f"{frame}.{copy}.npy"), rounded(to_snr(changed, cfg.sky)))
        tables[f"{copy}.objects"] = as_labels(objects, psf, cfg.labels)
        tables[f"{copy}.checked"] = pl.concat([checked, tables[f"{copy}.objects"]])
    for kind, table in tables.items():
        table.write_parquet(at(cfg, "labels", f"{frame}.{kind}.parquet"))


def truth_stage(cfg: Config, _: list[str]) -> None:
    """Decide which streaks are real, by looking for them in the other frames of each field."""
    for_each(_truth_frame, cfg.split.frames, cfg)


def _truth_frame(frame: str, cfg: Config) -> None:
    """Write the table of true objects of one frame. The module ``truth`` explains the rule."""

    def view(name: str) -> tuple[np.ndarray, Psf, pl.DataFrame]:
        """SNR image, star shape and stars of a frame. Only the needed pixels are read."""
        snr = np.load(at(cfg, "snr", f"{name}.real.npy"), mmap_mode="r")
        return snr, load_psf(cfg, name), load(cfg, "stars", f"{name}.parquet")

    snr, psf, stars = view(frame)
    candidates = load(cfg, "candidates", f"{frame}.parquet")
    proposals = find_proposals(candidates, _bright_first(cfg, frame), stars, psf, cfg.truth)
    others = (view(name) for name in cfg.split.frames if name != frame)
    proposals = add_light_left(proposals, (snr, psf, stars), others, cfg.truth)
    judged = judge(proposals, psf.size, cfg.truth, cfg.classical)
    truth_table(judged, stars, cfg.truth).write_parquet(at(cfg, "truth", f"{frame}.parquet"))


def train_stage(cfg: Config, names: list[str]) -> None:
    """Train networks.

    A network is named after its recipe and its seed, for example ``cnn-0``. Without names, every
    recipe is trained with every seed. The seed sets the first weights and the choice of tiles.
    """
    runs = [f"{recipe}-{seed}" for seed in cfg.training.seeds for recipe in cfg.training.recipes]
    for_each(_train_run, names or runs, cfg, cfg.training.parallel)


def _train_run(name: str, cfg: Config) -> None:
    """Train one network and write its weights.

    The recipe says which labels to learn from and whether to add the copies with synthetic
    objects. All recipes use the same validation tiles, so their loss curves can be compared.
    """
    recipe = cfg.training.recipes[name[:-2]]

    def frames(split: list[str], labels: str, synthetic: bool) -> list[tuple]:
        """Pairs of an SNR image and its label table."""
        copies = ["real", *(f"synthetic{i}" for i in range(cfg.synthetic.copies) if synthetic)]
        pairs = [f"{frame}.{copy}" for frame in split for copy in copies]
        return [
            (at(cfg, "snr", f"{p}.npy"), load(cfg, "labels", f"{p}.{labels}.parquet"))
            for p in pairs
        ]

    training = frames(cfg.split.train, recipe.labels, recipe.synthetic)
    validation = frames(cfg.split.val, "checked", True)
    path = output(cfg, "weights", f"{name}.pt")
    train(path, training, validation, recipe, int(name[-1]), cfg.training, cfg.network)


def networks(cfg: Config) -> list[str]:
    """Names of all networks that have weights."""
    return sorted(path.stem for path in cfg.paths.outputs.glob("weights/*.pt"))


def copies(cfg: Config) -> list[tuple[str, str]]:
    """What the detectors run on: all real frames, and synthetic copies of the held-out ones."""
    held_out = cfg.split.val + cfg.split.test
    return [(f, "real") for f in cfg.split.frames] + [(f, "synthetic0") for f in held_out]


def detect_stage(cfg: Config, names: list[str]) -> None:
    """Run detectors on all frames.

    ``names`` can hold names of networks and ``classical``. Without names, everything runs. The
    classical detector has already seen the real frames, so it only runs on the synthetic copies.
    """
    names = names or ["classical", *networks(cfg)]
    jobs = [(name, *copy) for name in names for copy in copies(cfg)]
    for_each(_detect_frame, [j for j in jobs if (j[0], j[2]) != ("classical", "real")], cfg)


def _detect_frame(job: tuple[str, str, str], cfg: Config) -> None:
    """Run one detector on one copy of one frame. ``job`` is (detector, frame, copy)."""
    name, frame, copy = job
    snr, psf = load_snr(cfg, frame, copy), load_psf(cfg, frame)
    if name == "classical":
        with pool(cfg.runtime.threads) as fits:
            found = detect(snr, cfg.classical, partial(fits.map, chunksize=16))[0]
    else:
        torch.set_num_threads(cfg.runtime.threads)
        maps = predict_maps(open_network(cfg, name), snr, cfg.tiling)
        found = read_objects(maps, snr, psf, cfg.training.length_scale_px, cfg.tiling)
    found.write_parquet(at(cfg, "detections", name, f"{frame}.{copy}.parquet"))


def truth_of(frame: str, cfg: Config, copy: str = "real") -> pl.DataFrame:
    """What a detector should find in a frame, or in a synthetic copy of it.

    In a synthetic copy only the added objects count. The real ones are already scored in the
    real frame.
    """
    if copy == "real":
        return load(cfg, "truth", f"{frame}.parquet")
    return load(cfg, "labels", f"{frame}.{copy}.objects.parquet")


def matched(
    frame: str, cfg: Config, method: str, copy: str = "real", accepted: bool = True
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compare the detections of one method in one frame with the truth.

    Returns the detections and the true objects, both with their outcome (see
    ``evaluate.match``). With ``accepted``, only detections whose confidence is high enough
    count. Without it all count, which is needed to fit the confidence in the first place.
    """
    psf, found = load_psf(cfg, frame), load(cfg, "detections", method, f"{frame}.{copy}.parquet")
    if accepted:
        found = with_confidence(found, cfg, method)
        found = found.filter(pl.col("confidence") >= cfg.combine.accept)
    truth = truth_of(frame, cfg, copy)
    pair = match(found, truth.with_columns(stretch=psf.stretch(truth)), psf, cfg.evaluation)
    return tuple(table.with_columns(frame=pl.lit(frame)) for table in pair)


def matched_split(
    cfg: Config, method: str, split: str, copy: str = "real", accepted: bool = True
) -> list[pl.DataFrame]:
    """The result of ``matched`` for all frames of a split, joined into two tables."""
    pairs = [matched(frame, cfg, method, copy, accepted) for frame in getattr(cfg.split, split)]
    return [pl.concat(tables) for tables in zip(*pairs, strict=True)]


def _fit_confidence(method: str, cfg: Config) -> dict[str, list[float]]:
    """Fit the confidence model of one method on the validation frames."""
    real, synthetic = (
        matched_split(cfg, method, "val", c, False)[0] for c in ("real", "synthetic0")
    )
    return fit_confidence(real, synthetic)


def _combine_frame(item: tuple[str, str], cfg: Config) -> None:
    """Combine the classical detector and the network in one copy of one frame."""
    (frame, copy), snr = item, load_snr(cfg, *item)
    inputs = (
        with_confidence(load(cfg, "detections", method, f"{frame}.{copy}.parquet"), cfg, method)
        for method in ("classical", cfg.combine.network)
    )
    found = combine(*inputs, snr, load_psf(cfg, frame), cfg.combine, cfg.classical)
    found.write_parquet(at(cfg, "detections", "combined", f"{frame}.{copy}.parquet"))


def _score_method(method: str, cfg: Config) -> dict:
    """Score one method on every split, and on the synthetic objects in the held-out frames.

    Also stores the outcome of every detection and of every true object in the real frames.
    """
    result, outcomes = {}, []
    for split in ("train", "val", "test"):
        for copy in ("real", "synthetic0"):
            frames = getattr(cfg.split, split)
            if not at(cfg, "detections", method, f"{frames[0]}.{copy}.parquet").exists():
                continue
            found, truth = matched_split(cfg, method, split, copy)
            name = split if copy == "real" else f"{split}_synthetic"
            result[name] = score(found, truth, len(frames), cfg.evaluation)
            if copy == "real":
                outcomes.append([t.with_columns(split=pl.lit(split)) for t in (found, truth)])
    for kind, tables in zip(("found", "true"), zip(*outcomes, strict=True), strict=True):
        pl.concat(tables).write_parquet(at(cfg, "outcomes", f"{method}.{kind}.parquet"))
    return result


def _check_labels(frame: str, cfg: Config) -> list[int]:
    """Count the streak labels of one frame, and how many of them are real streaks.

    Returns both numbers for the detections of the classical detector as they are, and then both
    for the labels after the check against the star catalogue.
    """
    counts = []
    for kind in ("classical", "checked"):
        labels = load(cfg, "labels", f"{frame}.real.{kind}.parquet").filter("sure")
        labels = labels.filter(label="streak")
        judged = match(labels, truth_of(frame, cfg), load_psf(cfg, frame), cfg.evaluation)[0]
        judged = judged.filter(pl.col("outcome") != "ignored")
        counts += [len(judged), judged.filter(outcome="hit").height]
    return counts


def _follow_satellites(cfg: Config) -> tuple[pl.DataFrame, dict]:
    """Link the true streaks of different frames to satellites.

    Returns the streaks with the number of their satellite and with ``confirmed``, which is true
    if the motion links a streak to another frame. Also returns the counts.
    """
    streaks = load_streaks(cfg)
    links = link_streaks(streaks, cfg.motion)
    streaks = streaks.with_columns(
        satellite=satellites(len(streaks), links),
        confirmed=pl.Series(np.isin(np.arange(len(streaks)), links)),
    )
    size = load_psf(cfg, cfg.split.val[0]).size
    return streaks, {
        "streaks": len(streaks),
        "links": len(links),
        "confirmed": streaks["confirmed"].sum(),
        "links_by_chance": chance_links(streaks, size, cfg.motion),
    }


def _score_satellites(streaks: pl.DataFrame, methods: list[str], cfg: Config) -> dict:
    """Compare the methods satellite by satellite, on the test frames.

    Several streaks can belong to one satellite, so they are not independent tests. The interval
    of the recall is therefore computed as if each satellite had been tested once. ``gained``
    counts what the combined detector finds and the classical one misses.
    """
    keys, recall, hits = ["frame", "x", "y"], {}, {}
    for method in methods:
        true = load(cfg, "outcomes", f"{method}.true.parquet").filter(split="test")
        table = streaks.join(true.select(*keys, "outcome"), on=keys, maintain_order="left")
        hits[method], count = table["outcome"] == "hit", table["satellite"].n_unique()
        recall[method] = share(hits[method].mean() * count, count)
    gained = table.filter(hits["combined"] & ~hits["classical"])
    return {
        "test_satellites": count,
        "gained_streaks": len(gained),
        "gained_satellites": gained["satellite"].n_unique(),
        "recall_per_satellite": recall,
    }


def _faintest(streaks: pl.DataFrame, cfg: Config) -> dict:
    """The faintest streaks and stars in all 30 frames.

    ``streak`` lists the faintest true streaks, and ``streak_found`` the faintest among those that
    the combined detector finds. ``confirmed`` says whether the motion links a streak to another
    frame. ``blob`` lists the faintest detected stars that the catalogue confirms, with the SNR
    that the detector measured.
    """
    keys = ["frame", "x", "y", "snr"]
    true = load(cfg, "outcomes", "combined.true.parquet").select(*keys[:3], "outcome")
    streaks = streaks.join(true, on=keys[:3]).sort("snr")
    stars = load(cfg, "outcomes", "combined.found.parquet").filter(label="blob", outcome="hit")
    tables = {
        "streak": streaks.select(*keys, "length", "confirmed", "outcome"),
        "streak_found": streaks.filter(outcome="hit").select(*keys, "length", "confirmed"),
        "blob": stars.sort("snr").select(keys),
    }
    count = cfg.evaluation.faintest
    return {name: table.head(count).to_dicts() for name, table in tables.items()}


def evaluate_stage(cfg: Config, _: list[str]) -> None:
    """Fit the confidences, combine the detectors, score everything and write the results.

    The confidences are fitted on validation frames. The combined detector needs the confidences
    of its two parts, and then gets a confidence model of its own.
    """
    methods = ["classical", *networks(cfg)]
    models = dict(zip(methods, for_each(_fit_confidence, methods, cfg), strict=True))
    save_json(models, output(cfg, "weights", "confidence.json"))
    for_each(_combine_frame, copies(cfg), cfg)
    models["combined"] = _fit_confidence("combined", cfg)
    save_json(models, output(cfg, "weights", "confidence.json"))
    methods.append("combined")
    results = dict(zip(methods, for_each(_score_method, methods, cfg), strict=True))
    for method in methods:
        one = results[method]["test"]["streak"]
        print(f"{method:18} {one['found']} of {one['true']} test streaks, {one['false']} false")
    streaks, motion = _follow_satellites(cfg)
    results["motion"] = motion | _score_satellites(streaks, methods, cfg)
    results["faintest"] = _faintest(streaks, cfg)
    counts = for_each(_check_labels, cfg.split.train + cfg.split.val, cfg)
    names = ("classical", "classical_right", "checked", "checked_right")
    results["streak_labels"] = dict(zip(names, np.sum(counts, 0).tolist(), strict=True))
    short = json.loads(json.dumps(results), parse_float=lambda text: round(float(text), 4))
    save_json(short, output(cfg, "metrics.json"))


def _run_frame(
    path: Path, model: Detector, fits: ProcessPoolExecutor, cfg: Config
) -> tuple[np.ndarray, pl.DataFrame, dict[str, float]]:
    """Run the final detector on one raw frame, from the file to the accepted detections.

    ``model`` is the network that is combined with the classical detector, and ``fits`` are worker
    processes for the trail fits. Returns the SNR image, the detections, and how many seconds each
    step took.
    """
    seconds, run = {}, partial(fits.map, chunksize=16)

    def timed(step: str, work: Callable, *arguments: object) -> object:
        """Return ``work(*arguments)`` and note how long it took."""
        start = time.perf_counter()
        result = work(*arguments)
        seconds[step] = time.perf_counter() - start
        return result

    pixels = timed("read", read_pixels, path)
    snr = timed("pre-process", to_snr, pixels, cfg.sky)
    classical, _, psf = timed("classical", detect, snr, cfg.classical, run)
    snr = rounded(snr).astype(np.float32)
    maps = timed("network", predict_maps, model, snr, cfg.tiling)

    def join() -> pl.DataFrame:
        """Read out the network, combine both detectors and keep what is confident enough."""
        learned = read_objects(maps, snr, psf, cfg.training.length_scale_px, cfg.tiling)
        learned = with_confidence(learned, cfg, cfg.combine.network)
        first = with_confidence(classical, cfg, "classical")
        found = combine(first, learned, snr, psf, cfg.combine, cfg.classical, fits.map)
        found = with_confidence(found, cfg, "combined")
        return found.filter(pl.col("confidence") >= cfg.combine.accept)

    found = timed("combine", join)
    return snr, found, seconds | {"total": sum(seconds.values())}


def as_csv(found: pl.DataFrame, frame: str) -> pl.DataFrame:
    """Bring detections into the form of the delivered CSV, streaks first.

    Positions, lengths and SNR are rounded to 2 decimals and angles are given in degrees.
    """
    return found.sort("label", "confidence", descending=True).select(
        pl.lit(frame).alias("image"),
        pl.col("label").alias("class"),
        pl.col("x", "y", "snr").round(2),
        pl.col("confidence").round(4),
        pl.col("length").round(2).alias("length_px"),
        pl.col("angle").degrees().round(2).alias("angle_deg"),
    )


def predict_stage(cfg: Config, files: list[str]) -> None:
    """Run the final detector on raw frames, and write a CSV with the detections and an annotated
    image of each frame.

    Without ``files``, all frames of the split are run, and the results are the ones to hand over.
    With ``files``, which are paths of FITS files, the results go to a folder ``predictions``, so
    that nothing is overwritten. The time of every step is printed.
    """
    paths = [Path(file) for file in files] or [raw(cfg, frame) for frame in cfg.split.frames]
    folder, name = ("predictions", "detections.csv") if files else ("", "detections_all30.csv")
    torch.set_num_threads(cfg.runtime.predict_cores)
    cv2.setNumThreads(cfg.runtime.predict_cores)
    model, tables = open_network(cfg, cfg.combine.network), []
    with pool(cfg.runtime.predict_cores) as fits:
        for path in paths:
            snr, found, seconds = _run_frame(path, model, fits, cfg)
            tables.append(as_csv(found, path.stem))
            save_overlay(output(cfg, folder, "overlays", f"{path.stem}.jpg"), snr, found)
            steps = (f"{step} {spent:.1f} s" for step, spent in seconds.items())
            print(path.stem, *steps, flush=True)
    pl.concat(tables).write_csv(output(cfg, folder, name))


STAGES = {
    "classical": classical_stage,
    "labels": labels_stage,
    "truth": truth_stage,
    "train": train_stage,
    "detect": detect_stage,
    "evaluate": evaluate_stage,
    "predict": predict_stage,
}


def main() -> None:
    """Read the command line and run one stage."""
    parser = argparse.ArgumentParser(description="Find stars and satellite streaks.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("names", nargs="*", help="networks to train or run, or files to predict")
    arguments = parser.parse_args()
    STAGES[arguments.stage](load_config(), arguments.names)
