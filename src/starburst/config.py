"""The settings of the pipeline, read from ``configs/`` and checked.

The files in ``configs/`` hold every value. The classes below only list which settings exist and of
which type they are. A setting that is missing, misspelled or of the wrong
type raises an error when the program starts.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

Range = tuple[float, float]


class Section(BaseModel):
    """Base of all sections: values cannot be changed later, and unknown names are errors."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Paths(Section):
    """Where files are."""

    raw: Path
    catalogue: Path
    work: Path
    outputs: Path


class Runtime(Section):
    """How much of the machine is used."""

    workers: int
    threads: int
    predict_cores: int


class Split(Section):
    """Names of the frames for training, validation and testing."""

    train: list[str]
    val: list[str]
    test: list[str]

    @model_validator(mode="after")
    def _no_frame_twice(self) -> "Split":
        """Refuse a split in which a frame appears twice."""
        if len(set(self.frames)) < len(self.frames):
            raise ValueError("a frame is in two splits")
        return self

    @property
    def frames(self) -> list[str]:
        """All frames, in the order training, validation, test."""
        return self.train + self.val + self.test


class Sky(Section):
    """Pre-processing: level and noise of the sky, stripes and hot pixels."""

    mesh_px: int
    steps: int
    top_quantile: float
    usable_share: Range
    stripe_window: int
    stripe_clip: float
    hot_snr: float
    hot_ratio: float


class Shape(Section):
    """Measuring the shape of a star."""

    first_sigma: float
    star_snr: Range
    stamp_radius: int
    rounds: int
    order: int
    border_px: int


class Classical(Section):
    """The classical detector."""

    psf: Shape
    star_snr: float
    cap: float
    peak_radius_px: int
    border_px: int
    spike_sigma_px: float
    centroid_radius_px: int
    centroid_rounds: int
    halo_scale_px: float
    halo_power: float
    halo_reach_px: float
    patch_snr: float
    min_patch_px: int
    min_stretch_fwhm: float
    bright_star_snr: float
    line_length_px: int
    line_doublings: int
    line_angles: int
    line_snr: float
    merge_gap_px: float
    merge_angle_deg: float
    merge_offset_px: float
    margin_px: float
    star_reach_fwhm: float
    min_pixels: int
    min_reach_px: float
    max_length_px: float
    log_width_limit: float
    min_star_evidence: float
    duplicate_px: float
    trail_snr: float
    min_length_fwhm: float
    min_evidence: float
    width_range: Range


class Stars(Section):
    """The star catalogue and the position of the stars in each frame."""

    archive: str
    max_rows: int
    retry_s: list[float]
    faintest: float
    bright: float
    dec_edges: list[int]
    box_deg: int
    same_star_deg: float
    longitude_deg: float
    drift_s: float
    first_drift_px: float
    solve_magnitude: float
    vote_px: int
    fit_steps: list[tuple[float, float, int]]
    min_matches: int
    border_px: int
    scale_magnitudes: Range
    min_snr: float


class Labels(Section):
    """Training labels."""

    star_snr: Range
    streak_snr: float
    star_share: Range
    box_fwhm: float


class Synthetic(Section):
    """Synthetic stars and streaks."""

    copies: int
    blobs: int
    streaks: int
    blob_snr: Range
    streak_snr: Range
    length_px: Range
    blur: Range
    slope: float
    border_px: int
    min_gap_px: float


class Network(Section):
    """Size of the networks."""

    widths: list[int]
    depths: list[int]
    window: int
    head_width: int
    softening: float
    clip: Range
    start_logit: float


class Recipe(Section):
    """How one kind of network is trained."""

    kind: Literal["cnn", "transformer"]
    labels: Literal["classical", "checked"]
    augment: bool
    synthetic: bool
    steps: int


class Training(Section):
    """Training of the networks."""

    tile_px: int
    batch: int
    rate: float
    decay: float
    warmup: float
    max_gradient: float
    streak_tiles: float
    extra_noise: float
    gain_change: float
    sky_change: float
    centre_sigma: Range
    mask_width: float
    ignore_cells: float
    length_scale_px: float
    weights: dict[str, float]
    val_tiles: int
    val_seed: int
    log_every: int
    threads: int
    parallel: int
    seeds: list[int]
    recipes: dict[str, Recipe]


class Tiling(Section):
    """Running a network on a full frame."""

    tile_px: int
    overlap_px: int
    batch: int
    min_score: float
    peak_cells: tuple[int, int]


class Combine(Section):
    """The combined detector."""

    network: str
    min_confidence: float
    accept: float


class Truth(Section):
    """The truth for scoring. The module ``truth`` explains the rule."""

    streak_snr: float
    star_share: float
    max_left: float
    doubtful_left: float
    neighbour_px: float
    min_neighbours: int
    star_reach_fwhm: float
    required_star_snr: float


class Motion(Section):
    """Linking the streaks of one satellite."""

    exposure_s: float
    max_gap_s: float
    length_error: float
    length_error_px: float
    drift: float
    drift_px: float
    max_turn_deg: float
    end_error_px: float
    seed: int


class Evaluation(Section):
    """Matching detections to the truth, and the scores."""

    match_fwhm: float
    match_slide: float
    match_turn_deg: float
    snr_steps: dict[str, list[float]]
    length_steps: list[float]
    length_snr_steps: list[float]
    faintest: int


class Config(Section):
    """All sections together."""

    paths: Paths
    runtime: Runtime
    split: Split
    sky: Sky
    classical: Classical
    stars: Stars
    labels: Labels
    synthetic: Synthetic
    network: Network
    training: Training
    tiling: Tiling
    combine: Combine
    truth: Truth
    motion: Motion
    evaluation: Evaluation


def load_config(folder: Path = Path("configs")) -> Config:
    """Read all files in ``configs/`` and join their sections."""
    sections = {}
    for path in sorted(folder.glob("*.yaml")):
        sections |= yaml.safe_load(path.read_text())
    return Config.model_validate(sections)
