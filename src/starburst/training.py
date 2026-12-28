"""Training of the networks: tiles, targets, the loss and the training loop.

A frame is far too large to train on at once, and mostly empty. The networks see random square
tiles instead, half of which are chosen to contain a streak.
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

from starburst.config import Network, Recipe, Training
from starburst.network import Detector, split_maps
from starburst.shapes import distance_to


def _turn(tile: np.ndarray, labels: dict, turns: int, mirror: bool) -> tuple[np.ndarray, dict]:
    """Rotate a tile and its labels by quarter turns, and optionally mirror them.

    The sky has no preferred direction, so a turned tile is a valid new example. ``turns`` is the
    number of quarter turns.
    """
    (x, y), last = labels["points"].T, len(tile) - 1
    angle = labels["angle"] - turns * np.pi / 2
    for _ in range(turns):
        x, y = y, last - x
    tile = np.rot90(tile, turns)
    if mirror:
        tile, x, angle = tile[:, ::-1], last - x, np.pi - angle
    return tile.copy(), labels | {"points": np.stack([x, y], 1), "angle": angle % np.pi}


def draw_targets(labels: dict, tile_px: int, cfg: Training) -> dict[str, Tensor]:
    """Draw the maps that the network should produce for one tile.

    The middle of an object becomes a small Gaussian bump in the centre map, so that a guess one
    pixel off is only slightly wrong. The other maps are filled only at the middle of an object,
    since they mean nothing elsewhere. ``network.Detector`` describes the maps.

    ``look`` and ``look_mask`` are 0 where the loss must not look: on objects whose label is not
    sure. If a sure object lies there too, its middle still counts.

    ``labels`` holds the columns of a label table as arrays, with ``points`` for x and y inside the
    tile and ``streak`` for the class.
    """
    cells = tile_px // 2
    row, column = np.mgrid[:cells, :cells]
    grid = np.stack([column.ravel(), row.ravel()], 1).astype(float)
    centre, look = np.zeros((2, cells, cells), np.float32), np.ones((2, cells, cells), np.float32)
    offset, direction = np.zeros((2, 2, cells, cells), np.float32)
    length_map, mask = np.zeros((2, 1, cells, cells), np.float32)
    look_mask = np.ones_like(mask)
    objects = zip(
        labels["streak"],
        labels["sure"],
        (labels["points"] - 0.5) / 2,
        labels["length"] / 2,
        labels["angle"],
        labels["width"] / 2,
        strict=True,
    )
    for streak, sure, point, length, angle, width in objects:
        if streak:
            distance = distance_to(grid, *point, angle, length).reshape(cells, cells)
            if sure:
                mask[0][distance < cfg.mask_width * width] = 1
            else:
                look[:, distance < width] = look_mask[0][distance < width] = 0
        elif not sure:
            near = np.hypot(column - point[0], row - point[1]) < cfg.ignore_cells
            look[0][near] = 0
        x, y = np.rint(point).astype(int)
        if not sure or not (0 <= x < cells and 0 <= y < cells):
            continue
        spread = cfg.centre_sigma[int(streak)]
        square = (column - x) ** 2 + (row - y) ** 2
        bump = np.where(square < 17 * spread**2, np.exp(-square / (2 * spread**2)), 0)
        centre[int(streak)] = np.maximum(centre[int(streak)], bump)
        look[int(streak), y, x] = 1
        offset[:, y, x] = point - (x, y)
        if streak:
            direction[:, y, x] = np.cos(2 * angle), np.sin(2 * angle)
            length_map[0, y, x] = np.log1p(2 * length / cfg.length_scale_px)
    maps = {
        "centre": centre,
        "look": look,
        "offset": offset,
        "direction": direction,
        "length": length_map,
        "mask": mask,
        "look_mask": look_mask,
    }
    return {name: torch.from_numpy(value) for name, value in maps.items()}


class Tiles(Dataset):
    """Random tiles from a list of (SNR image, label table) pairs.

    Tile number i depends only on the seed and on i. Two runs with the same seed therefore see the
    same tiles, no matter how many processes prepare them.
    """

    def __init__(self, frames: list, count: int, cfg: Training, seed: int, augment: bool) -> None:
        """Open the images and convert the label tables to arrays.

        The images stay on disk, and only the needed parts are read. ``count`` is the number of
        tiles. ``augment`` says whether tiles are turned, mirrored and slightly changed.
        """
        self.images = [np.load(path, mmap_mode="r") for path, _ in frames]
        self.labels = [
            {
                "streak": (table["label"] == "streak").to_numpy(),
                "points": table.select("x", "y").to_numpy(),
                **{name: table[name].to_numpy() for name in ("sure", "length", "angle", "width")},
            }
            for _, table in frames
        ]
        self.count, self.cfg, self.seed, self.augment = count, cfg, seed, augment

    def __len__(self) -> int:
        """Number of tiles."""
        return self.count

    def __getitem__(self, item: int) -> tuple[Tensor, dict[str, Tensor]]:
        """Prepare one tile and its targets.

        With the chance ``cfg.streak_tiles`` the tile is placed around a random streak, which ends
        up anywhere in the tile except close to its edge. Otherwise the place is random. Objects
        that reach into the tile from outside are kept.

        With ``augment``, the tile is turned and mirrored at random. Some noise is added, and
        brightness and sky level are changed a little, as they would be on another night.
        """
        cfg, rng = self.cfg, np.random.default_rng((self.seed, item))
        size, frame = cfg.tile_px, int(rng.integers(len(self.images)))
        image, labels = self.images[frame], self.labels[frame]
        limit = np.array(image.shape[::-1]) - size
        streaks = labels["points"][labels["streak"] & labels["sure"]]
        if len(streaks) and rng.random() < cfg.streak_tiles:
            corner = streaks[rng.integers(len(streaks))] - rng.uniform(0.2, 0.8, 2) * size
        else:
            corner = rng.uniform(0, limit)
        left, top = corner = np.clip(corner, 0, limit).astype(int)
        tile = image[top : top + size, left : left + size].astype(np.float32)
        labels = labels | {"points": labels["points"] - corner}
        reach = (labels["length"] / 2 + labels["width"])[:, None]
        inside = ((labels["points"] > -reach) & (labels["points"] < size + reach)).all(1)
        labels = {name: values[inside] for name, values in labels.items()}
        if self.augment:
            tile, labels = _turn(tile, labels, int(rng.integers(4)), bool(rng.integers(2)))
            extra = rng.uniform(0, cfg.extra_noise)
            tile = tile + extra * rng.standard_normal(tile.shape, np.float32)
            gain = 1 + rng.uniform(-cfg.gain_change, cfg.gain_change)
            shift = rng.uniform(-cfg.sky_change, cfg.sky_change)
            tile = (tile * gain / np.sqrt(1 + extra**2) + shift).astype(np.float32)
        return torch.from_numpy(tile[None]), draw_targets(labels, size, cfg)


def loss_of(output: Tensor, target: dict[str, Tensor], cfg: Training) -> Tensor:
    """Measure how wrong the output of the network is.

    The error of the centre maps is a focal loss: pixels that are already right count very little,
    so the millions of easy empty pixels do not drown the few objects. It is divided by the number
    of objects of each class. Otherwise a few streaks would not count against hundreds of stars.

    The errors of offset, direction and length are taken only at the middle of true objects. The
    error of the mask covers all pixels where the label is sure. ``cfg.weights`` sets the weight of
    each.
    """
    maps = split_maps(output)
    logit, wanted = maps["centre"], target["centre"]
    score, peak = logit.sigmoid(), wanted == 1
    miss = (1 - score) ** 2 * functional.logsigmoid(logit)
    false = (1 - wanted) ** 4 * score**2 * functional.logsigmoid(-logit)
    centre = -(torch.where(peak, miss, false) * target["look"]).sum((0, 2, 3))
    total = (centre / peak.sum((0, 2, 3)).clamp(min=1)).sum()
    either, streak = peak.any(1, keepdim=True), peak[:, 1:]
    for name, where, beta in (
        ("offset", either, 0.1),
        ("direction", streak, 1),
        ("length", streak, 0.1),
    ):
        error = functional.smooth_l1_loss(maps[name], target[name], reduction="none", beta=beta)
        total = total + cfg.weights[name] * (error * where).sum() / where.sum().clamp(min=1)
    mask = functional.binary_cross_entropy_with_logits(
        maps["mask"], target["mask"], target["look_mask"], reduction="sum"
    )
    return total + cfg.weights["mask"] * mask / target["mask"].sum().clamp(min=1)


def train(
    path: Path,
    frames: list,
    val_frames: list,
    recipe: Recipe,
    seed: int,
    cfg: Training,
    net: Network,
) -> None:
    """Train one network and write its weights to ``path``.

    The learning rate rises during the first part of the training and then falls to almost zero.
    Every ``cfg.log_every`` steps the loss on training tiles and on fixed validation tiles is
    printed. It is not used to stop early or to choose between steps: the weights after the last
    step are kept. At the end, the number of weights, the size of the file and the time are printed.

    ``frames`` and ``val_frames`` are lists of (SNR image, label table). ``recipe`` says how to
    train, and ``seed`` sets the first weights and the tiles.
    """
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(seed)
    model = Detector(net, recipe.kind).to(memory_format=torch.channels_last)
    fast = torch.compile(model)
    optimiser = torch.optim.AdamW(model.parameters(), cfg.rate, weight_decay=cfg.decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, cfg.rate, recipe.steps, pct_start=cfg.warmup
    )
    tiles = Tiles(frames, recipe.steps * cfg.batch, cfg, seed, recipe.augment)
    val_tiles = list(
        DataLoader(Tiles(val_frames, cfg.val_tiles, cfg, cfg.val_seed, False), cfg.batch)
    )
    recent, start = [], time.perf_counter()
    for step, (snr, target) in enumerate(DataLoader(tiles, cfg.batch, num_workers=2), 1):
        loss = loss_of(fast(snr.to(memory_format=torch.channels_last)), target, cfg)
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_gradient)
        optimiser.step()
        schedule.step()
        recent.append(loss.item())
        if step % cfg.log_every == 0:
            model.eval()
            with torch.inference_mode():
                val_loss = np.mean([loss_of(model(x), y, cfg).item() for x, y in val_tiles])
            model.train()
            losses = f"loss {np.mean(recent):.2f}, validation {val_loss:.2f}"
            print(f"{path.stem} step {step}: {losses}", flush=True)
            recent.clear()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    weights, size = sum(p.numel() for p in model.parameters()), path.stat().st_size / 1e6
    minutes = (time.perf_counter() - start) / 60
    print(f"{path.stem}: {weights:,} weights, {size:.1f} MB, {minutes:.0f} minutes", flush=True)


def load_network(path: Path, net: Network, kind: str) -> Detector:
    """Read a trained network. ``kind`` is ``cnn`` or ``transformer``."""
    model = Detector(net, kind)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.to(memory_format=torch.channels_last).eval()
