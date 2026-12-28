"""Annotated images: a frame with its detections drawn on top."""

from pathlib import Path

import cv2
import numpy as np
import polars as pl

from starburst.classical import SEGMENT

BLOB, STREAK = (255, 190, 90), (0, 165, 255)


def save_overlay(path: Path, snr: np.ndarray, found: pl.DataFrame) -> None:
    """Write a frame as a full-size JPEG with a circle around every star and a box around every
    streak.

    The confidence is written beside each streak. Brightness is compressed with asinh, so that
    faint and bright objects are visible at the same time.
    """
    low, high = np.arcsinh([0.5 / 3, 30 / 3])
    grey = (255 * ((np.arcsinh(snr / 3) - low) / (high - low)).clip(0, 1)).astype(np.uint8)
    canvas = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    for x, y in found.filter(label="blob").select(pl.col("x", "y").round().cast(int)).iter_rows():
        cv2.circle(canvas, (x, y), 9, BLOB, 1, cv2.LINE_AA)
    streaks = found.filter(label="streak")
    for (x, y, angle, length), sure in zip(
        streaks.select(SEGMENT).iter_rows(), streaks["confidence"], strict=True
    ):
        box = cv2.boxPoints(((x, y), (length + 20, 20), np.degrees(angle)))
        cv2.polylines(canvas, [box.astype(np.int32)], True, STREAK, 3, cv2.LINE_AA)
        place = (int(min(box[:, 0].min(), snr.shape[1] - 220)), int(max(box[:, 1].min() - 10, 30)))
        cv2.putText(canvas, f"streak {sure:.2f}", place, 0, 1.1, STREAK, 3, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 70])
