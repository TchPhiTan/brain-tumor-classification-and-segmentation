"""Shared BRISC loading and geometry for the preprocessing notebooks."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
MASK_THRESHOLD = 128
SIZE = 256
RAW = Path("data/raw/brisc2025")
SPLIT_FILE = Path("data/processed/brisc_preprocessing_split.csv")


def read_image(root, relative_path, mode="L"):
    with Image.open(root / RAW / relative_path) as image:
        return np.asarray(image.convert(mode))


def read_mask(root, relative_path):
    return read_image(root, relative_path) >= MASK_THRESHOLD


def read_split(root):
    return pd.read_csv(root / SPLIT_FILE, keep_default_na=False)


def sample_classification(root, split="validation", per_class=10):
    frame = read_split(root)
    selected = frame[frame.split.eq(split)]
    return pd.concat([
        group.sample(min(per_class, len(group)), random_state=SEED)
        for _, group in selected.groupby("tumor_label", sort=True)
    ], ignore_index=True)


def resize(array, width, height, resample):
    if array.dtype == bool:
        array = array.astype(np.uint8)
    return np.asarray(Image.fromarray(array).resize((width, height), resample))


def letterbox(array, size=SIZE, mask=False):
    height, width = array.shape
    scale = size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    interpolation = (
        Image.Resampling.NEAREST if mask else
        Image.Resampling.BOX if scale < 1 else Image.Resampling.BILINEAR
    )
    canvas = np.zeros((size, size), dtype=array.dtype)
    canvas[top:top + new_height, left:left + new_width] = resize(
        array, new_width, new_height, interpolation
    )
    return canvas, (left, top, new_width, new_height, width, height)


def restore_mask(mask, geometry):
    left, top, width, height, original_width, original_height = geometry
    crop = mask[top:top + height, left:left + width]
    return resize(crop, original_width, original_height, Image.Resampling.NEAREST).astype(bool)


def valid_image(root, relative_path):
    """Return the resized image area without letterbox padding."""
    canvas, geometry = letterbox(read_image(root, relative_path))
    left, top, width, height, _, _ = geometry
    return canvas[top:top + height, left:left + width]


def overlap(prediction, reference):
    intersection = np.count_nonzero(prediction & reference)
    total = np.count_nonzero(prediction) + np.count_nonzero(reference)
    union = total - intersection
    return (2 * intersection / total, intersection / union) if total else (np.nan, np.nan)


def show_gray(ax, image, title):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def show_overlay(ax, image, mask, title):
    show_gray(ax, image, title)
    ax.imshow(np.ma.masked_where(~mask, mask), cmap="autumn", alpha=0.45, vmin=0, vmax=1)


def sample_pairs(root, split="validation", per_class=20):
    frame = read_split(root)
    pairs = frame[(frame.split == split) & (frame.mask_path != "")]
    return pd.concat([
        group.sample(min(per_class, len(group)), random_state=SEED)
        for _, group in pairs.groupby("tumor_label", sort=True)
    ], ignore_index=True)
