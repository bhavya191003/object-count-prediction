"""Image preprocessing and train/validation/test splitting.

Pipeline (raw PNG -> model input), ``features="foreground"`` (default):
    1. load the RGB image at full resolution and scale pixels to [0, 1]
    2. background subtraction: the ground plane is a vertical gradient, so the
       per-row median colour is a good background estimate; the foreground
       map is the largest absolute per-channel difference from it
    3. downsample the 1-channel map to (input_width, input_height) by area
       averaging and flatten it (H * W features)
    4. standardise with the mean / std of the *training* split. "global" mode
       (default) uses one mean / std for all pixels; "feature" mode uses a
       separate mean / std per pixel, which over-amplifies rarely-active
       border pixels and scored about 4 points lower in our runs

``features="rgb"`` skips step 2 and feeds the resized RGB pixels (H * W * 3)
instead; it is kept as a baseline for comparison.
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


def load_labels(raw_dir: str) -> Tuple[List[str], np.ndarray]:
    """Read labels.csv -> (list of image paths, array of object counts)."""
    paths, counts = [], []
    with open(os.path.join(raw_dir, "labels.csv"), newline="") as f:
        for row in csv.DictReader(f):
            paths.append(os.path.join(raw_dir, "images", row["filename"]))
            counts.append(int(row["count"]))
    return paths, np.asarray(counts, dtype=np.int64)


FEATURE_CHANNELS = {"foreground": 1, "rgb": 3}


def foreground_map(img: Image.Image) -> np.ndarray:
    """Background-subtracted map in [0, 1] with the image's own resolution."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    background = np.median(rgb, axis=1, keepdims=True)  # one colour per row
    return np.clip(np.abs(rgb - background).max(axis=2), 0.0, 1.0)


def image_to_vector(img: Image.Image, size: Tuple[int, int],
                    features: str = "foreground") -> np.ndarray:
    """Turn an image into a flat float32 feature vector with values in [0, 1]."""
    size = tuple(int(s) for s in size)
    if features == "foreground":
        fg = Image.fromarray((foreground_map(img) * 255).astype(np.uint8))
        if fg.size != size:
            fg = fg.resize(size, Image.BOX)
        return (np.asarray(fg, dtype=np.float32) / 255.0).reshape(-1)
    if features == "rgb":
        img = img.convert("RGB")
        if img.size != size:
            img = img.resize(size, Image.LANCZOS)
        return (np.asarray(img, dtype=np.float32) / 255.0).reshape(-1)
    raise ValueError(f"unknown feature type {features!r}; choose from {sorted(FEATURE_CHANNELS)}")


def load_images(paths: List[str], size: Tuple[int, int], features: str = "foreground",
                log=print) -> np.ndarray:
    X = np.empty((len(paths), size[0] * size[1] * FEATURE_CHANNELS[features]), dtype=np.float32)
    for i, path in enumerate(paths):
        with Image.open(path) as img:
            X[i] = image_to_vector(img, size, features)
        if (i + 1) % 2000 == 0 or i + 1 == len(paths):
            log(f"  loaded {i + 1}/{len(paths)} images")
    return X


def stratified_split(labels: np.ndarray, per_class: Dict[str, int],
                     rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Split indices so that every split has exactly ``per_class[split]`` samples per class."""
    splits: Dict[str, List[np.ndarray]] = {name: [] for name in per_class}
    for cls in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == cls))
        needed = sum(per_class.values())
        if len(idx) < needed:
            raise ValueError(f"class {cls} has {len(idx)} samples, split needs {needed}")
        start = 0
        for name, n in per_class.items():
            splits[name].append(idx[start:start + n])
            start += n
    return {name: rng.permutation(np.concatenate(parts)) for name, parts in splits.items()}


class Standardizer:
    """Z-score normalisation fitted on the training set only.

    mode="global":  one mean / std over all pixels (keeps relative intensities)
    mode="feature": one mean / std per pixel
    """

    def __init__(self, mode: str = "global"):
        if mode not in ("global", "feature"):
            raise ValueError(f"unknown normalization {mode!r}")
        self.mode = mode
        self.mean = self.std = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        axis = None if self.mode == "global" else 0
        self.mean = np.asarray(X.mean(axis=axis), dtype=np.float32)
        self.std = np.asarray(np.maximum(X.std(axis=axis), 1e-3), dtype=np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)


def preprocess_dataset(raw_dir: str, out_path: str, input_size: Tuple[int, int],
                       per_class: Dict[str, int], min_objects: int, seed: int,
                       features: str = "foreground", normalization: str = "global",
                       log=print) -> str:
    """Load raw images, split, standardise and save everything to one .npz file."""
    paths, counts = load_labels(raw_dir)
    y = counts - min_objects  # class index 0..K-1
    channels = FEATURE_CHANNELS[features]
    log(f"Preprocessing {len(paths)} images ({features} features) -> "
        f"{input_size[0]}x{input_size[1]}x{channels} = "
        f"{input_size[0] * input_size[1] * channels} features")
    X = load_images(paths, input_size, features, log=log)

    splits = stratified_split(y, per_class, np.random.default_rng(seed))
    scaler = Standardizer(normalization).fit(X[splits["train"]])
    # (height, width, channels) lets augmentation reshape flat vectors back into images.
    arrays = {"mean": scaler.mean, "std": scaler.std, "features": np.asarray(features),
              "input_size": np.asarray(input_size),
              "input_shape": np.asarray([input_size[1], input_size[0], channels]),
              "min_objects": np.asarray(min_objects)}
    for name, idx in splits.items():
        arrays[f"X_{name}"] = scaler.transform(X[idx])
        arrays[f"y_{name}"] = y[idx]
        arrays[f"files_{name}"] = np.asarray([os.path.basename(paths[i]) for i in idx])
        log(f"  {name:5s}: {len(idx)} samples, class counts {np.bincount(y[idx]).tolist()}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    log(f"Saved processed dataset to {out_path}")
    return out_path


def load_processed(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
