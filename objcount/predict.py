"""Predict object counts for new images with a trained model."""
from __future__ import annotations

import os
from typing import List

import numpy as np
from PIL import Image

from .data.preprocessing import image_to_vector
from .nn.network import NeuralNetwork

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class CountPredictor:
    """Bundles the network with the preprocessing it was trained with."""

    def __init__(self, model_path: str):
        self.model, extra = NeuralNetwork.load(model_path)
        self.mean = extra["mean"]
        self.std = extra["std"]
        self.input_size = tuple(int(v) for v in extra["input_size"])
        self.features = str(extra["features"])
        self.min_objects = int(extra["min_objects"])

    def preprocess(self, images: List[Image.Image]) -> np.ndarray:
        X = np.stack([image_to_vector(img, self.input_size, self.features) for img in images])
        return ((X - self.mean) / self.std).astype(np.float32)

    def predict_images(self, images: List[Image.Image]):
        probs = self.model.predict_proba(self.preprocess(images))
        counts = probs.argmax(axis=1) + self.min_objects
        return counts, probs

    def predict_paths(self, paths: List[str]):
        images = []
        for p in paths:
            with Image.open(p) as img:
                images.append(img.convert("RGB"))
        return self.predict_images(images)


def expand_paths(inputs: List[str]) -> List[str]:
    paths = []
    for item in inputs:
        if os.path.isdir(item):
            paths.extend(sorted(os.path.join(item, f) for f in os.listdir(item)
                                if f.lower().endswith(IMAGE_EXTS)))
        else:
            paths.append(item)
    return paths
