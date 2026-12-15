"""Tests for the scene generator and preprocessing."""
import numpy as np

from objcount.data.generator import generate_image, sample_scene
from objcount.data.augmentation import RandomHorizontalFlip
from objcount.data.preprocessing import (Standardizer, foreground_map, image_to_vector,
                                        stratified_split)


def test_generator_places_requested_number_of_objects():
    for count in range(1, 6):
        img, objects = generate_image(count, seed=count)
        assert len(objects) == count
        assert img.size == (160, 120)


def test_generator_is_deterministic():
    a, _ = generate_image(3, seed=7)
    b, _ = generate_image(3, seed=7)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_objects_do_not_overlap_heavily():
    rng = np.random.default_rng(0)
    objects = sample_scene(rng, 5, 160, 120)
    for i, a in enumerate(objects):
        for b in objects[i + 1:]:
            d = np.hypot(a["center"][0] - b["center"][0], a["center"][1] - b["center"][1])
            assert d >= a["bound"] + b["bound"] - 1e-9


def test_image_to_vector_shape_and_range():
    img, _ = generate_image(2, seed=1)
    for features, channels in (("foreground", 1), ("rgb", 3)):
        v = image_to_vector(img, (48, 36), features)
        assert v.shape == (48 * 36 * channels,)
        assert 0.0 <= v.min() and v.max() <= 1.0


def test_foreground_map_highlights_objects_not_background():
    img, objects = generate_image(1, seed=3)
    fg = foreground_map(img)
    x, y = (int(round(c)) for c in objects[0]["center"])
    assert fg[y, x] > 0.1                      # object centre stands out
    assert np.median(fg) < 0.03                # background is suppressed


def test_horizontal_flip_reverses_columns():
    X = np.arange(2 * 3 * 4 * 1, dtype=np.float32).reshape(2, -1)
    flipped = RandomHorizontalFlip((3, 4, 1), p=1.0)(X, np.random.default_rng(0))
    np.testing.assert_array_equal(flipped.reshape(2, 3, 4)[:, :, ::-1], X.reshape(2, 3, 4))


def test_stratified_split_is_balanced_and_disjoint():
    y = np.repeat(np.arange(5), 20)
    splits = stratified_split(y, {"train": 12, "val": 4, "test": 4}, np.random.default_rng(0))
    for name, n in (("train", 12), ("val", 4), ("test", 4)):
        assert np.bincount(y[splits[name]]).tolist() == [n] * 5
    all_idx = np.concatenate(list(splits.values()))
    assert len(np.unique(all_idx)) == len(all_idx)


def test_standardizer():
    X = np.random.default_rng(0).uniform(size=(100, 4)).astype(np.float32)
    Z = Standardizer("feature").fit(X).transform(X)
    np.testing.assert_allclose(Z.mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(Z.std(0), 1, atol=1e-3)
    G = Standardizer("global").fit(X).transform(X)
    assert abs(G.mean()) < 1e-5 and abs(G.std() - 1) < 1e-3
