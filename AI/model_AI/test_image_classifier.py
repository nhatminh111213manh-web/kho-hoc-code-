from __future__ import annotations

import numpy as np
import tensorflow as tf

from AI.model_AI.image_classifier import (
    CLASS_NAMES,
    _image_files_by_class,
    _stratified_paths,
    build_model,
    load_image_splits,
)


def _write_image(path, value: int) -> None:
    image = tf.fill((24, 24, 3), tf.cast(value, tf.uint8))
    path.write_bytes(tf.io.encode_png(image).numpy())


def test_image_dataset_is_stratified_and_has_three_disjoint_splits(tmp_path):
    for class_name, value in zip(CLASS_NAMES, (40, 200)):
        class_dir = tmp_path / class_name
        class_dir.mkdir()
        for index in range(10):
            _write_image(class_dir / f"{index}.png", value)

    path_splits = _stratified_paths(
        _image_files_by_class(tmp_path),
        seed=7,
        validation_fraction=0.15,
        test_fraction=0.15,
    )
    split_paths = [{path for path, _ in split} for split in path_splits]
    assert split_paths[0].isdisjoint(split_paths[1])
    assert split_paths[0].isdisjoint(split_paths[2])
    assert split_paths[1].isdisjoint(split_paths[2])

    train, validation, test, counts = load_image_splits(
        tmp_path,
        batch_size=4,
        seed=7,
    )

    assert counts == {
        "train": 12,
        "validation": 4,
        "test": 4,
        "class_counts": {"cat": 10, "dog": 10},
    }
    for dataset, expected_count in ((train, 12), (validation, 4), (test, 4)):
        assert sum(len(labels) for _, labels in dataset) == expected_count


def test_mobilenet_model_returns_two_class_probabilities():
    model = build_model(weights=None, image_size=(64, 64))
    probabilities = model(
        np.zeros((1, 64, 64, 3), dtype=np.float32),
        training=False,
    ).numpy()

    assert probabilities.shape == (1, 2)
    assert np.isclose(probabilities.sum(axis=1), 1.0).all()
