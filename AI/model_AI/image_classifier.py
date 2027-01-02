from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

AI_ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ("cat", "dog")
SUPPORTED_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}
DEFAULT_MODEL_PATH = AI_ROOT / "artifacts" / "cat_dog.keras"


def _image_files_by_class(data_dir: Path) -> dict[str, list[Path]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {data_dir}")

    missing = [name for name in CLASS_NAMES if not (data_dir / name).is_dir()]
    if missing:
        raise ValueError(
            "Dataset cần hai thư mục con 'cat' và 'dog'; "
            f"thiếu: {missing} trong {data_dir}."
        )

    files = {
        name: sorted(
            path
            for path in (data_dir / name).rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for name in CLASS_NAMES
    }
    for name, class_files in files.items():
        if len(class_files) < 3:
            raise ValueError(
                f"Lớp '{name}' có {len(class_files)} ảnh; cần ít nhất 3 "
                "để chia train/validation/test."
            )
    return files


def _stratified_paths(
    files_by_class: dict[str, list[Path]],
    seed: int,
    validation_fraction: float,
    test_fraction: float,
) -> tuple[
    list[tuple[Path, int]],
    list[tuple[Path, int]],
    list[tuple[Path, int]],
]:
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("Tỷ lệ validation và test phải lớn hơn 0.")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("Tổng tỷ lệ validation và test phải nhỏ hơn 1.")

    splits: tuple[list[tuple[Path, int]], ...] = ([], [], [])
    for label, class_name in enumerate(CLASS_NAMES):
        class_files = files_by_class[class_name].copy()
        random.Random(seed + label).shuffle(class_files)
        count = len(class_files)
        test_count = max(1, round(count * test_fraction))
        validation_count = max(1, round(count * validation_fraction))
        if test_count + validation_count >= count:
            raise ValueError(
                f"Lớp '{class_name}' không đủ ảnh cho các tỷ lệ chia đã chọn."
            )

        train_end = count - test_count - validation_count
        val_end = count - test_count
        for split, class_paths in zip(
            splits,
            (
                class_files[:train_end],
                class_files[train_end:val_end],
                class_files[val_end:],
            ),
        ):
            split.extend((path, label) for path in class_paths)

    for split in splits:
        random.Random(seed).shuffle(split)
    return splits


def _decode_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image_data = tf.io.read_file(path)
    image = tf.io.decode_image(image_data, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label


def _make_dataset(
    samples: list[tuple[Path, int]],
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    paths = [str(path) for path, _ in samples]
    labels = [label for _, label in samples]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(_decode_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(
            len(samples),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_image_splits(
    data_dir: str | Path,
    *,
    batch_size: int = 32,
    seed: int = 42,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict[str, Any]]:
    if batch_size < 1:
        raise ValueError("batch_size phải từ 1 trở lên.")
    files_by_class = _image_files_by_class(Path(data_dir))
    train_samples, validation_samples, test_samples = _stratified_paths(
        files_by_class,
        seed,
        validation_fraction,
        test_fraction,
    )
    datasets = (
        _make_dataset(train_samples, batch_size, True, seed),
        _make_dataset(validation_samples, batch_size, False, seed),
        _make_dataset(test_samples, batch_size, False, seed),
    )
    split_counts = {
        "train": len(train_samples),
        "validation": len(validation_samples),
        "test": len(test_samples),
        "class_counts": {
            class_name: len(files_by_class[class_name])
            for class_name in CLASS_NAMES
        },
    }
    return (*datasets, split_counts)


def build_model(
    *,
    weights: str | None = "imagenet",
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tf.keras.Model:
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="image_augmentation",
    )
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*image_size, 3),
        include_top=False,
        weights=weights,
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(*image_size, 3), name="image")
    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="cat_dog_mobilenet_v2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _get_backbone(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name != "image_augmentation":
            return layer
    raise RuntimeError("Không tìm thấy backbone MobileNetV2 trong model.")


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(".json")


def train(
    data_dir: str | Path,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    epochs: int = 8,
    fine_tune_epochs: int = 4,
    fine_tune_layers: int = 30,
    weights: str | None = "imagenet",
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    if epochs < 1 or fine_tune_epochs < 0 or fine_tune_layers < 0:
        raise ValueError(
            "epochs phải >= 1; fine_tune_epochs và fine_tune_layers phải >= 0."
        )
    tf.keras.utils.set_random_seed(seed)
    train_ds, validation_ds, test_ds, split_counts = load_image_splits(
        data_dir,
        batch_size=batch_size,
        seed=seed,
    )
    model = build_model(weights=weights)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )
    ]
    model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    best_weights = model.get_weights()
    best_validation_loss = float(model.evaluate(validation_ds, verbose=0)[0])

    if fine_tune_epochs:
        backbone = _get_backbone(model)
        backbone.trainable = True
        cutoff = max(0, len(backbone.layers) - fine_tune_layers)
        for layer in backbone.layers[:cutoff]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds,
            validation_data=validation_ds,
            epochs=fine_tune_epochs,
            callbacks=callbacks,
            verbose=2,
        )
        tuned_validation_loss = float(model.evaluate(validation_ds, verbose=0)[0])
        if tuned_validation_loss >= best_validation_loss:
            model.set_weights(best_weights)

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    actual_labels = np.concatenate([labels.numpy() for _, labels in test_ds])
    probabilities = model.predict(test_ds, verbose=0)
    predicted_labels = np.argmax(probabilities, axis=1)
    confusion = tf.math.confusion_matrix(
        actual_labels,
        predicted_labels,
        num_classes=len(CLASS_NAMES),
    ).numpy()
    per_class_recall = {
        class_name: (
            float(confusion[index, index] / confusion[index].sum())
            if confusion[index].sum()
            else 0.0
        )
        for index, class_name in enumerate(CLASS_NAMES)
    }
    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "test_confusion_matrix": confusion.tolist(),
        "test_recall_by_class": per_class_recall,
    }

    target_path = Path(model_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(target_path)
    metadata = {
        "class_names": list(CLASS_NAMES),
        "image_size": list(IMAGE_SIZE),
        "split_counts": split_counts,
        "metrics": metrics,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "backbone": "MobileNetV2",
        "pretrained_weights": weights,
    }
    _metadata_path(target_path).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))
    print(f"Model: {target_path}")
    return metadata


def predict(
    image_path: str | Path,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    image_file = Path(image_path)
    target_path = Path(model_path)
    if not image_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {image_file}")
    if not target_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy model: {target_path}. Hãy train model trước."
        )

    metadata_file = _metadata_path(target_path)
    if not metadata_file.is_file():
        raise FileNotFoundError(
            f"Thiếu metadata lớp ảnh: {metadata_file}. Hãy train lại model."
        )
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    class_names = metadata.get("class_names")
    if class_names != list(CLASS_NAMES):
        raise ValueError(f"Metadata lớp không hợp lệ: {class_names}")

    model = tf.keras.models.load_model(target_path)
    image = tf.keras.utils.load_img(image_file, target_size=IMAGE_SIZE)
    batch = tf.keras.utils.img_to_array(image)[np.newaxis, ...]
    probabilities = model.predict(batch, verbose=0)[0]
    label_index = int(np.argmax(probabilities))
    result = {
        "label": class_names[label_index],
        "confidence": float(probabilities[label_index]),
        "probabilities": {
            class_names[index]: float(probability)
            for index, probability in enumerate(probabilities)
        },
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và dự đoán ảnh mèo/chó với MobileNetV2."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Huấn luyện từ thư mục ảnh")
    train_parser.add_argument("--data-dir", required=True)
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    train_parser.add_argument("--epochs", type=int, default=8)
    train_parser.add_argument("--fine-tune-epochs", type=int, default=4)
    train_parser.add_argument("--fine-tune-layers", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--weights",
        choices=("imagenet", "none"),
        default="imagenet",
        help="ImageNet transfer learning (default) or random initialization.",
    )

    predict_parser = commands.add_parser("predict", help="Nhận diện một ảnh")
    predict_parser.add_argument("--image", required=True)
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)

    args = parser.parse_args()
    try:
        if args.command == "train":
            train(
                args.data_dir,
                model_path=args.model,
                epochs=args.epochs,
                fine_tune_epochs=args.fine_tune_epochs,
                fine_tune_layers=args.fine_tune_layers,
                batch_size=args.batch_size,
                seed=args.seed,
                weights=None if args.weights == "none" else args.weights,
            )
        else:
            predict(args.image, model_path=args.model)
    except (FileNotFoundError, ValueError, OSError) as error:
        parser.exit(1, f"Lỗi: {error}\n")


if __name__ == "__main__":
    main()
