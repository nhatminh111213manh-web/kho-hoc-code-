from __future__ import annotations

import argparse

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier

CLASS_NAMES = ["Ngoài hypersphere", "Trong hypersphere"]


def parse_dimensions(value: str) -> list[int]:
    try:
        dimensions = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Chiều không gian phải là danh sách số nguyên, ví dụ: 2,3,4,8."
        ) from exc

    if not dimensions or any(dimension < 2 or dimension > 32 for dimension in dimensions):
        raise argparse.ArgumentTypeError("Mỗi chiều phải nằm trong khoảng 2 đến 32.")
    if len(set(dimensions)) != len(dimensions):
        raise argparse.ArgumentTypeError("Không nhập lặp chiều không gian.")
    return dimensions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm tra MLP phân loại điểm trong/ngoài hypersphere ở nhiều chiều."
    )
    parser.add_argument(
        "--dimensions",
        type=parse_dimensions,
        default=parse_dimensions("2,3,4,8"),
        help="Các số chiều cần kiểm tra, ví dụ: 2,3,4,8.",
    )
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--test-samples", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--show-samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train_samples < 100:
        parser.error("--train-samples phải từ 100 trở lên.")
    if args.test_samples < 50:
        parser.error("--test-samples phải từ 50 trở lên.")
    if args.epochs < 1:
        parser.error("--epochs phải từ 1 trở lên.")
    if args.show_samples < 0:
        parser.error("--show-samples không được âm.")
    return args


def make_dataset(
    dimension: int,
    sample_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    points = rng.uniform(-1.0, 1.0, size=(sample_count, dimension)).astype(np.float32)
    mean_squared_radius = np.mean(np.square(points), axis=1)
    labels = (mean_squared_radius <= 1.0 / 3.0).astype(np.int64)
    return points, labels


def run_dimension(
    dimension: int,
    args: argparse.Namespace,
) -> float:
    rng = np.random.default_rng(args.seed + dimension)
    X_train, y_train = make_dataset(dimension, args.train_samples, rng)
    X_test, y_test = make_dataset(dimension, args.test_samples, rng)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        batch_size=128,
        max_iter=args.epochs,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=args.seed + dimension,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    accuracy = float(accuracy_score(y_test, predictions))

    print(f"\n{'=' * 68}")
    print(
        f"{dimension}D | train={len(X_train):,} | test={len(X_test):,} | "
        f"epochs đã chạy={model.n_iter_}"
    )
    print(f"Accuracy: {accuracy:.2%}")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=CLASS_NAMES,
            zero_division=0,
            digits=3,
        )
    )

    sample_count = min(args.show_samples, len(X_test))
    for index in range(sample_count):
        actual = int(y_test[index])
        predicted = int(predictions[index])
        confidence = float(probabilities[index, predicted])
        result = "ĐÚNG" if actual == predicted else "SAI"
        coordinates = np.array2string(
            X_test[index],
            precision=2,
            suppress_small=True,
            max_line_width=100,
        )
        print(
            f"Mẫu {index + 1}: {coordinates} | "
            f"thật={CLASS_NAMES[actual]} | dự đoán={CLASS_NAMES[predicted]} | "
            f"tin cậy={confidence:.1%} | {result}"
        )

    return accuracy


def main() -> None:
    args = parse_args()
    print("Bài toán: phân loại điểm theo bán kính chuẩn hóa.")
    print("Trong hypersphere nếu mean(x_i ** 2) <= 1/3; ngược lại là ngoài.")
    print(f"Các chiều kiểm tra: {', '.join(map(str, args.dimensions))}D")

    scores = {
        dimension: run_dimension(dimension, args)
        for dimension in args.dimensions
    }

    print(f"\n{'=' * 68}")
    print("TỔNG KẾT ACCURACY")
    for dimension, accuracy in scores.items():
        print(f"{dimension:>2}D: {accuracy:.2%}")
    print(f"Trung bình: {np.mean(list(scores.values())):.2%}")


if __name__ == "__main__":
    main()
