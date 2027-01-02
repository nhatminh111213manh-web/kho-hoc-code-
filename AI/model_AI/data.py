from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingModuleSource]
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

BASE_FEATURE_COLS: list[str] = [
    "age",
    "tenure_months",
    "avg_spend",
    "visits_per_month",
    "cart_abandon_rate",
    "promo_click_rate",
    "support_tickets",
    "device_type",
    "region",
]

ENGINEERED_FEATURE_COLS: list[str] = [
    "estimated_monthly_spend",
    "spend_per_visit",
    "engagement_index",
    "friction_index",
    "age_group",
    "log_avg_spend",
]

ALL_FEATURE_COLS: list[str] = BASE_FEATURE_COLS + ENGINEERED_FEATURE_COLS
NUMERIC_BASE_COLS: list[str] = [
    "age",
    "tenure_months",
    "avg_spend",
    "visits_per_month",
    "cart_abandon_rate",
    "promo_click_rate",
    "support_tickets",
]
CATEGORICAL_BASE_COLS: list[str] = ["device_type", "region"]
TARGET_COL: str = "purchased"

DEVICE_TYPES: list[str] = ["mobile", "desktop", "tablet"]
REGIONS: list[str] = ["north", "central", "south"]


@dataclass(frozen=True)
class DataConfig:
    n_samples: int = 2500
    test_size: float = 0.2
    val_size: float = 0.15
    random_state: int = 42
    csv_path: str | None = None
    save_synthetic_csv: str | None = None
    drop_duplicates: bool = True
    clip_outliers: bool = True


@dataclass
class DatasetBundle:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    raw_df: pd.DataFrame


def configure_data_logging(level: int = logging.INFO) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def generate_synthetic_customers(
    n_samples: int = 2500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sinh tập dữ liệu khách hàng thương mại điện tử có tương quan phi tuyến."""
    if n_samples < 50:
        raise ValueError("n_samples phải >= 50 để chia tập train/val/test ổn định.")

    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 70, size=n_samples).astype(float)
    tenure_months = rng.integers(1, 84, size=n_samples).astype(float)
    visits_per_month = (rng.poisson(lam=4.5, size=n_samples) + 1).astype(float)

    device_type = rng.choice(
        DEVICE_TYPES,
        size=n_samples,
        p=[0.58, 0.30, 0.12],
    )
    region = rng.choice(
        REGIONS,
        size=n_samples,
        p=[0.36, 0.22, 0.42],
    )

    device_spend_boost = np.where(
        device_type == "desktop", 140.0, np.where(device_type == "mobile", 40.0, 75.0)
    )
    region_spend_boost = np.where(
        region == "south", 80.0, np.where(region == "north", 60.0, 15.0)
    )

    base_spend = (
        420.0
        + 4.2 * (age - 25.0)
        + 28.0 * np.log1p(visits_per_month)
        + device_spend_boost
        + region_spend_boost
        + rng.normal(0.0, 190.0, size=n_samples)
    )
    avg_spend = np.clip(base_spend, 45.0, 4500.0)

    cart_abandon_rate = np.clip(
        rng.beta(a=2.1, b=4.8, size=n_samples) - 0.004 * np.minimum(tenure_months, 48),
        0.01,
        0.95,
    )
    promo_click_rate = np.clip(
        rng.beta(a=2.4, b=5.2, size=n_samples) + 0.02 * (visits_per_month / 8.0),
        0.0,
        1.0,
    )
    support_tickets = rng.poisson(lam=1.1, size=n_samples).astype(float)

    # Tạo quan hệ phi tuyến giữa đặc trưng và xác suất mua hàng
    nonlinear_interaction = (
        0.0018 * (avg_spend - 500.0) * np.tanh((visits_per_month - 3.0) / 3.0)
    )
    device_bonus = np.where(
        device_type == "desktop", 0.22, np.where(device_type == "mobile", 0.10, 0.04)
    )
    region_bonus = np.where(
        region == "south", 0.14, np.where(region == "north", 0.08, 0.0)
    )

    logits = (
        -1.35
        + 0.018 * (age - 32.0)
        + 0.012 * np.log1p(tenure_months) * 10.0
        + 0.0024 * (avg_spend - 550.0)
        + 0.22 * (visits_per_month - 4.0)
        - 2.15 * cart_abandon_rate
        + 1.65 * promo_click_rate
        - 0.24 * support_tickets
        + nonlinear_interaction
        + device_bonus
        + region_bonus
        + rng.normal(0.0, 0.55, size=n_samples)
    )

    probs = _sigmoid(logits)
    purchased = (rng.random(size=n_samples) < probs).astype(int)

    # Thêm một lượng nhỏ giá trị thiếu để kiểm tra bộ xử lý làm sạch dữ liệu
    df = pd.DataFrame({
        "age": np.round(age, 0),
        "tenure_months": np.round(tenure_months, 0),
        "avg_spend": np.round(avg_spend, 2),
        "visits_per_month": np.round(visits_per_month, 1),
        "cart_abandon_rate": np.round(cart_abandon_rate, 4),
        "promo_click_rate": np.round(promo_click_rate, 4),
        "support_tickets": np.round(support_tickets, 0),
        "device_type": device_type,
        "region": region,
        TARGET_COL: purchased,
    })

    missing_indices = rng.choice(n_samples, size=max(5, n_samples // 100), replace=False)
    df.loc[missing_indices[: len(missing_indices) // 2], "avg_spend"] = np.nan
    df.loc[missing_indices[len(missing_indices) // 2 :], "cart_abandon_rate"] = np.nan

    return df


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Kiểm tra sự tồn tại của các cột bắt buộc và kiểu dữ liệu cơ bản."""
    if df.empty:
        raise ValueError("DataFrame rỗng, không thể xử lý.")

    missing_cols = [col for col in BASE_FEATURE_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu các cột đặc trưng bắt buộc: {missing_cols}")

    if require_target and TARGET_COL not in df.columns:
        raise ValueError(f"Thiếu cột mục tiêu '{TARGET_COL}' trong dữ liệu.")

    if require_target:
        unique_targets = set(df[TARGET_COL].dropna().unique())
        if not unique_targets.issubset({0, 1}):
            raise ValueError(
                f"Cột '{TARGET_COL}' chỉ được phép chứa giá trị 0 hoặc 1, nhận được: {unique_targets}"
            )


def clean_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    clip_outliers: bool = True,
    require_target: bool = True,
) -> pd.DataFrame:
    """Làm sạch dữ liệu: chuẩn hóa kiểu, xử lý giá trị thiếu và giới hạn ngoại lai."""
    validate_dataframe(df, require_target=require_target)
    cleaned = df.copy()

    if drop_duplicates:
        before_count = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        removed = before_count - len(cleaned)
        if removed > 0:
            logger.info("Đã loại bỏ %d dòng trùng lặp.", removed)

    for col in NUMERIC_BASE_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in CATEGORICAL_BASE_COLS:
        cleaned[col] = cleaned[col].astype(str).str.strip().str.lower()
        cleaned.loc[cleaned[col].isin(["", "nan", "none", "null"]), col] = "unknown"

    # Điền giá trị thiếu bằng trung vị theo nhóm device_type (nếu có) hoặc trung vị toàn cục
    for col in NUMERIC_BASE_COLS:
        if cleaned[col].isna().any():
            group_medians = cleaned.groupby("device_type")[col].transform("median")
            global_median = cleaned[col].median()
            if pd.isna(global_median):
                global_median = 0.0
            cleaned[col] = cleaned[col].fillna(group_medians).fillna(global_median)

    # Ràng buộc miền giá trị hợp lý
    cleaned["age"] = cleaned["age"].clip(13.0, 105.0)
    cleaned["tenure_months"] = cleaned["tenure_months"].clip(0.0, 240.0)
    cleaned["avg_spend"] = cleaned["avg_spend"].clip(0.0, None)
    cleaned["visits_per_month"] = cleaned["visits_per_month"].clip(0.0, None)
    cleaned["cart_abandon_rate"] = cleaned["cart_abandon_rate"].clip(0.0, 1.0)
    cleaned["promo_click_rate"] = cleaned["promo_click_rate"].clip(0.0, 1.0)
    cleaned["support_tickets"] = cleaned["support_tickets"].clip(0.0, None)

    if clip_outliers:
        for col in ["avg_spend", "visits_per_month", "support_tickets"]:
            q01 = cleaned[col].quantile(0.01)
            q99 = cleaned[col].quantile(0.99)
            cleaned[col] = cleaned[col].clip(lower=q01, upper=q99)

    if require_target:
        cleaned = cleaned.dropna(subset=[TARGET_COL]).copy()
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    return cleaned.reset_index(drop=True)


def _bucket_age(age: float) -> str:
    if age < 25:
        return "under_25"
    if age < 35:
        return "25_34"
    if age < 50:
        return "35_49"
    return "50_plus"


def add_features(df: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """Tạo các đặc trưng dẫn xuất có ý nghĩa nghiệp vụ."""
    cleaned = clean_dataframe(
        df,
        drop_duplicates=False,
        clip_outliers=False,
        require_target=require_target,
    )
    feat = cleaned.copy()

    feat["estimated_monthly_spend"] = np.round(
        feat["avg_spend"] * feat["visits_per_month"] * (1.0 - 0.5 * feat["cart_abandon_rate"]),
        4,
    )
    feat["spend_per_visit"] = np.round(
        feat["avg_spend"] / (feat["visits_per_month"] + 1.0),
        4,
    )
    feat["engagement_index"] = np.round(
        0.55 * feat["promo_click_rate"]
        + 0.30 * np.tanh(feat["visits_per_month"] / 6.0)
        + 0.15 * np.tanh(feat["tenure_months"] / 24.0),
        4,
    )
    feat["friction_index"] = np.round(
        0.65 * feat["cart_abandon_rate"] + 0.35 * np.tanh(feat["support_tickets"] / 4.0),
        4,
    )
    feat["age_group"] = feat["age"].apply(_bucket_age)
    feat["log_avg_spend"] = np.round(np.log1p(np.maximum(feat["avg_spend"], 0.0)), 4)

    return feat


def load_raw_dataframe(config: DataConfig) -> pd.DataFrame:
    """Tải dữ liệu từ CSV nếu có hoặc sinh dữ liệu giả lập."""
    if config.csv_path:
        path = Path(config.csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file CSV tại: {path}")
        logger.info("Đang đọc dữ liệu từ CSV: %s", path)
        df = pd.read_csv(path)
    else:
        logger.info(
            "Không chỉ định CSV hoặc file không tồn tại -> Sinh %d mẫu giả lập (seed=%d).",
            config.n_samples,
            config.random_state,
        )
        df = generate_synthetic_customers(
            n_samples=config.n_samples,
            random_state=config.random_state,
        )

    if config.save_synthetic_csv:
        out_path = Path(config.save_synthetic_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info("Đã lưu dữ liệu thô ra: %s", out_path)

    return df


def summarize_dataset(df: pd.DataFrame) -> dict[str, object]:
    """Tổng hợp thống kê nhanh để kiểm tra chất lượng dữ liệu."""
    summary: dict[str, object] = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
    }
    if TARGET_COL in df.columns:
        pos_rate = float(df[TARGET_COL].mean())
        summary["positive_rate"] = round(pos_rate, 4)
        summary["class_counts"] = df[TARGET_COL].value_counts().to_dict()
    return summary


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Tách ma trận đặc trưng X và vector nhãn y."""
    X = df[ALL_FEATURE_COLS].copy()
    y = df[TARGET_COL].copy().astype(int)
    return X, y


def build_datasets(config: DataConfig | None = None) -> DatasetBundle:
    """Quy trình hoàn chỉnh: tải -> làm sạch -> feature engineering -> chia train/val/test."""
    cfg = config or DataConfig()
    if not (0.05 <= cfg.test_size <= 0.5):
        raise ValueError("test_size nên nằm trong khoảng [0.05, 0.5].")
    if not (0.05 <= cfg.val_size <= 0.5):
        raise ValueError("val_size nên nằm trong khoảng [0.05, 0.5].")
    if cfg.test_size + cfg.val_size >= 0.8:
        raise ValueError("Tổng test_size + val_size quá lớn, cần giữ lại ít nhất 20% cho train.")

    raw_df = load_raw_dataframe(cfg)
    cleaned_df = clean_dataframe(
        raw_df,
        drop_duplicates=cfg.drop_duplicates,
        clip_outliers=cfg.clip_outliers,
        require_target=True,
    )
    featured_df = add_features(cleaned_df, require_target=True)

    logger.info("Thống kê tập dữ liệu sau xử lý: %s", summarize_dataset(featured_df))

    X_full, y_full = split_features_target(featured_df)

    # Tách tập test trước để tránh rò rỉ dữ liệu
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_full,
        y_full,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y_full,
    )

    # Tách tập validation từ phần còn lại
    relative_val_size = cfg.val_size / (1.0 - cfg.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=cfg.random_state,
        stratify=y_temp,
    )

    logger.info(
        "Kích thước các tập -> Train: %d | Val: %d | Test: %d",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    return DatasetBundle(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        raw_df=raw_df,
    )


def prepare_inference_frame(records: list[dict[str, object]] | pd.DataFrame) -> pd.DataFrame:
    """Chuẩn bị dữ liệu đầu vào mới cho bước suy luận/dự đoán."""
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        if not records:
            raise ValueError("Danh sách bản ghi dự đoán không được rỗng.")
        df = pd.DataFrame(records)

    for col in BASE_FEATURE_COLS:
        if col not in df.columns:
            if col in NUMERIC_BASE_COLS:
                df[col] = 0.0
            else:
                df[col] = "unknown"

    featured = add_features(df, require_target=False)
    return featured[ALL_FEATURE_COLS].copy()


def inspect_feature_distributions(df: pd.DataFrame) -> pd.DataFrame:
    """Trả về bảng thống kê mô tả cho các cột số."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return pd.DataFrame()
    desc = df[numeric_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    desc["missing"] = df[numeric_cols].isna().sum().values
    return desc.round(4)


def verify_split_balance(bundle: DatasetBundle) -> dict[str, float]:
    """Kiểm tra tỷ lệ nhãn dương giữa train, val và test."""
    return {
        "train_pos_rate": round(float(bundle.y_train.mean()), 4),
        "val_pos_rate": round(float(bundle.y_val.mean()), 4),
        "test_pos_rate": round(float(bundle.y_test.mean()), 4),
    }


def sample_raw_records(n: int = 5, random_state: int = 123) -> list[dict[str, object]]:
    """Tạo nhanh danh sách bản ghi mẫu dạng dict phục vụ kiểm thử dự đoán."""
    df = generate_synthetic_customers(n_samples=max(n, 50), random_state=random_state)
    subset = df[BASE_FEATURE_COLS].head(n)
    return subset.to_dict(orient="records")


if __name__ == "__main__":
    configure_data_logging()
    ds = build_datasets(DataConfig(n_samples=600))
    print("Cân bằng nhãn:", verify_split_balance(ds))
    print("5 dòng đầu tập train:")
    print(ds.X_train.head())
