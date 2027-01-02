from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

if __package__:
    from .data import (
        DataConfig,
        build_datasets,
        configure_data_logging,
        inspect_feature_distributions,
        sample_raw_records,
        verify_split_balance,
    )
    from .model import EvaluationMetrics, ModelConfig, PurchaseClassifierEngine
else:
    from data import (
        DataConfig,
        build_datasets,
        configure_data_logging,
        inspect_feature_distributions,
        sample_raw_records,
        verify_split_balance,
    )
    from model import EvaluationMetrics, ModelConfig, PurchaseClassifierEngine

logger = logging.getLogger(__name__)
AI_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện, đánh giá và chạy dự đoán mô hình AI phân loại khách hàng."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Đường dẫn file CSV dữ liệu đầu vào (nếu bỏ qua sẽ tự sinh dữ liệu giả lập).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2500,
        help="Số lượng mẫu giả lập khi không dùng file CSV (mặc định: 2500).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Tỷ lệ tập test (mặc định: 0.2).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Tỷ lệ tập validation (mặc định: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed ngẫu nhiên (mặc định: 42).",
    )
    parser.add_argument(
        "--no-tuning",
        action="store_true",
        help="Tắt tinh chỉnh siêu tham số để chạy nhanh hơn.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ghi đè ngưỡng phân loại xác suất (ví dụ 0.45). Mặc định tự tìm trên tập val.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(AI_ROOT / "artifacts" / "purchase_model.joblib"),
        help="Đường dẫn lưu/tải file mô hình.",
    )
    parser.add_argument(
        "--metrics-path",
        type=str,
        default=str(AI_ROOT / "artifacts" / "test_metrics.json"),
        help="Đường dẫn xuất file JSON báo cáo trên tập test.",
    )
    parser.add_argument(
        "--predict-csv",
        type=str,
        default=None,
        help="Đường dẫn file CSV chứa khách hàng mới cần dự đoán (không cần cột purchased).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(AI_ROOT / "artifacts" / "predictions.csv"),
        help="Đường dẫn lưu kết quả dự đoán khách hàng mới.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Bỏ qua huấn luyện, chỉ tải mô hình có sẵn từ --model-path để dự đoán.",
    )
    parser.add_argument(
        "--inspect-data",
        action="store_true",
        help="In bảng thống kê phân phối đặc trưng trước khi huấn luyện.",
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=12,
        help="Số lượng đặc trưng quan trọng nhất muốn hiển thị.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Bật log chi tiết mức DEBUG.",
    )
    return parser.parse_args()


def print_section(title: str) -> None:
    line = "=" * max(40, len(title) + 8)
    print(f"\n{line}\n  {title}\n{line}")


def print_metrics_block(metrics: EvaluationMetrics) -> None:
    print(
        f"[{metrics.split_name.upper()}] threshold={metrics.threshold:.4f} | "
        f"accuracy={metrics.accuracy:.4f} | precision={metrics.precision:.4f} | "
        f"recall={metrics.recall:.4f} | f1={metrics.f1:.4f} | "
        f"roc_auc={metrics.roc_auc:.4f} | log_loss={metrics.log_loss_val:.4f}"
    )
    print("Ma trận nhầm lẫn [[TN, FP], [FN, TP]]:", metrics.confusion_mat)
    print(metrics.report_text.strip())


def build_demo_records() -> list[dict[str, Any]]:
    """Tạo bộ khách hàng mẫu đa dạng để kiểm thử trực quan."""
    curated = [
        {
            "age": 21,
            "tenure_months": 2,
            "avg_spend": 140.0,
            "visits_per_month": 1.5,
            "cart_abandon_rate": 0.72,
            "promo_click_rate": 0.08,
            "support_tickets": 3,
            "device_type": "mobile",
            "region": "central",
        },
        {
            "age": 36,
            "tenure_months": 28,
            "avg_spend": 1250.0,
            "visits_per_month": 9.0,
            "cart_abandon_rate": 0.14,
            "promo_click_rate": 0.65,
            "support_tickets": 0,
            "device_type": "desktop",
            "region": "south",
        },
        {
            "age": 47,
            "tenure_months": 19,
            "avg_spend": 680.0,
            "visits_per_month": 4.5,
            "cart_abandon_rate": 0.35,
            "promo_click_rate": 0.38,
            "support_tickets": 1,
            "device_type": "tablet",
            "region": "north",
        },
    ]
    extra = sample_raw_records(n=2, random_state=99)
    return curated + extra


def load_records_to_predict(predict_csv: str | None) -> list[dict[str, Any]]:
    """Đọc danh sách bản ghi cần dự đoán từ CSV hoặc lấy bộ dữ liệu mẫu."""
    if predict_csv:
        path = Path(predict_csv)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file --predict-csv: {path}")
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"File --predict-csv rỗng: {path}")
        logger.info("Đã đọc %d bản ghi từ %s để dự đoán.", len(df), path)
        return df.to_dict(orient="records")

    logger.info("Không truyền --predict-csv -> Dùng bộ khách hàng mẫu để dự đoán.")
    return build_demo_records()


def run_error_analysis(
    engine: PurchaseClassifierEngine,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_examples: int = 5,
) -> pd.DataFrame:
    """Trích xuất các mẫu dự đoán sai có độ tự tin cao nhất để phân tích lỗi."""
    probs = engine.predict_proba(X_test)[:, 1]
    th = engine.config.decision_threshold
    preds = (probs >= th).astype(int)

    df_err = X_test.copy()
    df_err["y_true"] = y_test.values
    df_err["y_pred"] = preds
    df_err["prob_purchase"] = probs
    df_err["error_margin"] = (df_err["prob_purchase"] - df_err["y_true"]).abs()

    mistakes = df_err[df_err["y_true"] != df_err["y_pred"]].sort_values(
        "error_margin", ascending=False
    )
    cols_show = [
        "age",
        "avg_spend",
        "visits_per_month",
        "cart_abandon_rate",
        "promo_click_rate",
        "y_true",
        "y_pred",
        "prob_purchase",
    ]
    existing_cols = [c for c in cols_show if c in mistakes.columns]
    return mistakes[existing_cols].head(n_examples).round(4)


def serialize_predictions_summary(pred_df: pd.DataFrame) -> dict[str, Any]:
    """Tóm tắt số lượng dự đoán theo lớp và xác suất trung bình."""
    total = int(len(pred_df))
    buy_count = int((pred_df["prediction"] == 1).sum())
    no_buy_count = int((pred_df["prediction"] == 0).sum())
    return {
        "total_records": total,
        "predicted_buy": buy_count,
        "predicted_no_buy": no_buy_count,
        "buy_rate": round(buy_count / total, 4) if total else 0.0,
        "mean_prob_purchase": round(float(pred_df["prob_purchase"].mean()), 4) if total else 0.0,
    }


def main() -> None:
    args = parse_args()
    log_level = logging.DEBUG if args.verbose else logging.INFO
    configure_data_logging(level=log_level)

    data_cfg = DataConfig(
        n_samples=args.samples,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
        csv_path=args.csv,
    )
    model_cfg = ModelConfig(
        random_state=args.seed,
        enable_tuning=not args.no_tuning,
        decision_threshold=args.threshold if args.threshold is not None else 0.5,
    )

    engine = PurchaseClassifierEngine(config=model_cfg)

    if args.skip_train:
        print_section("CHẾ ĐỘ CHỈ TẢI MÔ HÌNH & DỰ ĐOÁN (--skip-train)")
        engine.load(args.model_path)
        if args.threshold is not None:
            engine.config.decision_threshold = args.threshold
    else:
        print_section("1. CHUẨN BỊ VÀ KIỂM TRA DỮ LIỆU")
        bundle = build_datasets(data_cfg)
        print("Tỷ lệ nhãn dương theo tập:", verify_split_balance(bundle))

        if args.inspect_data:
            print("\nThống kê phân phối các cột số (tập train):")
            print(inspect_feature_distributions(bundle.X_train).to_string())

        print_section("2. HUẤN LUYỆN, SO SÁNH MÔ HÌNH & TINH CHỈNH")
        summary = engine.fit(
            X_train=bundle.X_train,
            y_train=bundle.y_train,
            X_val=bundle.X_val,
            y_val=bundle.y_val,
        )

        if args.threshold is not None:
            engine.config.decision_threshold = args.threshold
            logger.info("Đã áp dụng ngưỡng tùy chỉnh từ CLI: %.4f", args.threshold)

        print("Điểm Cross-Validation theo từng mô hình ứng viên:")
        for m_name, m_score in summary.cv_scores.items():
            marker = " <-- TỐT NHẤT" if m_name == summary.best_model_name else ""
            print(f"  - {m_name:<20}: {m_score:.4f}{marker}")

        print(f"\nMô hình được chọn: {summary.best_model_name}")
        print(f"Siêu tham số tối ưu: {summary.best_params or 'mặc định'}")
        print(f"Thời điểm huấn luyện (UTC): {summary.trained_at_utc}")

        print_section("3. ĐÁNH GIÁ TRÊN TẬP VALIDATION & TẬP TEST")
        print_metrics_block(summary.val_metrics)
        print("-" * 60)

        test_metrics = engine.evaluate(
            bundle.X_test,
            bundle.y_test,
            split_name="test",
        )
        print_metrics_block(test_metrics)

        saved_model_path = engine.save(args.model_path)
        saved_metrics_path = engine.save_metrics_json(test_metrics, args.metrics_path)
        print(f"\nĐã lưu mô hình tại: {saved_model_path}")
        print(f"Đã lưu báo cáo JSON tại: {saved_metrics_path}")

        print_section("4. TẦM QUAN TRỌNG ĐẶC TRƯNG & PHÂN TÍCH LỖI")
        imp_df = engine.get_feature_importance(top_n=args.top_features)
        if not imp_df.empty:
            print(f"Top {len(imp_df)} đặc trưng nổi bật:")
            print(imp_df.to_string(index=False))

        err_df = run_error_analysis(engine, bundle.X_test, bundle.y_test, n_examples=5)
        if not err_df.empty:
            print("\nTop 5 trường hợp dự đoán sai trên tập test:")
            print(err_df.to_string(index=False))

    print_section("5. DỰ ĐOÁN DỮ LIỆU MỚI")
    records = load_records_to_predict(args.predict_csv)
    pred_df = engine.predict_from_records(records)

    display_cols = [
        "age",
        "avg_spend",
        "visits_per_month",
        "cart_abandon_rate",
        "promo_click_rate",
        "prob_purchase",
        "confidence",
        "prediction_label",
    ]
    available_display_cols = [c for c in display_cols if c in pred_df.columns]
    print(pred_df[available_display_cols].to_string(index=False))

    summary_stats = serialize_predictions_summary(pred_df)
    print("\nTóm tắt kết quả dự đoán:", json.dumps(summary_stats, ensure_ascii=False))

    output_csv_path = Path(args.output_csv)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(output_csv_path, index=False)
    print(f"Đã xuất toàn bộ kết quả dự đoán ra: {output_csv_path}")


def run_quick_smoke_check() -> None:
    """Hàm kiểm tra nhanh toàn bộ luồng với ít mẫu để test độc lập."""
    configure_data_logging(level=logging.WARNING)
    bundle = build_datasets(DataConfig(n_samples=250, random_state=7))
    eng = PurchaseClassifierEngine(
        ModelConfig(
            random_state=7,
            cv_splits=3,
            enable_tuning=False,
            models_to_try=["logistic_regression", "random_forest"],
        )
    )
    eng.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val)
    metrics = eng.evaluate(bundle.X_test, bundle.y_test, split_name="smoke_test")
    sample_out = eng.predict_from_records(sample_raw_records(n=3, random_state=7))
    assert len(sample_out) == 3
    assert metrics.roc_auc >= 0.5
    print(
        f"Smoke test OK | model={eng.best_model_name} | "
        f"acc={metrics.accuracy:.4f} | roc_auc={metrics.roc_auc:.4f}"
    )


if __name__ == "__main__":
    main()
