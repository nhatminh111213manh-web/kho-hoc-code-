from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd  
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

if __package__:
    from .data import ALL_FEATURE_COLS, prepare_inference_frame
else:
    from data import ALL_FEATURE_COLS, prepare_inference_frame

logger = logging.getLogger(__name__)
AI_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ModelConfig:
    random_state: int = 42
    cv_splits: int = 5
    scoring: str = "roc_auc"
    decision_threshold: float = 0.5
    enable_tuning: bool = True
    models_to_try: list[str] = field(
        default_factory=lambda: [
            "logistic_regression",
            "random_forest",
            "extra_trees",
            "gradient_boosting",
            "online_sgd",
        ]
    )


@dataclass
class EvaluationMetrics:
    split_name: str
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    log_loss_val: float
    confusion_mat: list[list[int]]
    report_text: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("report_text", None)
        return payload


@dataclass
class TrainingSummary:
    best_model_name: str
    cv_scores: dict[str, float]
    best_params: dict[str, Any]
    val_metrics: EvaluationMetrics
    test_metrics: EvaluationMetrics
    trained_at_utc: str
    feature_columns: list[str]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Tạo bộ tiền xử lý riêng cho cột số và cột phân loại."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )
def _create_base_estimator(model_name: str, random_state: int) -> Any:
    if model_name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            max_iter=1500,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=220,
            max_depth=10,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=random_state,
        )
    if model_name == "online_sgd":
        return SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            max_iter=2000,
            tol=1e-3,
            random_state=random_state,
        )
    raise ValueError(f"Không hỗ trợ tên mô hình: '{model_name}'")


def _param_candidates(model_name: str) -> list[dict[str, Any]]:
    """Danh sách cấu hình siêu tham số gọn nhẹ để tinh chỉnh."""
    if model_name == "logistic_regression":
        return [
            {"clf__C": 0.25},
            {"clf__C": 1.0},
            {"clf__C": 4.0},
        ]
    if model_name == "random_forest":
        return [
            {"clf__max_depth": 6, "clf__min_samples_leaf": 5},
            {"clf__max_depth": 9, "clf__min_samples_leaf": 3},
            {"clf__max_depth": None, "clf__min_samples_leaf": 6},
        ]
    if model_name == "extra_trees":
        return [
            {"clf__max_depth": 8, "clf__min_samples_leaf": 4},
            {"clf__max_depth": 12, "clf__min_samples_leaf": 2},
        ]
    if model_name == "gradient_boosting":
        return [
            {"clf__learning_rate": 0.03, "clf__max_depth": 3, "clf__n_estimators": 180},
            {"clf__learning_rate": 0.06, "clf__max_depth": 3, "clf__n_estimators": 140},
            {"clf__learning_rate": 0.05, "clf__max_depth": 4, "clf__n_estimators": 120},
        ]
    if model_name == "online_sgd":
        return [
            {"clf__alpha": 1e-5},
            {"clf__alpha": 1e-4},
            {"clf__alpha": 1e-3},
        ]
    return [{}]


class PurchaseClassifierEngine:
    """Bộ điều phối huấn luyện, tinh chỉnh, đánh giá và lưu/tải mô hình."""

    def __init__(self, config: ModelConfig | None = None):
        self.config = config or ModelConfig()
        self.best_model_name: str | None = None
        self.best_params: dict[str, Any] = {}
        self.cv_scores: dict[str, float] = {}
        self.pipeline: Pipeline | None = None
        self.feature_columns: list[str] = list(ALL_FEATURE_COLS)
        self.trained_at_utc: str | None = None
        self.online_updates = 0

    def _build_pipeline(self, model_name: str, X_sample: pd.DataFrame) -> Pipeline:
        preprocessor = build_preprocessor(X_sample)
        estimator = _create_base_estimator(model_name, self.config.random_state)
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("clf", estimator),
            ]
        )

    def _evaluate_cv(
        self,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> float:
        cv = StratifiedKFold(
            n_splits=self.config.cv_splits,
            shuffle=True,
            random_state=self.config.random_state,
        )
        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=self.config.scoring,
            n_jobs=-1,
        )
        return float(np.mean(scores))

    def _tune_model(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> tuple[Pipeline, float, dict[str, Any]]:
        """Tìm bộ siêu tham số tốt nhất cho một loại mô hình dựa trên CV."""
        base_pipe = self._build_pipeline(model_name, X_train)
        if not self.config.enable_tuning:
            score = self._evaluate_cv(base_pipe, X_train, y_train)
            return base_pipe, score, {}

        best_score = -np.inf
        best_params: dict[str, Any] = {}
        best_pipe = base_pipe

        for params in _param_candidates(model_name):
            candidate = self._build_pipeline(model_name, X_train)
            if params:
                candidate.set_params(**params)
            score = self._evaluate_cv(candidate, X_train, y_train)
            if score > best_score:
                best_score = score
                best_params = params
                best_pipe = candidate

        return best_pipe, float(best_score), best_params

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> TrainingSummary:
        """Huấn luyện tất cả mô hình ứng viên, chọn mô hình tốt nhất và tinh chỉnh ngưỡng."""
        if X_train.empty:
            raise ValueError("Tập X_train rỗng, không thể huấn luyện.")

        self.feature_columns = list(X_train.columns)
        overall_best_score = -np.inf
        overall_best_pipe: Pipeline | None = None

        for name in self.config.models_to_try:
            logger.info("Đang đánh giá và tinh chỉnh mô hình: %s", name)
            pipe, cv_score, params = self._tune_model(name, X_train, y_train)
            self.cv_scores[name] = round(cv_score, 5)
            logger.info(
                "Mô hình %-20s | CV (%s): %.4f | params: %s",
                name,
                self.config.scoring,
                cv_score,
                params or "default",
            )

            if cv_score > overall_best_score:
                overall_best_score = cv_score
                overall_best_pipe = pipe
                self.best_model_name = name
                self.best_params = params

        if overall_best_pipe is None or self.best_model_name is None:
            raise RuntimeError("Không thể chọn được mô hình tốt nhất.")

        if self.best_model_name == "online_sgd":
            classes = np.array([0, 1])
            train_labels = np.asarray(y_train)
            if not np.isin(train_labels, classes).all() or not np.array_equal(
                np.unique(train_labels), classes
            ):
                raise ValueError(
                    "Mô hình online_sgd cần y_train chứa đủ hai nhãn số 0 và 1."
                )
            weights = compute_class_weight(
                class_weight="balanced",
                classes=classes,
                y=train_labels,
            )
            overall_best_pipe.set_params(
                clf__class_weight=dict(zip(classes.tolist(), weights.tolist()))
            )

        # Huấn luyện mô hình tốt nhất trên toàn bộ tập train
        overall_best_pipe.fit(X_train, y_train)
        self.pipeline = overall_best_pipe
        self.trained_at_utc = datetime.now(timezone.utc).isoformat()
        self.online_updates = 0

        # Tự tối ưu ngưỡng xác suất trên tập validation nếu có
        if X_val is not None and y_val is not None and len(X_val) > 0:
            optimal_th = self.find_optimal_threshold(X_val, y_val, metric="f1")
            self.config.decision_threshold = optimal_th
            logger.info("Ngưỡng phân loại tối ưu trên tập val: %.2f", optimal_th)
            val_metrics = self.evaluate(X_val, y_val, split_name="validation")
        else:
            val_metrics = self.evaluate(X_train, y_train, split_name="train_fallback")

        test_metrics = EvaluationMetrics(
            split_name="test",
            threshold=self.config.decision_threshold,
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            roc_auc=0.0,
            log_loss_val=0.0,
            confusion_mat=[],
            report_text="",
        )

        return TrainingSummary(
            best_model_name=self.best_model_name,
            cv_scores=dict(self.cv_scores),
            best_params=dict(self.best_params),
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            trained_at_utc=self.trained_at_utc,
            feature_columns=list(self.feature_columns),
        )

    def learn_from_feedback(self, X: pd.DataFrame, y: pd.Series) -> int:
        """Cập nhật mô hình online bằng các nhãn phản hồi đã được xác minh."""
        if self.pipeline is None:
            raise RuntimeError("Mô hình chưa được huấn luyện hoặc chưa tải từ đĩa.")
        if X.empty:
            raise ValueError("Tập phản hồi rỗng, không thể cập nhật.")
        if len(X) != len(y):
            raise ValueError("Số dòng X và y phản hồi phải bằng nhau.")

        estimator = self.pipeline.named_steps["clf"]
        if not isinstance(estimator, SGDClassifier):
            raise RuntimeError(
                "Mô hình hiện tại không hỗ trợ học online; hãy huấn luyện với "
                "models_to_try=['online_sgd']."
            )

        labels = np.asarray(y)
        classes = np.array([0, 1])
        if not np.isin(labels, classes).all():
            raise ValueError("Nhãn phản hồi chỉ được chứa giá trị số 0 hoặc 1.")

        preprocessor: ColumnTransformer = self.pipeline.named_steps["preprocessor"]
        X_aligned = X[self.feature_columns]
        estimator.partial_fit(
            preprocessor.transform(X_aligned),
            labels,
            classes=classes,
        )
        self.online_updates += len(X)
        logger.info("Mô hình online đã học thêm %d mẫu phản hồi.", len(X))
        return len(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Trả về xác suất dự đoán cho từng lớp (shape: [n_samples, 2])."""
        if self.pipeline is None:
            raise RuntimeError("Mô hình chưa được huấn luyện hoặc chưa tải từ đĩa.")
        X_aligned = X[self.feature_columns].copy()
        return self.pipeline.predict_proba(X_aligned)

    def predict(self, X: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Dự đoán nhãn 0/1 theo ngưỡng xác suất."""
        th = self.config.decision_threshold if threshold is None else threshold
        probs = self.predict_proba(X)[:, 1]
        return (probs >= th).astype(int)

    def predict_from_records(
        self,
        records: list[dict[str, object]] | pd.DataFrame,
        threshold: float | None = None,
    ) -> pd.DataFrame:
        """Nhận bản ghi thô, tự sinh đặc trưng và trả về bảng kết quả kèm xác suất."""
        prepared = prepare_inference_frame(records)
        probs_pos = self.predict_proba(prepared)[:, 1]
        th = self.config.decision_threshold if threshold is None else threshold
        preds = (probs_pos >= th).astype(int)

        confidence = np.where(preds == 1, probs_pos, 1.0 - probs_pos)
        result = prepared.copy()
        result["prob_purchase"] = np.round(probs_pos, 4)
        result["confidence"] = np.round(confidence, 4)
        result["prediction"] = preds
        result["prediction_label"] = np.where(preds == 1, "Mua hàng", "Không mua")
        return result

    def find_optimal_threshold(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        metric: str = "f1",
    ) -> float:
        """Tìm ngưỡng xác suất trong [0.20, 0.80] tối ưu hóa metric chỉ định."""
        probs = self.predict_proba(X)[:, 1]
        y_true = np.asarray(y)

        best_th = 0.5
        best_val = -1.0

        for th in np.linspace(0.20, 0.80, 61):
            preds = (probs >= th).astype(int)
            if metric == "f1":
                score = f1_score(y_true, preds, zero_division=0)
            elif metric == "accuracy":
                score = accuracy_score(y_true, preds)
            elif metric == "precision":
                score = precision_score(y_true, preds, zero_division=0)
            elif metric == "recall":
                score = recall_score(y_true, preds, zero_division=0)
            else:
                raise ValueError(f"Không hỗ trợ metric tối ưu ngưỡng: '{metric}'")

            if score > best_val:
                best_val = float(score)
                best_th = round(float(th), 2)

        return best_th

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        split_name: str = "eval",
        threshold: float | None = None,
    ) -> EvaluationMetrics:
        """Tính toán bộ chỉ số đánh giá toàn diện trên một tập dữ liệu."""
        th = self.config.decision_threshold if threshold is None else threshold
        probs = self.predict_proba(X)[:, 1]
        preds = (probs >= th).astype(int)
        y_true = np.asarray(y)

        acc = float(accuracy_score(y_true, preds))
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        roc = float(roc_auc_score(y_true, probs))
        ll = float(log_loss(y_true, np.clip(probs, 1e-6, 1.0 - 1e-6)))
        cm = confusion_matrix(y_true, preds).tolist()
        rep = classification_report(
            y_true,
            preds,
            target_names=["Không mua (0)", "Mua hàng (1)"],
            zero_division=0,
        )

        return EvaluationMetrics(
            split_name=split_name,
            threshold=round(float(th), 4),
            accuracy=round(acc, 4),
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            roc_auc=round(roc, 4),
            log_loss_val=round(ll, 4),
            confusion_mat=cm,
            report_text=rep,
        )

    def get_feature_importance(self, top_n: int = 15) -> pd.DataFrame:
        """Lấy tầm quan trọng đặc trưng (nếu mô hình hỗ trợ) hoặc hệ số tuyến tính."""
        if self.pipeline is None:
            raise RuntimeError("Mô hình chưa sẵn sàng.")

        preprocessor: ColumnTransformer = self.pipeline.named_steps["preprocessor"]
        clf = self.pipeline.named_steps["clf"]

        try:
            feature_names = preprocessor.get_feature_names_out().tolist()
        except Exception:
            feature_names = [f"feat_{i}" for i in range(len(self.feature_columns))]

        if hasattr(clf, "feature_importances_"):
            importances = np.asarray(clf.feature_importances_, dtype=float)
            imp_type = "feature_importance"
        elif hasattr(clf, "coef_"):
            importances = np.abs(np.asarray(clf.coef_[0], dtype=float))
            imp_type = "abs_coef"
        else:
            return pd.DataFrame(columns=["feature", "score", "type"])

        df_imp = pd.DataFrame({
            "feature": feature_names[: len(importances)],
            "score": np.round(importances, 5),
            "type": imp_type,
        })
        df_imp = df_imp.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
        return df_imp

    def save(#luu 
        self,
        filepath: str | Path = AI_ROOT / "artifacts" / "purchase_model.joblib",
    ) -> Path:
        """Lưu toàn bộ pipeline và siêu dữ liệu ra file."""
        if self.pipeline is None:
            raise RuntimeError("Không có mô hình đã huấn luyện để lưu.")

        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        bundle = {
            "config": asdict(self.config),
            "best_model_name": self.best_model_name,
            "best_params": self.best_params,
            "cv_scores": self.cv_scores,
            "pipeline": self.pipeline,
            "feature_columns": self.feature_columns,
            "trained_at_utc": self.trained_at_utc,
            "online_updates": self.online_updates,
        }
        joblib.dump(bundle, target_path)
        logger.info("Đã lưu gói mô hình tại: %s", target_path)
        return target_path

    def load(
        self,
        filepath: str | Path = AI_ROOT / "artifacts" / "purchase_model.joblib",
    ) -> None:
        """Tải gói mô hình từ đĩa."""
        source_path = Path(filepath)
        if not source_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file mô hình: {source_path}")

        bundle = joblib.load(source_path)
        cfg_dict = bundle.get("config", {})
        self.config = ModelConfig(**cfg_dict) if cfg_dict else ModelConfig()
        self.best_model_name = bundle.get("best_model_name")
        self.best_params = bundle.get("best_params", {})
        self.cv_scores = bundle.get("cv_scores", {})
        self.pipeline = bundle["pipeline"]
        self.feature_columns = bundle.get("feature_columns", list(ALL_FEATURE_COLS))
        self.trained_at_utc = bundle.get("trained_at_utc")
        self.online_updates = bundle.get("online_updates", 0)
        logger.info("Đã tải mô hình '%s' từ: %s", self.best_model_name, source_path)

    def save_metrics_json(self, metrics: EvaluationMetrics, filepath: str | Path) -> Path:
        """Xuất báo cáo chỉ số ra file JSON."""
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_path
