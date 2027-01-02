import pytest

from AI.model_AI.data import DataConfig, build_datasets
from AI.model_AI.model import ModelConfig, PurchaseClassifierEngine


def _fit_engine(model_name: str) -> tuple[PurchaseClassifierEngine, object]:
    bundle = build_datasets(DataConfig(n_samples=180, random_state=7))
    engine = PurchaseClassifierEngine(
        ModelConfig(
            random_state=7,
            cv_splits=3,
            enable_tuning=False,
            models_to_try=[model_name],
        )
    )
    engine.fit(bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val)
    return engine, bundle


def test_online_model_learns_feedback_and_persists_update_count(tmp_path):
    engine, bundle = _fit_engine("online_sgd")
    X_feedback = bundle.X_train.iloc[:5]
    y_feedback = bundle.y_train.iloc[:5]

    assert engine.learn_from_feedback(X_feedback, y_feedback) == 5
    assert engine.online_updates == 5

    model_path = engine.save(tmp_path / "online-model.joblib")
    restored = PurchaseClassifierEngine()
    restored.load(model_path)

    assert restored.online_updates == 5
    assert restored.predict_proba(X_feedback).shape == (5, 2)
    assert restored.learn_from_feedback(X_feedback.iloc[:2], y_feedback.iloc[:2]) == 2
    assert restored.online_updates == 7


def test_online_learning_rejects_invalid_feedback():
    engine, bundle = _fit_engine("online_sgd")

    with pytest.raises(ValueError, match="0 hoặc 1"):
        engine.learn_from_feedback(
            bundle.X_train.iloc[:2],
            bundle.y_train.iloc[:2].astype(str).replace({"0": "yes", "1": "no"}),
        )


def test_batch_model_rejects_online_learning():
    engine, bundle = _fit_engine("logistic_regression")

    with pytest.raises(RuntimeError, match="không hỗ trợ học online"):
        engine.learn_from_feedback(bundle.X_train.iloc[:2], bundle.y_train.iloc[:2])
